/* speaker-id 0.4: who is speaking to this Echo, with no recordings of voices.  A hassmic plugin (sdk/PROTOCOL.md).
 *
 * The copy of each request (request.audio) -> without the 800 ms lead-in -> silence cut off -> fbank -> ECAPA-TDNN ->
 * cosine likeness ("likeness", 0..100: not a probability) with up to 8 samples of each of the 3 voices; the likeness
 * with a voice is the mean of its two nearest samples (with one sample: that one).  Above the threshold and clearly
 * ahead of the second voice (MARGIN): that voice; with a high likeness the request becomes a sample of the voice (in
 * place of the oldest when it is full; a near copy of a sample only refreshes it).  Above the threshold but nearly as
 * close to another voice: Unknown, and nothing else.  Below the threshold: Unknown, and the request goes to a list of
 * up to 8 unknown ones; 3 unknown ones that are alike become a new voice (its first samples), if there is a free
 * place and they resemble no learned voice above the threshold.  A request with parts dropped is not judged.
 * The audio is not kept and never leaves the Echo; storage holds only the voice prints (int8), written at most once
 * a minute (Forget: at once; on stop: a last save). */
#include "hassmic_plugin.h"
#include "fbank.h"
#include "ecapa.h"
#include "spkmodel.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MODEL_LIST    "model"
#define MODEL_SUFFIX  ".spk"
#define MODEL_ID      "wespeaker-voxceleb-ecapa-tdnn512"
#define MODEL_MAX     (16u << 20)
#define NV            3                     /* voices */
#define NEX           8                     /* samples per voice */
#define POOL          8                     /* unknown requests kept for a new voice */
#define NAME_BYTES    64
#define SR            16000
#define LEADIN        12800                 /* 800 ms of zeros at the start of every request */
#define BUF_SAMPLES   (12 * SR)
#define MIN_SPEECH    SR                    /* under 1 s of speech: not judged */
#define STORE_KEY     "voices"
#define OLD_KEY       "profiles"            /* 0.1.0: learned profiles by name */
#define V3_MAGIC      0x33565053u           /* "SPV3": samples */
#define V2_MAGIC      0x32565053u           /* "SPV2": one center each (0.2, 0.3) */
#define V1_MAGIC      0x50504b53u
#define NEW_SIM       0.45                  /* unknown requests that are one voice among themselves */
#define NEW_COUNT     3                     /* how many of them make a new voice */
#define MARGIN        0.10                  /* a voice only when clearly ahead of the second (and learning) */
#define DUP_SIM       0.85                  /* a new sample this close to an old one: a copy, not added */
#define CONFIRM_MS    10000.0               /* the second press of Forget within this time */
#define SAVE_MS       60000.0               /* storage: at most once a minute */
#define NENT          16
#define QBYTES        (4 + ECAPA_EMB)       /* one voice print in storage: scale (float) + int8 */

struct voice {
    uint32_t learned, heard;                /* learned == 0: a free place */
    int nex;                                /* samples */
    float ex[NEX][ECAPA_EMB];               /* normalised */
    uint32_t age[NEX];                      /* when added/refreshed (the learning counter): the smallest is the oldest */
};

static struct {
    /* settings */
    char vname[NV][NAME_BYTES + 1];
    int threshold, learn_thr, max_sec;
    char unknown[NAME_BYTES + 1];
    /* model */
    char model_item[41];
    ecapa *eng; uint32_t model_crc; char model_err[200];
    fbank_ctx fb;
    /* voices */
    struct voice v[NV];
    uint32_t tick;                          /* counter for age */
    float pool[POOL][ECAPA_EMB]; int npool;
    uint32_t store_crc;
    int last;                               /* the last speaker: 0..2, -1 unknown or nobody yet */
    /* request */
    uint32_t run; int active; int len;
    int16_t buf[BUF_SAMPLES];
    /* lifecycle */
    int ready, need_load, need_states;
    int dirty; double saved_ms;             /* a save is due; when the last one was */
    char note[200];
    int pend; double pend_ms;               /* a second press awaited: 1..3 forget_N, 4 reset */
    /* statistics (kept in storage) */
    uint32_t n_total, n_known, n_unknown, n_short;
    int last_conf, last_ms; double last_speech;
    /* the values sent last: hassmic takes 10 a second for all entities */
    struct { char name[24]; char value[256]; } ent[NENT]; int nent;
} S;

static double now_ms(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void trim(char *s)
{
    size_t n = strlen(s), a = 0;
    while (a < n && (s[a] == ' ' || s[a] == '\t')) a++;
    while (n > a && (s[n - 1] == ' ' || s[n - 1] == '\t')) n--;
    memmove(s, s + a, n - a); s[n - a] = 0;
}

static void normalize(float *v)
{
    double s = 0; for (int i = 0; i < ECAPA_EMB; i++) s += (double)v[i] * v[i];
    float k = s > 0 ? (float)(1.0 / sqrt(s)) : 0.0f;
    for (int i = 0; i < ECAPA_EMB; i++) v[i] *= k;
}

static double dot(const float *a, const float *b)
{
    double s = 0; for (int i = 0; i < ECAPA_EMB; i++) s += (double)a[i] * b[i];
    return s;
}

static int likeness(double s) { return (int)lround(s * 100.0); }

/* the likeness of E with voice I: the mean of its two nearest samples (with one: that one); -2 for a free place */
static double voice_score(int i, const float *e)
{
    const struct voice *v = &S.v[i];
    if (!v->learned || !v->nex) return -2;
    double b1 = -2, b2 = -2;
    for (int k = 0; k < v->nex; k++) {
        double s = dot(v->ex[k], e);
        if (s > b1) { b2 = b1; b1 = s; } else if (s > b2) b2 = s;
    }
    return v->nex == 1 ? b1 : (b1 + b2) / 2;
}

/* ---------- to Home Assistant: changed values only ---------- */

static void put(const char *name, const char *value)
{
    int i;
    for (i = 0; i < S.nent; i++) if (!strcmp(S.ent[i].name, name)) break;
    if (i < S.nent && !strcmp(S.ent[i].value, value)) return;
    if (i == S.nent && S.nent < NENT) { snprintf(S.ent[i].name, sizeof S.ent[i].name, "%s", name); S.nent++; }
    if (i < NENT) snprintf(S.ent[i].value, sizeof S.ent[i].value, "%s", value);
    hm_entity_state(name, value);
}

static int used_voices(void) { int k = 0; for (int i = 0; i < NV; i++) k += S.v[i].learned > 0; return k; }

/* cuts to MAX bytes, never leaving half a character (UTF-8) */
static void utf8_cut(char *s, size_t max)
{
    size_t n = strlen(s);
    if (n <= max) return;
    n = max;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
    s[n] = 0;
}

/* appends to DST (the format is the program's, never a name from the settings) */
static void add(char *dst, size_t cap, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void add(char *dst, size_t cap, const char *fmt, ...)
{
    size_t l = strlen(dst);
    if (l >= cap) return;
    va_list ap; va_start(ap, fmt); vsnprintf(dst + l, cap - l, fmt, ap); va_end(ap);
}

/* the card's "Statistics" row and the three sensors Voice 1..3 */
static void publish(void)
{
    char st[900];
    if (!S.eng) snprintf(st, sizeof st, "%s", S.model_err[0] ? S.model_err : "no model: pick or upload one on the card");
    else {
        snprintf(st, sizeof st, "%u requests · %u known · %u unknown · %u too short |",
                 (unsigned)S.n_total, (unsigned)S.n_known, (unsigned)S.n_unknown, (unsigned)S.n_short);
        for (int i = 0; i < NV; i++) {
            if (S.v[i].learned) add(st, sizeof st, " %s %u", S.vname[i], (unsigned)S.v[i].heard);
            else add(st, sizeof st, " %s free", S.vname[i]);
            if (i < NV - 1) add(st, sizeof st, " ·");
        }
        if (S.npool) add(st, sizeof st, " | %u unknown kept", (unsigned)S.npool);
        if (S.n_total)
            add(st, sizeof st, " | last: %s, likeness %d, %.1f s", S.last >= 0 ? S.vname[S.last] : S.unknown, S.last_conf, S.last_ms / 1000.0);
    }
    if (S.note[0]) add(st, sizeof st, " | %s", S.note);
    utf8_cut(st, 255);
    put("statistics", st);
    char name[16];
    for (int i = 0; i < NV; i++) { snprintf(name, sizeof name, "voice_%d", i + 1); put(name, S.last == i ? "on" : "off"); }
}

/* ---------- storage: V3, the voice prints as scale + int8 ---------- */

static void q_put(uint8_t *p, const float *e)
{
    float m = 0;
    for (int i = 0; i < ECAPA_EMB; i++) { float a = fabsf(e[i]); if (a > m) m = a; }
    memcpy(p, &m, 4);
    for (int i = 0; i < ECAPA_EMB; i++) p[4 + i] = (uint8_t)(int8_t)(m > 0 ? lrintf(e[i] / m * 127.0f) : 0);
}

static void q_get(const uint8_t *p, float *e)
{
    float m; memcpy(&m, p, 4);
    for (int i = 0; i < ECAPA_EMB; i++) e[i] = (int8_t)p[4 + i] * m / 127.0f;
    normalize(e);
}

#define V3_HEAD   44                        /* 11 x uint32 */
#define V3_VOICE  (16 + NEX * (4 + QBYTES)) /* learned, heard, nex, (reserved); per sample: age + voice print */
#define V3_MAX    (V3_HEAD + NV * V3_VOICE + POOL * QBYTES)
#define LOAD_MAX  16384
_Static_assert(V3_MAX <= LOAD_MAX, "the V3 record must fit the read buffer");
_Static_assert(36 + NV * (8 + 4 * ECAPA_EMB) + POOL * 4 * ECAPA_EMB <= LOAD_MAX, "a V2 record must fit the read buffer");

static void save(void)
{
    static uint8_t b[V3_MAX];
    uint32_t h[11] = { V3_MAGIC, 3, S.model_crc, NV, NEX, (uint32_t)S.npool, S.n_total, S.n_known, S.n_unknown, S.n_short, S.tick };
    memcpy(b, h, V3_HEAD);
    size_t p = V3_HEAD;
    for (int i = 0; i < NV; i++) {
        const struct voice *v = &S.v[i];
        uint32_t vh[4] = { v->learned, v->heard, (uint32_t)v->nex, 0 };
        memcpy(b + p, vh, 16); p += 16;
        for (int k = 0; k < NEX; k++) {
            if (k < v->nex) { memcpy(b + p, &v->age[k], 4); q_put(b + p + 4, v->ex[k]); }
            else memset(b + p, 0, 4 + QBYTES);
            p += 4 + QBYTES;
        }
    }
    for (int k = 0; k < S.npool; k++) { q_put(b + p, S.pool[k]); p += QBYTES; }
    int why = 0;
    S.store_crc = S.model_crc;
    S.dirty = 0; S.saved_ms = now_ms();
    if (hm_store_put(STORE_KEY, b, p, &why) < 0) { S.dirty = 1; hm_log("voices not saved (error %d)", why); }
}

/* deferred save: in tick, at most once a minute */
static void mark(void) { S.dirty = 1; }

static void voice_from_center(struct voice *v, const float *sum, uint32_t learned, uint32_t heard)
{
    memset(v, 0, sizeof *v);
    v->learned = learned; v->heard = heard;
    memcpy(v->ex[0], sum, sizeof v->ex[0]); normalize(v->ex[0]);
    v->nex = 1; v->age[0] = 0;
}

/* 0.1.0 kept learned profiles by name: the first 3 become Voice 1..3 (one sample each) */
static int migrate_v1(void)
{
    static uint8_t b[LOAD_MAX];
    size_t len = 0;
    if (hm_store_get(OLD_KEY, b, sizeof b, &len) != 0 || len < 16) return 0;
    uint32_t h[4]; memcpy(h, b, 16);
    if (h[0] != V1_MAGIC || h[1] != 1 || h[3] > 8) return 0;
    size_t p = 16; int k = 0;
    float sum[ECAPA_EMB];
    for (uint32_t i = 0; i < h[3]; i++) {
        if (p + 1 > len) break;
        uint8_t ln = b[p++];
        if (p + ln + 2 + 4 * ECAPA_EMB > len) break;
        p += ln;
        uint16_t n; memcpy(&n, b + p, 2); p += 2;
        if (n && k < NV) { memcpy(sum, b + p, sizeof sum); voice_from_center(&S.v[k], sum, n, n); k++; }
        p += 4 * ECAPA_EMB;
    }
    S.store_crc = h[2];
    hm_log("%d learned voice%s of version 0.1 kept as Voice 1%s", k, k == 1 ? "" : "s", k > 1 ? "..." : "");
    return 1;
}

/* 0.2/0.3: one center per voice: it becomes the first sample */
static int load_v2(const uint8_t *b, size_t len)
{
    uint32_t h[9];
    if (len < 36) return 0;
    memcpy(h, b, 36);
    if (h[0] != V2_MAGIC || h[1] != 2 || h[3] != NV || h[4] > POOL) return 0;
    if (len != 36 + NV * (8 + 4 * ECAPA_EMB) + h[4] * 4 * ECAPA_EMB) return 0;
    S.n_total = h[5]; S.n_known = h[6]; S.n_unknown = h[7]; S.n_short = h[8];
    size_t p = 36;
    float sum[ECAPA_EMB];
    for (int i = 0; i < NV; i++) {
        uint32_t learned, heard;
        memcpy(&learned, b + p, 4); memcpy(&heard, b + p + 4, 4); p += 8;
        memcpy(sum, b + p, sizeof sum); p += 4 * ECAPA_EMB;
        if (learned) voice_from_center(&S.v[i], sum, learned, heard); else memset(&S.v[i], 0, sizeof S.v[i]);
    }
    S.npool = (int)h[4];
    memcpy(S.pool, b + p, (size_t)S.npool * 4 * ECAPA_EMB);
    S.store_crc = h[2];
    hm_log("voices of version 0.3 kept: each one's center is its first sample now");
    return 1;
}

static int load_v3(const uint8_t *b, size_t len)
{
    uint32_t h[11];
    if (len < V3_HEAD) return 0;
    memcpy(h, b, V3_HEAD);
    if (h[0] != V3_MAGIC || h[1] != 3 || h[3] != NV || h[4] != NEX || h[5] > POOL) return 0;
    if (len != V3_HEAD + NV * V3_VOICE + h[5] * QBYTES) return 0;
    S.n_total = h[6]; S.n_known = h[7]; S.n_unknown = h[8]; S.n_short = h[9]; S.tick = h[10];
    size_t p = V3_HEAD;
    for (int i = 0; i < NV; i++) {
        struct voice *v = &S.v[i];
        uint32_t vh[4]; memcpy(vh, b + p, 16); p += 16;
        memset(v, 0, sizeof *v);
        v->learned = vh[0]; v->heard = vh[1]; v->nex = vh[2] > NEX ? NEX : (int)vh[2];
        for (int k = 0; k < NEX; k++) {
            if (k < v->nex) { memcpy(&v->age[k], b + p, 4); q_get(b + p + 4, v->ex[k]); }
            p += 4 + QBYTES;
        }
        if (!v->nex) v->learned = 0;
    }
    S.npool = (int)h[5];
    for (int k = 0; k < S.npool; k++) { q_get(b + p, S.pool[k]); p += QBYTES; }
    S.store_crc = h[2];
    return 1;
}

static void load(void)
{
    static uint8_t b[LOAD_MAX];
    size_t len = 0;
    memset(S.v, 0, sizeof S.v); S.npool = 0; S.store_crc = 0; S.tick = 0;
    int r = hm_store_get(STORE_KEY, b, sizeof b, &len);
    if (r == 1) {
        if (migrate_v1()) { S.model_crc = S.store_crc; save(); hm_store_del(OLD_KEY); }
        return;
    }
    if (r != 0) return;
    if (len > sizeof b) goto bad;                                    /* a larger record: not ours */
    if (load_v3(b, len)) return;
    if (load_v2(b, len)) { S.model_crc = S.store_crc; mark(); return; }
bad:
    memset(S.v, 0, sizeof S.v); S.npool = 0;
    hm_log("stored voices unreadable: starting without them");
}

/* ---------- model ---------- */

static int open_model(const char *item, spk_model *m, char *why, size_t nwhy)
{
    void *data = NULL; size_t len = 0;
    if (hm_file_read(MODEL_LIST, item, MODEL_SUFFIX, MODEL_MAX, &data, &len)) {
        snprintf(why, nwhy, "the model file cannot be read"); return HM_FILE_BAD_MISSING;
    }
    int r = spk_model_parse(m, data, len, 1);
    if (r) { snprintf(why, nwhy, "not a usable .spk file: %s", spk_strerror(r)); spk_model_free(m); return HM_FILE_BAD_FORMAT; }
    if (strcmp(m->model_id, MODEL_ID)) {
        snprintf(why, nwhy, "a model this plugin does not run: %s", m->model_id); spk_model_free(m); return HM_FILE_BAD_UNSUPPORTED;
    }
    if (ecapa_check(m)) { snprintf(why, nwhy, "the model lacks a part this plugin needs"); spk_model_free(m); return HM_FILE_BAD_FORMAT; }
    return 0;
}

static void load_model(void)
{
    S.need_load = 0;
    if (S.eng) { ecapa_free(S.eng); S.eng = NULL; }
    S.model_err[0] = 0;
    if (!S.model_item[0]) { publish(); return; }
    spk_model m; char why[160];
    double t0 = now_ms();
    if (open_model(S.model_item, &m, why, sizeof why)) {
        snprintf(S.model_err, sizeof S.model_err, "model: %s", why);
        hm_log("%s", S.model_err); publish(); return;
    }
    uint32_t crc = m.crc;
    int r = ecapa_init(&S.eng, &m);
    spk_model_free(&m);
    if (r) {
        snprintf(S.model_err, sizeof S.model_err, "model: cannot load it (%s)", r == ECAPA_E_NOMEM ? "no memory" : "bad");
        hm_log("%s", S.model_err); S.eng = NULL; publish(); return;
    }
    S.model_crc = crc;
    if (S.store_crc && S.store_crc != crc && (used_voices() || S.npool)) {
        hm_log("the voices were learned with another model: they are forgotten");
        memset(S.v, 0, sizeof S.v); S.npool = 0; S.last = -1; save();
    }
    hm_log("model %08x loaded in %.0f ms (%.1f MB)", crc, now_ms() - t0, ecapa_weight_bytes(S.eng) / 1e6);
    publish();
}

static int on_file_check(void *ctx, const char *list, const char *item, struct hm_check *out)
{
    (void)ctx;
    if (strcmp(list, MODEL_LIST)) { snprintf(out->why, sizeof out->why, "unknown list"); return HM_FILE_BAD_OTHER; }
    spk_model m;
    int r = open_model(item, &m, out->why, sizeof out->why);
    if (r) return r;
    const spk_tensor *t = spk_model_find(&m, "model.conv.weight");
    const char *dt = !t ? "" : t->dtype == SPK_DT_F16 ? " fp16" : t->dtype == SPK_DT_I8 ? " int8" : " f32";
    snprintf(out->title, sizeof out->title, "ECAPA TDNN 512%s", dt);
    out->nfields = 0;
    spk_model_free(&m);
    return 0;
}

/* ---------- settings, files, lifecycle ---------- */

static void on_config(void *ctx, const struct hm_setting *s, int n)
{
    (void)ctx;
    S.threshold = 50; S.learn_thr = 60; S.max_sec = 4;
    for (int i = 0; i < NV; i++) snprintf(S.vname[i], sizeof S.vname[i], "Voice %d", i + 1);
    snprintf(S.unknown, sizeof S.unknown, "unknown");
    for (int i = 0; i < n; i++) {
        const char *k = s[i].name, *v = s[i].value ? s[i].value : "";
        int vn;
        if (sscanf(k, "voice_%d_name", &vn) == 1 && vn >= 1 && vn <= NV && *v) {
            char t[256]; snprintf(t, sizeof t, "%s", v); trim(t);
            if (*t && strlen(t) <= NAME_BYTES) memcpy(S.vname[vn - 1], t, strlen(t) + 1);
        }
        else if (!strcmp(k, "threshold") && *v) S.threshold = clampi(atoi(v), 20, 95);
        else if (!strcmp(k, "learn_threshold") && *v) S.learn_thr = clampi(atoi(v), 40, 95);
        else if (!strcmp(k, "max_seconds") && *v) S.max_sec = clampi(atoi(v), 2, 10);
        else if (!strcmp(k, "unknown") && *v) {
            char t[256]; snprintf(t, sizeof t, "%s", v); trim(t);
            if (*t && strlen(t) <= NAME_BYTES) memcpy(S.unknown, t, strlen(t) + 1);
        }
    }
    if (S.ready) publish();
}

static void on_files(void *ctx, const char *list, const struct hm_item *items, int n)
{
    (void)ctx;
    if (strcmp(list, MODEL_LIST)) return;
    char id[41] = "";
    if (n > 0) snprintf(id, sizeof id, "%s", items[0].id);
    if (strcmp(id, S.model_item) || !S.eng) { snprintf(S.model_item, sizeof S.model_item, "%s", id); S.need_load = 1; }
}

static void on_ready(void *ctx)
{
    (void)ctx;
    fbank_init(&S.fb);
    S.last = -1;
    load();
    S.saved_ms = now_ms() - SAVE_MS;
    S.ready = 1; S.need_states = 1;
}

static void on_tick(void *ctx)
{
    (void)ctx;
    if (S.need_states) { S.need_states = 0; publish(); }
    if (S.need_load) load_model();
    if (S.pend && now_ms() - S.pend_ms > CONFIRM_MS) { S.pend = 0; S.note[0] = 0; publish(); }
    if (S.dirty && !S.active && now_ms() - S.saved_ms >= SAVE_MS) save();   /* never in the middle of a request */
}

static void on_stop(void *ctx)
{
    (void)ctx;
    if (S.dirty) save();                                             /* after STOP: now or never */
    if (S.eng) { ecapa_free(S.eng); S.eng = NULL; }
}

/* ---------- requests ---------- */

static void on_request_start(void *ctx, uint32_t run, int source, int slot, const char *phrase)
{
    (void)ctx; (void)source; (void)slot; (void)phrase;
    S.run = run; S.active = S.eng != NULL; S.len = 0;
    if (S.active) memset(S.buf, 0, sizeof S.buf);
}

static void on_request_audio(void *ctx, uint32_t run, uint32_t offset, const int16_t *pcm, int n)
{
    (void)ctx;
    if (!S.active || run != S.run) return;
    for (int i = 0; i < n; i++) {
        uint32_t at = offset + (uint32_t)i;
        if (at < LEADIN) continue;
        uint32_t p = at - LEADIN;
        if (p >= BUF_SAMPLES) break;
        S.buf[p] = pcm[i];
        if ((int)p + 1 > S.len) S.len = (int)p + 1;
    }
}

/* speech bounds by energy in 10 ms frames: above -40 dB of the loudest and above an absolute floor */
static void speech_bounds(const int16_t *x, int n, int *b, int *e)
{
    int nf = n / 160; double peak = 0;
    *b = *e = 0;
    if (nf <= 0) return;
    double *en = malloc(sizeof(double) * nf);
    if (!en) { *b = 0; *e = n; return; }
    for (int f = 0; f < nf; f++) {
        double s = 0; const int16_t *p = x + f * 160;
        for (int i = 0; i < 160; i++) s += (double)p[i] * p[i];
        en[f] = s / 160; if (en[f] > peak) peak = en[f];
    }
    double thr = peak * 1e-4; if (thr < 900.0) thr = 900.0;
    int f0 = -1, f1 = -1;
    for (int f = 0; f < nf; f++) if (en[f] > thr) { if (f0 < 0) f0 = f; f1 = f; }
    free(en);
    if (f0 < 0) return;
    f0 = f0 - 10 < 0 ? 0 : f0 - 10;
    f1 = f1 + 11 > nf ? nf : f1 + 11;
    *b = f0 * 160; *e = f1 * 160;
}

/* E (normalised) becomes a sample of voice I: a near copy of an old one only refreshes it; else in a free place or
 * in place of the oldest.  So one wrong sample never displaces the other seven */
static void voice_add(int i, const float *e)
{
    struct voice *v = &S.v[i];
    S.tick++;
    if (v->learned < 0xFFFFFFFFu) v->learned++;
    int near = -1; double ns = -2;
    for (int k = 0; k < v->nex; k++) { double s = dot(v->ex[k], e); if (s > ns) { ns = s; near = k; } }
    if (near >= 0 && ns >= DUP_SIM) { v->age[near] = S.tick; return; }
    int k = v->nex;
    if (k == NEX) { k = 0; for (int j = 1; j < NEX; j++) if (v->age[j] < v->age[k]) k = j; }
    else v->nex++;
    memcpy(v->ex[k], e, sizeof v->ex[k]); v->age[k] = S.tick;
}

static void pool_add(const float *e)
{
    if (S.npool == POOL) { memmove(S.pool[0], S.pool[1], sizeof S.pool[0] * (POOL - 1)); S.npool--; }
    memcpy(S.pool[S.npool++], e, sizeof S.pool[0]);
}

static int free_slot(void) { for (int i = 0; i < NV; i++) if (!S.v[i].learned) return i; return -1; }

/* a new voice in SLOT from the unknown ones, if at least NEW_COUNT of them are alike; 1: the last request is one of them */
static int try_new_voice(int slot)
{
    int bestj = -1, bestc = 0;
    for (int j = 0; j < S.npool; j++) {
        int c = 0;
        for (int k = 0; k < S.npool; k++) if (dot(S.pool[j], S.pool[k]) >= NEW_SIM) c++;
        if (c > bestc) { bestc = c; bestj = j; }
    }
    if (bestc < NEW_COUNT) return 0;
    int last_in = 0, w = 0, m = 0;
    int mem[POOL];
    float keep[POOL][ECAPA_EMB];
    float ref[ECAPA_EMB]; memcpy(ref, S.pool[bestj], sizeof ref);
    for (int k = 0; k < S.npool; k++) {
        if (dot(ref, S.pool[k]) >= NEW_SIM) { mem[m++] = k; if (k == S.npool - 1) last_in = 1; }
        else memcpy(keep[w++], S.pool[k], sizeof keep[0]);
    }
    /* a new voice only if it resembles none of the learned ones (below the threshold): else it is the same person,
     * saying it differently (from afar, louder, a child's voice).  Then these requests are dropped: no voice, no learning */
    float c[ECAPA_EMB] = { 0 };
    for (int j = 0; j < m; j++) for (int q = 0; q < ECAPA_EMB; q++) c[q] += S.pool[mem[j]][q];
    normalize(c);
    int near = -1; double ns = -2;
    for (int i = 0; i < NV; i++) { double s = voice_score(i, c); if (s > ns) { ns = s; near = i; } }
    struct voice nv; memset(&nv, 0, sizeof nv);
    for (int j = 0; j < m && nv.nex < NEX; j++) {
        memcpy(nv.ex[nv.nex], S.pool[mem[j]], sizeof nv.ex[0]);
        nv.age[nv.nex++] = ++S.tick;
    }
    nv.learned = nv.heard = (uint32_t)m;
    memcpy(S.pool, keep, sizeof keep[0] * w); S.npool = w;
    mark();
    if (near >= 0 && ns > -2 && likeness(ns) >= S.threshold) {
        hm_log("no new voice: %d requests like each other, but also like %s (likeness %d): dropped", m, S.vname[near], likeness(ns));
        return 0;
    }
    S.v[slot] = nv;
    if (near >= 0 && ns > -2) hm_log("a new voice: %s, from %d requests (the nearest, %s, likeness %d)", S.vname[slot], m, S.vname[near], likeness(ns));
    else hm_log("a new voice: %s, from %d requests", S.vname[slot], m);
    return last_in;
}

static void report(int who, double conf, double speech_s, double ms, int is_short)
{
    S.last = who; S.n_total++;
    if (is_short) S.n_short++; else if (who >= 0) S.n_known++; else S.n_unknown++;
    S.last_conf = conf < 0 ? 0 : conf > 1 ? 100 : likeness(conf);
    S.last_ms = (int)lround(ms); S.last_speech = speech_s;
    mark();
    publish();
}

static void on_request_end(void *ctx, uint32_t run, int why, uint32_t samples, uint32_t dropped)
{
    (void)ctx; (void)samples;
    if (!S.active || run != S.run) return;
    S.active = 0;
    if (why == HM_REQEND_MUTED) return;               /* muted: nothing is judged */
    if (dropped) {                                    /* parts dropped: neither recognition nor learning */
        snprintf(S.note, sizeof S.note, "last request incomplete (%u samples missed): not judged", (unsigned)dropped);
        hm_log("a request with %u samples missed: not judged", (unsigned)dropped);
        publish();
        return;
    }
    double t0 = now_ms();
    int b, e;
    speech_bounds(S.buf, S.len, &b, &e);
    int n = e - b;
    if (n > S.max_sec * SR) n = S.max_sec * SR;
    S.note[0] = 0;
    if (n < MIN_SPEECH) {
        snprintf(S.note, sizeof S.note, "last request too short (%.1f s)", n / (double)SR);
        report(-1, 0, n / (double)SR, now_ms() - t0, 1);
        return;
    }
    int T = fbank_num_frames(n);
    float *f = malloc(sizeof(float) * (size_t)T * FB_NMEL);
    float emb[ECAPA_EMB];
    int r = f ? 0 : ECAPA_E_NOMEM;
    if (!r) { fbank_compute(&S.fb, S.buf + b, n, f); fbank_cmn(f, T); r = ecapa_embed(S.eng, f, T, emb); }
    free(f);
    if (r) { snprintf(S.note, sizeof S.note, "last request failed (%s)", r == ECAPA_E_NOMEM ? "no memory" : "error"); publish(); return; }
    normalize(emb);

    int best = -1; double bs = -2, second = -2;
    double sim[NV];
    for (int i = 0; i < NV; i++) {
        double s = sim[i] = voice_score(i, emb);
        if (s <= -2) continue;
        if (s > bs) { second = bs; bs = s; best = i; } else if (s > second) second = s;
    }
    int who = -1; double conf = best >= 0 ? bs : 0;
    int clear = second < -1 || bs - second >= MARGIN;      /* clearly ahead of the second voice */
    if (best >= 0 && likeness(bs) >= S.threshold && clear) {
        who = best; S.v[best].heard++;
        if (likeness(bs) >= S.learn_thr) voice_add(best, emb);
    } else if (best >= 0 && likeness(bs) >= S.threshold) {
        /* above the threshold, but nearly as close to another voice: Unknown, no learning, not kept for a new voice */
    } else {
        pool_add(emb);
        int slot = free_slot();
        if (slot >= 0 && try_new_voice(slot)) { who = slot; conf = voice_score(slot, emb); snprintf(S.note, sizeof S.note, "a new voice: %s", S.vname[slot]); }
    }
    /* to check recognition: the likeness with each learned voice (numbers only, no audio, no text) */
    {
        char l[300] = "";
        add(l, sizeof l, "heard %.1f s:", n / (double)SR);
        for (int i = 0; i < NV; i++) if (sim[i] > -2) add(l, sizeof l, " %s %d (%d)", S.vname[i], likeness(sim[i]), S.v[i].nex);
        add(l, sizeof l, " -> %s", who >= 0 ? S.vname[who] : S.unknown);
        hm_log("%s", l);
    }
    report(who, conf, n / (double)SR, now_ms() - t0, 0);
}

/* ---------- actions: Forget voice N and Forget all, each with a second press within 10 s ---------- */

static void on_action(void *ctx, const char *name, int from, const struct hm_arg *args, int n)
{
    (void)ctx; (void)from; (void)args; (void)n;
    int k = 0;
    if (!strcmp(name, "reset")) k = 4;
    else if (sscanf(name, "forget_%d", &k) != 1 || k < 1 || k > NV) k = 0;
    if (!k) return;
    double t = now_ms();
    if (k <= NV && !S.v[k - 1].learned) { S.pend = 0; snprintf(S.note, sizeof S.note, "%s is free already", S.vname[k - 1]); }
    else if (S.pend == k && t - S.pend_ms <= CONFIRM_MS) {
        S.pend = 0;
        S.npool = 0;                                                  /* and the unknown ones: they do not become a voice in the freed place */
        if (k == 4) {
            memset(S.v, 0, sizeof S.v); S.last = -1;
            S.n_total = S.n_known = S.n_unknown = S.n_short = 0;
            snprintf(S.note, sizeof S.note, "all voices forgotten");
        } else {
            memset(&S.v[k - 1], 0, sizeof S.v[k - 1]);
            if (S.last == k - 1) S.last = -1;
            snprintf(S.note, sizeof S.note, "%s forgotten", S.vname[k - 1]);
        }
        save();                                                       /* at once */
    } else {
        S.pend = k; S.pend_ms = t;
        if (k == 4) snprintf(S.note, sizeof S.note, "press Forget all again within 10 s to forget every voice");
        else snprintf(S.note, sizeof S.note, "press Forget %s again within 10 s to forget it", S.vname[k - 1]);
    }
    publish();
}

int main(void)
{
    static const struct hm_callbacks cb = {
        .config = on_config, .files = on_files, .file_check = on_file_check, .ready = on_ready,
        .tick = on_tick, .stop = on_stop, .action = on_action,
        .request_start = on_request_start, .request_audio = on_request_audio, .request_end = on_request_end,
    };
    return hm_run(&cb, NULL) == 0 ? 0 : 1;
}
