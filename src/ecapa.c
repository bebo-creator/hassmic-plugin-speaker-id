#include "ecapa.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NMEL 80
#define CH   512
#define SCL  8
#define WD   64
#define CC   1536
#define ATT  128
#define BN_EPS 9.999999747378752e-06

typedef struct { float *s, *b; } bnp;                 /* folded BatchNorm: y = x*s + b */
typedef struct { const float *w, *b; int o, i, k; } convp;
typedef struct {
    convp c1; bnp bn1;
    convp rc[SCL - 1]; bnp rbn[SCL - 1];
    convp c2; bnp bn2;
    const float *se1w, *se1b, *se2w, *se2b;
    int dil;
} blockp;

struct ecapa {
    convp l1; bnp l1bn;
    blockp blk[3];
    convp conv;
    const float *p1w, *p1b, *p2w, *p2b;
    bnp bn;
    const float *linw, *linb, *meanvec;
    void  *ptrs[256];
    int    np;
    size_t bytes;
    int    dry;      /* check only: names and sizes, no memory */
};

static float *ld(ecapa *e, const spk_model *m, const char *name, size_t numel, int *err)
{
    if (*err) return NULL;
    const spk_tensor *t = spk_model_find(m, name);
    if (!t) { fprintf(stderr, "ecapa: missing %s\n", name); *err = ECAPA_E_MISSING; return NULL; }
    if (spk_tensor_numel(t) != numel) { fprintf(stderr, "ecapa: wrong size of %s\n", name); *err = ECAPA_E_SHAPE; return NULL; }
    if (e->dry) return NULL;
    float *p = malloc(numel * sizeof(float));
    if (!p || e->np >= 256) { free(p); *err = ECAPA_E_NOMEM; return NULL; }
    spk_tensor_to_f32(t, p);
    e->ptrs[e->np++] = p;
    e->bytes += numel * sizeof(float);
    return p;
}

static void ld_conv(ecapa *e, const spk_model *m, const char *pfx, convp *c, int o, int i, int k, int *err)
{
    char n[160];
    c->o = o; c->i = i; c->k = k;
    snprintf(n, sizeof n, "%s.weight", pfx); c->w = ld(e, m, n, (size_t)o * i * k, err);
    snprintf(n, sizeof n, "%s.bias", pfx);   c->b = ld(e, m, n, (size_t)o, err);
}

static void ld_bn(ecapa *e, const spk_model *m, const char *pfx, bnp *bn, int c, int *err)
{
    char n[160];
    snprintf(n, sizeof n, "%s.weight", pfx);       float *g  = ld(e, m, n, c, err);
    snprintf(n, sizeof n, "%s.bias", pfx);         float *be = ld(e, m, n, c, err);
    snprintf(n, sizeof n, "%s.running_mean", pfx); float *mu = ld(e, m, n, c, err);
    snprintf(n, sizeof n, "%s.running_var", pfx);  float *va = ld(e, m, n, c, err);
    if (*err || e->dry) return;
    for (int i = 0; i < c; i++) {                  /* in place: g -> s, be -> b */
        double s = (double)g[i] / sqrt((double)va[i] + BN_EPS);
        be[i] = (float)((double)be[i] - (double)mu[i] * s);
        g[i] = (float)s;
    }
    bn->s = g; bn->b = be;
}

static int init_impl(ecapa **out, const spk_model *m, int dry)
{
    *out = NULL;
    ecapa *e = calloc(1, sizeof(*e));
    if (!e) return ECAPA_E_NOMEM;
    e->dry = dry;
    int err = 0;
    char n[128];
    ld_conv(e, m, "model.layer1.conv", &e->l1, CH, NMEL, 5, &err);
    ld_bn(e, m, "model.layer1.bn", &e->l1bn, CH, &err);
    for (int b = 0; b < 3; b++) {
        blockp *k = &e->blk[b];
        k->dil = b + 2;
        snprintf(n, sizeof n, "model.layer%d.se_res2block.0.conv", b + 2); ld_conv(e, m, n, &k->c1, CH, CH, 1, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.0.bn", b + 2);   ld_bn(e, m, n, &k->bn1, CH, &err);
        for (int i = 0; i < SCL - 1; i++) {
            snprintf(n, sizeof n, "model.layer%d.se_res2block.1.convs.%d", b + 2, i); ld_conv(e, m, n, &k->rc[i], WD, WD, 3, &err);
            snprintf(n, sizeof n, "model.layer%d.se_res2block.1.bns.%d", b + 2, i);   ld_bn(e, m, n, &k->rbn[i], WD, &err);
        }
        snprintf(n, sizeof n, "model.layer%d.se_res2block.2.conv", b + 2); ld_conv(e, m, n, &k->c2, CH, CH, 1, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.2.bn", b + 2);   ld_bn(e, m, n, &k->bn2, CH, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.3.linear1.weight", b + 2); k->se1w = ld(e, m, n, ATT * CH, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.3.linear1.bias", b + 2);   k->se1b = ld(e, m, n, ATT, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.3.linear2.weight", b + 2); k->se2w = ld(e, m, n, CH * ATT, &err);
        snprintf(n, sizeof n, "model.layer%d.se_res2block.3.linear2.bias", b + 2);   k->se2b = ld(e, m, n, CH, &err);
    }
    ld_conv(e, m, "model.conv", &e->conv, CC, CC, 1, &err);
    e->p1w = ld(e, m, "model.pool.linear1.weight", (size_t)ATT * 3 * CC, &err);
    e->p1b = ld(e, m, "model.pool.linear1.bias", ATT, &err);
    e->p2w = ld(e, m, "model.pool.linear2.weight", (size_t)CC * ATT, &err);
    e->p2b = ld(e, m, "model.pool.linear2.bias", CC, &err);
    ld_bn(e, m, "model.bn", &e->bn, 2 * CC, &err);
    e->linw = ld(e, m, "model.linear.weight", (size_t)ECAPA_EMB * 2 * CC, &err);
    e->linb = ld(e, m, "model.linear.bias", ECAPA_EMB, &err);
    e->meanvec = ld(e, m, "mean_vec", ECAPA_EMB, &err);
    if (err || dry) { ecapa_free(e); return err; }
    *out = e;
    return 0;
}

int ecapa_init(ecapa **out, const spk_model *m) { return init_impl(out, m, 0); }

int ecapa_check(const spk_model *m)
{
    ecapa *e;
    return init_impl(&e, m, 1);
}

void ecapa_free(ecapa *e)
{
    if (!e) return;
    for (int i = 0; i < e->np; i++) free(e->ptrs[i]);
    free(e);
}

size_t ecapa_weight_bytes(const ecapa *e) { return e ? e->bytes : 0; }
/* ---------- computation; activations are [channel][time] ---------- */

/* y[o][t] = bias[o] + sum_i W[o*ldw + i] * x[i][t]   (x is I x T) */
static void mm(const float *w, int ldw, int O, int I, const float *bias, const float *x, int T, float *y)
{
    for (int o = 0; o < O; o += 4) {
        int no = O - o < 4 ? O - o : 4;
        float *y0 = y + (size_t)o * T;
        for (int r = 0; r < no; r++) {
            float bv = bias ? bias[o + r] : 0.0f;
            float *yr = y0 + (size_t)r * T;
            for (int t = 0; t < T; t++) yr[t] = bv;
        }
        if (no == 4) {
            const float *w0 = w + (size_t)o * ldw, *w1 = w0 + ldw, *w2 = w1 + ldw, *w3 = w2 + ldw;
            float *ya = y0, *yb = y0 + T, *yc = y0 + 2 * (size_t)T, *yd = y0 + 3 * (size_t)T;
            for (int i = 0; i < I; i++) {
                const float *xi = x + (size_t)i * T;
                float a = w0[i], b = w1[i], c = w2[i], d = w3[i];
                for (int t = 0; t < T; t++) {
                    float v = xi[t];
                    ya[t] += a * v; yb[t] += b * v; yc[t] += c * v; yd[t] += d * v;
                }
            }
        } else {
            for (int r = 0; r < no; r++) {
                const float *wr = w + (size_t)(o + r) * ldw;
                float *yr = y0 + (size_t)r * T;
                for (int i = 0; i < I; i++) {
                    const float *xi = x + (size_t)i * T;
                    float a = wr[i];
                    for (int t = 0; t < T; t++) yr[t] += a * xi[t];
                }
            }
        }
    }
}

/* Conv1d with k > 1, dilation dil, symmetric pad = dil*(k-1)/2 */
static void convk(const convp *c, int dil, const float *x, int T, float *y)
{
    int K = c->k, I = c->i, pad = dil * (K - 1) / 2;
    for (int o = 0; o < c->o; o++) {
        float *yo = y + (size_t)o * T;
        for (int t = 0; t < T; t++) yo[t] = c->b[o];
        for (int i = 0; i < I; i++) {
            const float *xi = x + (size_t)i * T;
            const float *wk = c->w + ((size_t)o * I + i) * K;
            for (int k = 0; k < K; k++) {
                int off = k * dil - pad;
                int t0 = off < 0 ? -off : 0, t1 = off > 0 ? T - off : T;
                float a = wk[k];
                const float *xs = xi + off;
                for (int t = t0; t < t1; t++) yo[t] += a * xs[t];
            }
        }
    }
}

static void relu_bn(float *y, int C, int T, const bnp *bn)
{
    for (int c = 0; c < C; c++) {
        float s = bn->s[c], b = bn->b[c], *yc = y + (size_t)c * T;
        for (int t = 0; t < T; t++) { float v = yc[t] > 0.0f ? yc[t] : 0.0f; yc[t] = v * s + b; }
    }
}

static void vec_mm(const float *w, int O, int I, const float *b, const float *x, float *y)
{
    for (int o = 0; o < O; o++) {
        const float *wo = w + (size_t)o * I;
        float s = b ? b[o] : 0.0f;
        for (int i = 0; i < I; i++) s += wo[i] * x[i];
        y[o] = s;
    }
}

/* SE-Res2Block: out = in + SE(bn(relu(conv1x1(Res2(bn(relu(conv1x1(in))))))) */
static void block(const blockp *k, const float *in, float *out, int T, float *a, float *cat, float *wk)
{
    size_t sl = (size_t)WD * T;
    mm(k->c1.w, CH, CH, CH, k->c1.b, in, T, a);
    relu_bn(a, CH, T, &k->bn1);
    for (int i = 0; i < SCL - 1; i++) {
        const float *src = a;
        if (i > 0) {
            const float *p = cat + (i - 1) * sl, *q = a + i * sl;
            for (size_t j = 0; j < sl; j++) wk[j] = p[j] + q[j];
            src = wk;
        }
        convk(&k->rc[i], k->dil, src, T, cat + i * sl);
        relu_bn(cat + i * sl, WD, T, &k->rbn[i]);
    }
    memcpy(cat + (SCL - 1) * sl, a + (SCL - 1) * sl, sl * sizeof(float));
    mm(k->c2.w, CH, CH, CH, k->c2.b, cat, T, out);
    relu_bn(out, CH, T, &k->bn2);
    float s[CH], h[ATT], g[CH];
    for (int c = 0; c < CH; c++) {
        double acc = 0; const float *oc = out + (size_t)c * T;
        for (int t = 0; t < T; t++) acc += oc[t];
        s[c] = (float)(acc / T);
    }
    vec_mm(k->se1w, ATT, CH, k->se1b, s, h);
    for (int j = 0; j < ATT; j++) if (h[j] < 0) h[j] = 0;
    vec_mm(k->se2w, CH, ATT, k->se2b, h, g);
    for (int c = 0; c < CH; c++) {
        float gc = 1.0f / (1.0f + expf(-g[c]));
        float *oc = out + (size_t)c * T; const float *ic = in + (size_t)c * T;
        for (int t = 0; t < T; t++) oc[t] = ic[t] + oc[t] * gc;
    }
}

int ecapa_embed(ecapa *e, const float *feats, int T, float *emb)
{
    if (T < ECAPA_MIN_T) return ECAPA_E_SHORT;
    size_t ST = (size_t)T;
    /* x0 80T | cat3 1536T | R 1536T | wk 64T | att 128T | row T.  R = out1 | a | cat for the blocks; after them x = R */
    size_t need = (80 + 1536 + 1536 + 64 + 128 + 1) * ST;
    float *ws = malloc(need * sizeof(float));
    if (!ws) return ECAPA_E_NOMEM;
    float *x0 = ws, *cat3 = x0 + 80 * ST, *R = cat3 + 1536 * ST, *wk = R + 1536 * ST, *att = wk + 64 * ST, *row = att + 128 * ST;
    float *out1 = R, *a = R + 512 * ST, *cat = R + 1024 * ST, *x = R;

    for (int t = 0; t < T; t++)
        for (int f = 0; f < NMEL; f++) x0[(size_t)f * T + t] = feats[(size_t)t * NMEL + f];
    convk(&e->l1, 1, x0, T, out1);
    relu_bn(out1, CH, T, &e->l1bn);
    block(&e->blk[0], out1, cat3, T, a, cat, wk);
    block(&e->blk[1], cat3, cat3 + 512 * ST, T, a, cat, wk);
    block(&e->blk[2], cat3 + 512 * ST, cat3 + 1024 * ST, T, a, cat, wk);
    mm(e->conv.w, CC, CC, CC, e->conv.b, cat3, T, x);
    for (size_t j = 0; j < (size_t)CC * T; j++) if (x[j] < 0) x[j] = 0;

    /* ASTP with global context */
    float *gm = malloc(sizeof(float) * (CC * 2 + 2 * CC + ATT));
    if (!gm) { free(ws); return ECAPA_E_NOMEM; }
    float *gs = gm + CC, *pooled = gs + CC, *bias1 = pooled + 2 * CC;
    for (int c = 0; c < CC; c++) {
        const float *xc = x + (size_t)c * T;
        double s = 0; for (int t = 0; t < T; t++) s += xc[t];
        double mu = s / T, v = 0;
        for (int t = 0; t < T; t++) { double d = xc[t] - mu; v += d * d; }
        v = v / (T - 1) + 1e-7;
        gm[c] = (float)mu; gs[c] = (float)sqrt(v);
    }
    for (int o = 0; o < ATT; o++) {               /* the constant part of linear1 (gm, gs) */
        const float *wo = e->p1w + (size_t)o * 3 * CC + CC;
        double s = e->p1b[o];
        for (int i = 0; i < 2 * CC; i++) s += (double)wo[i] * gm[i];   /* gm and gs are contiguous */
        bias1[o] = (float)s;
    }
    mm(e->p1w, 3 * CC, ATT, CC, bias1, x, T, att);
    for (size_t j = 0; j < (size_t)ATT * T; j++) att[j] = tanhf(att[j]);
    for (int c = 0; c < CC; c++) {
        const float *w2 = e->p2w + (size_t)c * ATT;
        float b2 = e->p2b[c];
        for (int t = 0; t < T; t++) row[t] = b2;
        for (int j = 0; j < ATT; j++) {
            const float *aj = att + (size_t)j * T; float wv = w2[j];
            for (int t = 0; t < T; t++) row[t] += wv * aj[t];
        }
        float mx = row[0];
        for (int t = 1; t < T; t++) if (row[t] > mx) mx = row[t];
        double z = 0, s1 = 0, s2 = 0;
        const float *xc = x + (size_t)c * T;
        for (int t = 0; t < T; t++) {
            double p = exp((double)row[t] - mx);
            z += p; s1 += p * xc[t]; s2 += p * (double)xc[t] * xc[t];
        }
        double mu = s1 / z, var = s2 / z - mu * mu;
        if (var < 1e-7) var = 1e-7;
        pooled[c] = (float)mu; pooled[CC + c] = (float)sqrt(var);
    }
    for (int i = 0; i < 2 * CC; i++) pooled[i] = pooled[i] * e->bn.s[i] + e->bn.b[i];
    vec_mm(e->linw, ECAPA_EMB, 2 * CC, e->linb, pooled, emb);
    for (int i = 0; i < ECAPA_EMB; i++) emb[i] -= e->meanvec[i];
    free(gm);
    free(ws);
    return 0;
}