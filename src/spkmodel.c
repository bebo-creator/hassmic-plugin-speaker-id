#include "spkmodel.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc_tab[256];
static int crc_ready;

uint32_t spk_crc32(uint32_t crc, const uint8_t *p, size_t n)
{
    if (!crc_ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_tab[i] = c;
        }
        crc_ready = 1;
    }
    crc = ~crc;
    while (n--) crc = crc_tab[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

const char *spk_strerror(int e)
{
    switch (e) {
    case SPK_OK: return "ok";
    case SPK_E_IO: return "cannot read it";
    case SPK_E_SHORT: return "too short";
    case SPK_E_MAGIC: return "not a .spk file";
    case SPK_E_VERSION: return "unknown version";
    case SPK_E_SIZE: return "wrong size";
    case SPK_E_CRC: return "checksum mismatch";
    case SPK_E_TABLE: return "damaged table";
    case SPK_E_NOMEM: return "no memory";
    }
    return "?";
}

size_t spk_tensor_numel(const spk_tensor *t)
{
    size_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->dims[i];
    return n;
}

static size_t expected_bytes(const spk_tensor *t)
{
    size_t n = spk_tensor_numel(t);
    switch (t->dtype) {
    case SPK_DT_F32: return n * 4;
    case SPK_DT_F16: return n * 2;
    case SPK_DT_I8:  return t->ndim ? (size_t)t->dims[0] * 4 + n : 0;
    }
    return 0;
}

int spk_model_parse(spk_model *m, uint8_t *buf, size_t size, int own)
{
    memset(m, 0, sizeof(*m));
    m->buf = buf; m->size = size; m->own = own;
    if (size < 64) return SPK_E_SHORT;
    if (memcmp(buf, "SPKM", 4)) return SPK_E_MAGIC;
    if (rd32(buf + 4) != 1) return SPK_E_VERSION;
    uint32_t n = rd32(buf + 8), toff = rd32(buf + 12), doff = rd32(buf + 16), dsize = rd32(buf + 20);
    m->crc = rd32(buf + 24);
    memcpy(m->model_id, buf + 28, 36); m->model_id[36] = 0;
    if (toff != 64 || doff < toff || (uint64_t)doff + dsize != size || n == 0 || n > 4096) return SPK_E_SIZE;
    if (spk_crc32(0, buf + 64, size - 64) != m->crc) return SPK_E_CRC;
    m->t = calloc(n, sizeof(spk_tensor));
    if (!m->t) return SPK_E_NOMEM;
    m->n = (int)n;
    size_t p = toff;
    for (uint32_t i = 0; i < n; i++) {
        spk_tensor *t = &m->t[i];
        if (p + 2 > doff) return SPK_E_TABLE;
        uint16_t ln = rd16(buf + p); p += 2;
        if (ln == 0 || ln >= sizeof(t->name) || p + ln + 2 > doff) return SPK_E_TABLE;
        memcpy(t->name, buf + p, ln); t->name[ln] = 0; p += ln;
        t->dtype = buf[p]; t->ndim = buf[p + 1]; p += 2;
        if (t->ndim > SPK_MAX_DIMS || t->dtype > SPK_DT_F16 || p + 4u * t->ndim + 8 > doff) return SPK_E_TABLE;
        for (int d = 0; d < t->ndim; d++) { t->dims[d] = rd32(buf + p); p += 4; }
        uint32_t off = rd32(buf + p), nb = rd32(buf + p + 4); p += 8;
        if ((uint64_t)off + nb > dsize || (off & 15)) return SPK_E_TABLE;
        t->data = buf + doff + off; t->nbytes = nb;
        if (expected_bytes(t) != nb) return SPK_E_TABLE;
        if (t->dtype == SPK_DT_I8 && t->ndim == 0) return SPK_E_TABLE;
    }
    return SPK_OK;
}

int spk_model_load(spk_model *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) return SPK_E_IO;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return SPK_E_IO; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return SPK_E_IO; }
    rewind(f);
    uint8_t *buf = malloc(sz ? (size_t)sz : 1);
    if (!buf) { fclose(f); return SPK_E_NOMEM; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return SPK_E_IO; }
    int r = spk_model_parse(m, buf, (size_t)sz, 1);
    if (r) spk_model_free(m);
    return r;
}

void spk_model_free(spk_model *m)
{
    if (m->own) free(m->buf);
    free(m->t);
    memset(m, 0, sizeof(*m));
}

const spk_tensor *spk_model_find(const spk_model *m, const char *name)
{
    for (int i = 0; i < m->n; i++) if (!strcmp(m->t[i].name, name)) return &m->t[i];
    return NULL;
}

float spk_f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, f = h & 0x3FF, o;
    if (e == 0) {
        if (f == 0) o = s;
        else { /* subnormal */
            e = 127 - 15 + 1;
            while (!(f & 0x400)) { f <<= 1; e--; }
            f &= 0x3FF;
            o = s | (e << 23) | (f << 13);
        }
    } else if (e == 31) o = s | 0x7F800000u | (f << 13);
    else o = s | ((e + 127 - 15) << 23) | (f << 13);
    float r; memcpy(&r, &o, 4); return r;
}

int spk_tensor_to_f32(const spk_tensor *t, float *out)
{
    size_t n = spk_tensor_numel(t);
    switch (t->dtype) {
    case SPK_DT_F32: memcpy(out, t->data, n * 4); return SPK_OK;
    case SPK_DT_F16:
        for (size_t i = 0; i < n; i++) out[i] = spk_f16_to_f32(rd16(t->data + 2 * i));
        return SPK_OK;
    case SPK_DT_I8: {
        size_t rows = t->dims[0], cols = n / rows;
        const int8_t *q = (const int8_t *)(t->data + rows * 4);
        for (size_t r = 0; r < rows; r++) {
            float sc; memcpy(&sc, t->data + 4 * r, 4);
            for (size_t c = 0; c < cols; c++) out[r * cols + c] = sc * q[r * cols + c];
        }
        return SPK_OK;
    }
    }
    return SPK_E_TABLE;
}
