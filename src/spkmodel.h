/* Reader of .spk (version 1). The format is described in tools/spkfile.py. */
#ifndef SPK_MODEL_H
#define SPK_MODEL_H
#include <stddef.h>
#include <stdint.h>

#define SPK_DT_F32 0
#define SPK_DT_I8  1
#define SPK_DT_F16 2
#define SPK_MAX_DIMS 4

enum {
    SPK_OK = 0, SPK_E_IO = -1, SPK_E_SHORT = -2, SPK_E_MAGIC = -3, SPK_E_VERSION = -4,
    SPK_E_SIZE = -5, SPK_E_CRC = -6, SPK_E_TABLE = -7, SPK_E_NOMEM = -8
};

typedef struct {
    char           name[96];
    int            dtype;
    int            ndim;
    uint32_t       dims[SPK_MAX_DIMS];
    const uint8_t *data;
    uint32_t       nbytes;
} spk_tensor;

typedef struct {
    uint8_t    *buf;       /* the whole file */
    size_t      size;
    int         own;       /* 1: buf was allocated here */
    int         n;
    spk_tensor *t;
    uint32_t    crc;
    char        model_id[37];
} spk_model;

uint32_t spk_crc32(uint32_t crc, const uint8_t *p, size_t n);
/* buf has to live while the model is used; own = 1 -> spk_model_free frees it */
int  spk_model_parse(spk_model *m, uint8_t *buf, size_t size, int own);
int  spk_model_load(spk_model *m, const char *path);
void spk_model_free(spk_model *m);
const spk_tensor *spk_model_find(const spk_model *m, const char *name);
size_t spk_tensor_numel(const spk_tensor *t);
/* decodes to f32; out has to hold numel values */
int  spk_tensor_to_f32(const spk_tensor *t, float *out);
float spk_f16_to_f32(uint16_t h);
const char *spk_strerror(int e);

#endif
