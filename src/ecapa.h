/* ECAPA-TDNN 512 (WeSpeaker, VoxCeleb) on weights from a .spk */
#ifndef SPK_ECAPA_H
#define SPK_ECAPA_H
#include <stddef.h>
#include "spkmodel.h"

#define ECAPA_EMB      192
#define ECAPA_MIN_T    2      /* ASTP needs at least 2 frames (divides by T-1) */

typedef struct ecapa ecapa;

/* decodes the weights to f32; the model may be freed after it */
int    ecapa_init(ecapa **out, const spk_model *m);
/* only checks that the model has the tensors needed, of the sizes needed (no weights allocated): 0 or ECAPA_E_* */
int    ecapa_check(const spk_model *m);
void   ecapa_free(ecapa *e);
size_t ecapa_weight_bytes(const ecapa *e);
/* feats: [T][80] after CMN; emb: 192 floats (not normalised) */
int    ecapa_embed(ecapa *e, const float *feats, int T, float *emb);

enum { ECAPA_E_MISSING = -20, ECAPA_E_SHAPE = -21, ECAPA_E_SHORT = -22, ECAPA_E_NOMEM = -23 };

#endif