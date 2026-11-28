/* test_model model.spk [dump.f32]: checks the file and writes all tensors as f32, in order */
#include "../src/spkmodel.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s model.spk [dump.f32]\n", argv[0]); return 2; }
    spk_model m;
    int r = spk_model_load(&m, argv[1]);
    if (r) { printf("ERROR %d: %s\n", r, spk_strerror(r)); return 1; }
    size_t total = 0;
    FILE *fo = argc > 2 ? fopen(argv[2], "wb") : NULL;
    for (int i = 0; i < m.n; i++) {
        size_t n = spk_tensor_numel(&m.t[i]);
        float *buf = malloc((n ? n : 1) * sizeof(float));
        spk_tensor_to_f32(&m.t[i], buf);
        if (fo) fwrite(buf, sizeof(float), n, fo);
        free(buf);
        total += n;
    }
    if (fo) fclose(fo);
    printf("OK id=%s crc=%08x tensors=%d parameters=%zu\n", m.model_id, m.crc, m.n, total);
    spk_model_free(&m);
    return 0;
}
