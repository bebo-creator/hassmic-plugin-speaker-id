/* test_fbank in.s16le out.f32 [cmn] */
#include "../src/fbank.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s in.s16le out.f32 [cmn]\n", argv[0]); return 2; }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("in"); return 1; }
    fseek(fi, 0, SEEK_END); long sz = ftell(fi); fseek(fi, 0, SEEK_SET);
    int n = (int)(sz / 2);
    int16_t *pcm = malloc(sz ? sz : 2);
    if (fread(pcm, 2, n, fi) != (size_t)n) { fprintf(stderr, "short read\n"); return 1; }
    fclose(fi);
    static fbank_ctx c;
    fbank_init(&c);
    int nf = fbank_num_frames(n);
    float *out = malloc(sizeof(float) * (nf ? nf : 1) * FB_NMEL);
    fbank_compute(&c, pcm, n, out);
    if (argc > 3 && !strcmp(argv[3], "cmn")) fbank_cmn(out, nf);
    FILE *fo = fopen(argv[2], "wb");
    fwrite(out, sizeof(float), (size_t)nf * FB_NMEL, fo);
    fclose(fo);
    printf("%d\n", nf);
    return 0;
}
