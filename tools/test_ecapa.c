/* test_ecapa model.spk out.f32 a.s16 [b.s16 ...]
 * The whole C chain: s16 -> fbank -> CMN -> ECAPA. Writes 192 floats per file, in order. */
#include "../src/fbank.h"
#include "../src/ecapa.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/resource.h>

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s model.spk out.f32 a.s16 ...\n", argv[0]); return 2; }
    double t0 = now();
    spk_model m;
    int r = spk_model_load(&m, argv[1]);
    if (r) { printf("model: %s\n", spk_strerror(r)); return 1; }
    ecapa *e;
    r = ecapa_init(&e, &m);
    spk_model_free(&m);
    if (r) { printf("ecapa_init %d\n", r); return 1; }
    double tl = now() - t0;
    static fbank_ctx fc; fbank_init(&fc);
    FILE *fo = fopen(argv[2], "wb");
    double tsum = 0, asum = 0;
    for (int k = 3; k < argc; k++) {
        FILE *fi = fopen(argv[k], "rb");
        if (!fi) { perror(argv[k]); return 1; }
        fseek(fi, 0, SEEK_END); long sz = ftell(fi); rewind(fi);
        int n = (int)(sz / 2);
        int16_t *pcm = malloc(sz + 2);
        if (fread(pcm, 2, n, fi) != (size_t)n) return 1;
        fclose(fi);
        double t1 = now();
        int T = fbank_num_frames(n);
        float *f = malloc(sizeof(float) * (T + 1) * FB_NMEL);
        fbank_compute(&fc, pcm, n, f);
        fbank_cmn(f, T);
        float emb[ECAPA_EMB];
        r = ecapa_embed(e, f, T, emb);
        tsum += now() - t1; asum += n / 16000.0;
        if (r) { printf("embed %d\n", r); return 1; }
        fwrite(emb, sizeof(float), ECAPA_EMB, fo);
        free(f); free(pcm);
    }
    fclose(fo);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    printf("weights %.1f MB, load %.2f s, %d files, %.1f s of audio in %.2f s (%.3f s per 1 s of audio), peak RSS %.1f MB\n",
           ecapa_weight_bytes(e) / 1e6, tl, argc - 3, asum, tsum, tsum / asum, ru.ru_maxrss / 1024.0);
    ecapa_free(e);
    return 0;
}