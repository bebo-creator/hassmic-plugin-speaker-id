/* Kaldi-compatible fbank for WeSpeaker: 16 kHz, 25/10 ms, 80 mel, hamming,
 * preemph 0.97, remove DC, snip_edges, power spectrum, log, dither 0. */
#ifndef SPK_FBANK_H
#define SPK_FBANK_H
#include <stdint.h>

#define FB_SR    16000
#define FB_WIN   400
#define FB_HOP   160
#define FB_NFFT  512
#define FB_NBIN  (FB_NFFT / 2)
#define FB_NMEL  80

typedef struct {
    double win[FB_WIN];
    double cosv[FB_NFFT / 2];
    double sinv[FB_NFFT / 2];
    int    rev[FB_NFFT];
    int    mel_lo[FB_NMEL];
    int    mel_n[FB_NMEL];
    double mel_w[FB_NMEL][FB_NBIN];
} fbank_ctx;

void fbank_init(fbank_ctx *c);
int  fbank_num_frames(int n_samples);
/* out: num_frames * FB_NMEL; returns the number of frames */
int  fbank_compute(const fbank_ctx *c, const int16_t *pcm, int n, float *out);
/* subtracts the mean over time of each mel channel (CMN, as WeSpeaker does) */
void fbank_cmn(float *feats, int frames);

#endif
