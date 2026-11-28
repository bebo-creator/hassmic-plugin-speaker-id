#include "fbank.h"
#include <math.h>
#include <float.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double mel_scale(double f) { return 1127.0 * log(1.0 + f / 700.0); }

void fbank_init(fbank_ctx *c)
{
    memset(c, 0, sizeof(*c));
    for (int i = 0; i < FB_WIN; i++)
        c->win[i] = 0.54 - 0.46 * cos(2.0 * M_PI * i / (FB_WIN - 1));
    for (int k = 0; k < FB_NFFT / 2; k++) {
        c->cosv[k] = cos(2.0 * M_PI * k / FB_NFFT);
        c->sinv[k] = sin(2.0 * M_PI * k / FB_NFFT);
    }
    int bits = 0;
    while ((1 << bits) < FB_NFFT) bits++;
    for (int i = 0; i < FB_NFFT; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        c->rev[i] = r;
    }
    /* Kaldi MelBanks: low_freq 20, high_freq = nyquist */
    double fft_bin_width = (double)FB_SR / FB_NFFT;
    double mel_lo = mel_scale(20.0), mel_hi = mel_scale(FB_SR / 2.0);
    double delta = (mel_hi - mel_lo) / (FB_NMEL + 1);
    for (int m = 0; m < FB_NMEL; m++) {
        double left = mel_lo + m * delta, center = left + delta, right = center + delta;
        int first = -1, last = -1;
        for (int i = 0; i < FB_NBIN; i++) {
            double mel = mel_scale(fft_bin_width * i);
            if (mel > left && mel < right) {
                double w = (mel <= center) ? (mel - left) / (center - left)
                                           : (right - mel) / (right - center);
                if (first < 0) first = i;
                last = i;
                c->mel_w[m][i - first] = w;
            }
        }
        c->mel_lo[m] = first < 0 ? 0 : first;
        c->mel_n[m]  = first < 0 ? 0 : last - first + 1;
    }
}

int fbank_num_frames(int n)
{
    if (n < FB_WIN) return 0;
    return 1 + (n - FB_WIN) / FB_HOP;
}

static void fft(const fbank_ctx *c, double *re, double *im)
{
    for (int i = 0; i < FB_NFFT; i++) {
        int j = c->rev[i];
        if (j > i) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= FB_NFFT; len <<= 1) {
        int half = len >> 1, step = FB_NFFT / len;
        for (int i = 0; i < FB_NFFT; i += len)
            for (int k = 0; k < half; k++) {
                double wr = c->cosv[k * step], wi = -c->sinv[k * step];
                int a = i + k, b = a + half;
                double tr = re[b] * wr - im[b] * wi;
                double ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr;        im[a] += ti;
            }
    }
}

int fbank_compute(const fbank_ctx *c, const int16_t *pcm, int n, float *out)
{
    int nf = fbank_num_frames(n);
    double re[FB_NFFT], im[FB_NFFT], pw[FB_NBIN];
    for (int f = 0; f < nf; f++) {
        const int16_t *s = pcm + (long)f * FB_HOP;
        double mean = 0.0;
        for (int i = 0; i < FB_WIN; i++) { re[i] = s[i]; mean += re[i]; }
        mean /= FB_WIN;
        for (int i = 0; i < FB_WIN; i++) re[i] -= mean;
        for (int i = FB_WIN - 1; i > 0; i--) re[i] -= 0.97 * re[i - 1];
        re[0] -= 0.97 * re[0];
        for (int i = 0; i < FB_WIN; i++) re[i] *= c->win[i];
        for (int i = FB_WIN; i < FB_NFFT; i++) re[i] = 0.0;
        memset(im, 0, sizeof(im));
        fft(c, re, im);
        for (int k = 0; k < FB_NBIN; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
        float *o = out + (long)f * FB_NMEL;
        for (int m = 0; m < FB_NMEL; m++) {
            double e = 0.0;
            const double *w = c->mel_w[m];
            const double *p = pw + c->mel_lo[m];
            for (int j = 0; j < c->mel_n[m]; j++) e += w[j] * p[j];
            if (e < FLT_EPSILON) e = FLT_EPSILON;
            o[m] = (float)log(e);
        }
    }
    return nf;
}

void fbank_cmn(float *feats, int frames)
{
    if (frames <= 0) return;
    for (int m = 0; m < FB_NMEL; m++) {
        double s = 0.0;
        for (int f = 0; f < frames; f++) s += feats[(long)f * FB_NMEL + m];
        float mean = (float)(s / frames);
        for (int f = 0; f < frames; f++) feats[(long)f * FB_NMEL + m] -= mean;
    }
}
