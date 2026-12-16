#ifndef PDM_AGC_H
#define PDM_AGC_H

#include <stdint.h>

/* Linked peak AGC. Track peaks in the signed 24-bit domain (FS 8000000),
 * with a single Q24 gain for the entire array. No buffering or lookahead. */
#define AGC_ONE (1u << 24)
struct pdm_agc {
    uint32_t target, gain, ceiling;
    uint32_t window, frames, peak, release;
};

static inline void agc_init(struct pdm_agc *a, unsigned db, unsigned rate)
{
    *a = (struct pdm_agc){
        .target = db == 6 ? 4009498 : db == 12 ? 2009509 : db == 18 ? 1007140 : 0,
        .gain = AGC_ONE, .ceiling = AGC_ONE, .window = rate / 100, .release = rate / 2
    };
}

static inline void agc_process(struct pdm_agc *a, void *data, unsigned frames,
                               unsigned channels, unsigned format)
{
    if (!a->target)
        return;
    int16_t *s = data;
    int32_t *l = data;
    for (unsigned n = 0; n < frames; n++) {
        uint32_t peak = 0;
        for (unsigned i = 0; i < channels; i++) {
            int32_t x = format == 2 ? s[i] * 256 : l[i];
            uint32_t magnitude = x < 0 ? 0u - (uint32_t)x : (uint32_t)x;
            if (format == 5)
                magnitude = (magnitude + 255) >> 8;
            if (magnitude > peak)
                peak = magnitude;
        }
        if (peak > a->peak)
            a->peak = peak;
        if (++a->frames == a->window) {
            /* Quiet windows return to unity rather than boosting the noise floor. */
            uint64_t desired = a->peak < 8000 ? AGC_ONE : (uint64_t)a->target * AGC_ONE / a->peak;
            a->ceiling = desired > 8 * AGC_ONE ? 8 * AGC_ONE : (uint32_t)desired;
            a->frames = a->peak = 0;
        }
        int32_t diff = (int32_t)a->ceiling - (int32_t)a->gain;
        a->gain += diff / (int32_t)a->release;
        if ((uint64_t)peak * a->gain > (uint64_t)a->target * AGC_ONE) {
            a->gain = (uint64_t)a->target * AGC_ONE / peak;
            a->ceiling = a->gain;
        }
        for (unsigned i = 0; i < channels; i++) {
            int64_t v = (int64_t)(format == 2 ? s[i] : l[i]) * a->gain;
            int32_t y = (v + AGC_ONE / 2) >> 24;
            if (format == 2)
                s[i] = y;
            else
                l[i] = y;
        }
        if (format == 2)
            s += channels;
        else
            l += channels;
    }
}
#endif
