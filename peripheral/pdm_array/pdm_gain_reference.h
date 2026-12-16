#ifndef PDM_GAIN_REFERENCE_H
#define PDM_GAIN_REFERENCE_H

#include <stdint.h>

/* TEST_MODE=1, gains 0..unity. Round at FIFO precision first, then
 * round again if the selected output is narrower. */
static inline int gain_sample(int mic, int frame, int bytes, int gain, int wide)
{
    int raw = ((mic << 17) + frame * (bytes == 2 ? 256 : 1)) & 0x3fffff;
    if (raw & 0x200000)
        raw -= 0x400000;
    int64_t product = (int64_t)raw * gain;
    int pcm = wide ? (product + 8) >> 4 : (product + 2048) >> 12;
    int shift = ((wide ? 4 : 3) - bytes) * 8;
    if (shift > 0)
        return (pcm + (1 << (shift - 1))) >> shift;
    return shift ? pcm * 256 : pcm;
}

#endif
