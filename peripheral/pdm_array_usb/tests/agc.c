#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../pdm_agc.h"

int main(void)
{
    struct pdm_agc a, b;
    int32_t x[32], y[32];
    const unsigned rates[] = {8000, 16000, 24000, 32000, 48000};
    for (unsigned r = 0; r < 5; ++r) {
        for (int db = 6; db <= 18; db += 6) {
            agc_init(&a, db, rates[r]);
            for (unsigned i = 0; i < rates[r]; i++) {
                x[0] = 10000;
                x[1] = -20000;
                agc_process(&a, x, 1, 2, 4);
                assert(abs(2 * x[0] + x[1]) <= 1);
            }
            assert(a.gain > 6 * AGC_ONE && a.gain <= 8 * AGC_ONE);
            for (int i = 0; i < 32; i++)
                x[i] = i % 2 ? 8388607 : -8388608;
            agc_process(&a, x, 1, 32, 4);
            assert(abs(x[0] + (int)a.target) <= 1 && abs(x[1] - (int)a.target) <= 1);
            for (unsigned i = 0; i < 2 * rates[r]; i++) {
                x[0] = 0;
                agc_process(&a, x, 1, 1, 4);
                assert(!x[0]);
            }
            assert(a.gain <= AGC_ONE && a.gain > 95 * AGC_ONE / 100);
        }
    }
    agc_init(&a, 12, 48000);
    b = a;
    for (int i = 0; i < 32; i++)
        x[i] = y[i] = (i - 15) * 50000000;
    agc_process(&a, x, 16, 2, 5);
    for (int i = 0; i < 16; i++)
        agc_process(&b, y + 2*i, 1, 2, 5);
    assert(!memcmp(x, y, sizeof(x)));
    for (int i = 0; i < 32; i++)
        assert(abs(x[i]) <= (int)a.target * 256);
    agc_init(&a, 12, 48000);
    x[0] = 123456789;
    agc_process(&a, x, 1, 1, 5);
    assert(x[0] == 123456789);
    x[0] = INT32_MIN;
    agc_process(&a, x, 1, 1, 5);
    assert(x[0] == -(int)a.target * 256);
    int16_t s[] = {-16384, 8192, 4096};
    agc_init(&a, 0, 48000);
    agc_process(&a, s, 1, 3, 2);
    assert(s[0] == -16384);
    agc_init(&a, 12, 48000);
    agc_process(&a, s, 1, 3, 2);
    assert(abs(s[0] + 7850) <= 1 && abs(s[0] + 2 * s[1]) <= 1);
    puts("PASS: linked AGC, 5 rates, 3 formats, ratio, limit, silence, chunking");
    return 0;
}
