/* Factory fixture: 01Studio, 9C, default QSPI link after FPGA reload.
 * Run with /dev/pdm_array0 closed. This deliberately overruns the FIFO. */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "pdm_fixture.h"
#include "pdm_gain_reference.h"
#include "../pdm_array_usb/pdm_agc.h"

enum {
    ID = 0x00, VERSION = 0x01, MICS = 0x02, DEPTH = 0x03, CONTROL = 0x10, RATE = 0x11,
    MASK_LO = 0x13, MASK_HI = 0x14, FLAGS = 0x20, LEVEL = 0x21, DROPS = 0x26, PEAK = 0x27,
    STATS_READY = 0x2b, EXTENSION = 0x80, PAGE_INFO = 0xfd, PAGE_MASK = 0xfe, PAGE = 0xff, SNAPSHOT = 0x400
};

enum { FRAME = 14 }; /* 2 x S24 plus header and CRC */

static int checked_index(const uint8_t *p, int size)
{
    uint32_t crc = UINT32_MAX;
    for (int i = 0; i < size; ++i) {
        crc ^= p[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (crc & 1 ? 0xedb88320u : 0);
    }
    /* Reflected CRC-32 residue, including four little-endian CRC bytes. */
    if (p[0] != 0xa5 || crc != 0xdebb20e3u)
        return -1;
    return p[1] | p[2] << 8 | p[3] << 16;
}

static int frame_index(const uint8_t *p)
{
    return checked_index(p, FRAME);
}

static int check_replay(drv_spi_inst_t bus, int depth)
{
    uint8_t partial[3 + 2 * FRAME - 1], rx[3 + 32 * FRAME];
    /* Commit frame 0, but leave frame 1 one byte short of its CRC. */
    if (transfer(bus, 0x6b, 2, 0, partial, sizeof(partial)) != depth || frame_index(partial + 3))
        return -1;
    int next = 1;
    while (next < depth) {
        int count = depth - next < 32 ? depth - next : 32;
        if (transfer(bus, 0x6b, count, 0, rx, 3 + count * FRAME) < count ||
            (next == 1 && memcmp(partial + 3 + FRAME, rx + 3, FRAME - 1)))
            return -1;
        for (int i = 0; i < count; ++i, ++next)
            if (frame_index(rx + 3 + i * FRAME) != next)
                return -1;
    }
    usleep(1000);
    if (transfer(bus, 0x6b, 1, 0, rx, 3 + FRAME) < 1)
        return -1;
    int index = frame_index(rx + 3), drops = reg_read(bus, DROPS);
    printf("replay=1 last=%d next=%d gap=%d drops=%d\n", depth - 1, index, index - depth, drops);
    return drops > 0 && index == depth + drops ? drops : -1;
}

static int stop_capture(drv_spi_inst_t bus, int diag)
{
    if (reg_write(bus, CONTROL, 0, 0) || reg_read(bus, FLAGS) || reg_read(bus, LEVEL))
        return -1;
    if (!(diag & SNAPSHOT))
        return 0;
    for (int i = 0; i < 10; i++) {
        int ready = reg_read(bus, STATS_READY);
        if (ready)
            return ready == 1 ? 0 : -1;
    }
    return -1;
}

static int print_identity(drv_spi_inst_t bus)
{
    int diag = reg_read(bus, 9);
    if (diag < 0)
        return 1;
    if (!(diag & (1 << 11)))
        return 0;
    int lo = reg_read(bus, 0x0c), hi = reg_read(bus, 0x0d);
    if (lo < 0 || hi < 0)
        return 1;
    unsigned build = ((unsigned)hi << 16) | (unsigned)lo;
    if (!(diag & (1 << 13))) {
        printf("FPGA: MAP=4 BUILD=%08x GIT=unavailable\n", build);
        return 0;
    }
    lo = reg_read(bus, 0x0e);
    hi = reg_read(bus, 0x0f);
    int flags = reg_read(bus, 0x0b);
    if (lo < 0 || hi < 0 || flags < 0 || ((flags >> 2) & 1) != ((diag >> 5) & 1))
        return 1;
    printf("FPGA: MAP=4 BUILD=%08x ", build);
    if (flags & 2)
        printf("GIT=%04x%04x DIRTY=%d", (unsigned)hi, (unsigned)lo, flags & 1);
    else
        printf("GIT=unavailable");
    printf(" DIAG=%d\n", (flags >> 2) & 1);
    return 0;
}

/* Before opening the capture device: never issue a wake-up or retry a
 * failed first transfer. The following reads only diagnose recovery. */
static int first_only(drv_spi_inst_t bus)
{
    int failed = 0;
    for (int i = 1; i <= 3; i++) {
        uint8_t rx[3];
        int id = transfer(bus, 0x20, ID, 0, rx, sizeof(rx));
        printf("DEVICE_ID #%d: %02x %02x %02x\n", i, rx[0], rx[1], rx[2]);
        if (id != 0xd1)
            failed = 1;
    }
    int mics = reg_read(bus, MICS);
    int depth = reg_read(bus, DEPTH);
    int layout = reg_read(bus, PAGE_INFO), pages = reg_read(bus, PAGE_MASK);
    printf("slots=%d depth=%d layout=%04x pages=%04x\n", mics, depth, layout, pages);
    if (layout != 0x1040 || pages < 0)
        failed = 1;
    if (!((mics == 16 && depth == 512) || (mics == 32 && depth == 256)) ||
        reg_read(bus, VERSION) != 4 || reg_read(bus, FLAGS) != 0 ||
        reg_read(bus, PAGE) != 0 || reg_read(bus, RATE) != 4)
        failed = 1;
    if (!failed)
        failed = print_identity(bus);
    puts(failed ? "FAIL: first access" : "PASS: first access");
    return failed;
}

/* Two identical built-in 1 kHz sources, physical mics 1 and 3 swapped.
 * At 48 kHz, tap 50 must be exactly one PCM sample, including quantization. */
static int check_delay(drv_spi_inst_t bus)
{
    enum { N = 96, TAP = 0x81, TEST = 0xe0 };
    uint8_t rx[3 + N * FRAME];
    double worst = 0;
    int rc = 1;
    int caps = reg_read(bus, 8), diag = reg_read(bus, 9);
    if (caps < 0 || diag < 0 || (caps & 0x208) != 0x208 || (diag & 0x60) != 0x60 ||
        reg_read(bus, FLAGS) || reg_read(bus, RATE) != 4 || reg_read(bus, PAGE) != 0)
        return 1;
    if (reg_write(bus, PAGE, 2, 0) || reg_read(bus, PAGE) != 2)
        return 1;
    if (reg_write(bus, 0x12, 4, 0) || reg_write(bus, MASK_LO, 0xa, 0) || reg_write(bus, MASK_HI, 0, 0) ||
        reg_write(bus, 0x61, 3, 0) || reg_write(bus, 0x63, 1, 0) ||
        reg_write(bus, TAP, 64, 0xe4))
        goto out;
    for (int tap = 0; tap < 64; tap++) {
        if (reg_write(bus, TAP, tap, 0) || reg_read(bus, TAP) != tap ||
            reg_write(bus, TEST, 4, 0) || reg_write(bus, CONTROL, 1, 0) ||
            reg_write(bus, TAP, 0, 0xe5))
            goto out;
        usleep(105000);
        if (transfer(bus, 0x6b, N, 0, rx, sizeof(rx)) < N || reg_write(bus, CONTROL, 0, 0))
            goto out;
        double re[2] = {0}, im[2] = {0};
        int previous = 0;
        for (int n = 0; n < N; n++) {
            uint8_t *frame = rx + 3 + n * FRAME;
            if (frame_index(frame) != n)
                goto out;
            int sample[2];
            for (int j = 0; j < 2; j++) {
                uint8_t *p = frame + 4 + 3*j;
                sample[j] = p[0] + 256*p[1] + 65536*(int8_t)p[2];
                re[j] += sample[j] * cos(n * 2*M_PI/48);
                im[j] -= sample[j] * sin(n * 2*M_PI/48);
            }
            if ((!tap && sample[1] != sample[0]) || (tap == 50 && n && sample[1] != previous))
                goto out;
            previous = sample[0];
        }
        double phase = atan2(im[1]*re[0] - re[1]*im[0], re[1]*re[0] + im[1]*im[0]) * 180/M_PI;
        double error = fabs(phase + tap * 0.15);
        if (error > worst)
            worst = error;
        if (error > 0.02 || tap == 0 || tap == 1 || tap == 50 || tap == 63)
            printf("tap=%d phase=%.5f deg\n", tap, phase);
        if (error > 0.02 || hypot(re[0], im[0]) < 1e6 || hypot(re[1], im[1]) < 1e6)
            goto out;
    }
    printf("64 taps x %d frames, worst phase error %.5f deg\n", N, worst);
    rc = 0;
out:
    if (reg_write(bus, CONTROL, 0, 0) || reg_read(bus, PAGE) != 2 ||
        reg_write(bus, TAP, 0, 0) || reg_write(bus, PAGE, 0, 0) ||
        reg_write(bus, 0x61, 1, 0) || reg_write(bus, 0x63, 3, 0) ||
        reg_write(bus, MASK_LO, 0xffff, 0) ||
        reg_write(bus, MASK_HI, reg_read(bus, MICS) == 32 ? 0xffff : 0, 0))
        return 1;
    return rc;
}

/* PRBS at 48 kHz, slots 1 and 3. Compare only the captured prefix with the
 * free-running FPGA counter: it can already include additional frames. */
static int check_processing(drv_spi_inst_t bus)
{
    enum { N = 192, FIR = 0x1b, THRESH = 0x1d, TEST = 0xe0 };
    uint8_t rx[3 + N * FRAME];
    int rc = 1, audio = reg_read(bus, 8), diag = reg_read(bus, 9);
    double energy[4] = {0};
    if (audio < 0 || diag < 0 || !(audio & 0x400) || (diag & 0x260) != 0x260 ||
        reg_read(bus, MICS) != 16 || reg_read(bus, FLAGS) ||
        reg_write(bus, PAGE, 3, 0) || reg_read(bus, PAGE) != 3)
        return 1;
    if (reg_write(bus, 0x12, 4, 0) || reg_write(bus, MASK_LO, 10, 0) || reg_write(bus, THRESH, 32, 0))
        goto out;
    for (int mode = 0; mode < 4; mode++) {
        if (reg_write(bus, FIR, mode, 0) || reg_read(bus, FIR) != mode ||
            reg_write(bus, TEST, 3, 0) || reg_write(bus, CONTROL, 1, 0) ||
            reg_write(bus, FIR, 0, 0xe5) || reg_write(bus, THRESH, 0, 0xe5))
            goto out;
        usleep(106000);
        if (transfer(bus, 0x6b, N, 0, rx, sizeof(rx)) < N)
            goto out;
        int spikes = reg_read(bus, 0x81);
        if (spikes < 0 || reg_read(bus, 0x85) || stop_capture(bus, diag))
            goto out;
        int stopped = reg_read(bus, 0x81);
        if ((diag & SNAPSHOT) ? stopped < spikes : stopped != 0)
            goto out;
        int prev = 0, step = 0, hits = 0;
        struct pdm_agc agc;
        agc_init(&agc, 18, 48000);
        for (int i = 0; i < N; i++) {
            uint8_t *frame = rx + 3 + i * FRAME;
            if (frame_index(frame) != i)
                goto out;
            int32_t x[2];
            for (int j = 0; j < 2; j++) {
                uint8_t *p = frame + 4 + 3*j;
                x[j] = p[0] + 256*p[1] + 65536*(int8_t)p[2];
            }
            energy[mode] += (double)x[0] * x[0];
            int delta = (x[0] >> 8) - prev;
            if (i >= 2 && ((step >= 32 && delta <= -32) || (step <= -32 && delta >= 32)))
                hits++;
            prev = x[0] >> 8;
            step = delta;
            agc_process(&agc, x, 1, 2, 4);
            if ((unsigned)abs(x[0]) > agc.target || (unsigned)abs(x[1]) > agc.target)
                goto out;
        }
        printf("fir=%d RMS=%.1f hits=%d live=%d gain=%.4f\n", mode, sqrt(energy[mode]/N),
               hits, spikes, (double)agc.gain / AGC_ONE);
        if (spikes < hits || (!mode && !hits))
            goto out;
    }
    if (energy[0] > energy[1] && energy[1] > energy[3] && energy[3] > energy[2] && energy[2] > 0)
        rc = 0;
out:
    if (reg_write(bus, CONTROL, 0, 0) || reg_write(bus, FIR, 0, 0) ||
        reg_write(bus, THRESH, 1024, 0) || reg_write(bus, MASK_LO, 0xffff, 0) ||
        reg_write(bus, PAGE, 0, 0))
        return 1;
    return rc;
}

static int gain_case(drv_spi_inst_t bus, int bytes, int command, int channels, int timestamps)
{
    enum { FORMAT = 0x12, GAIN_CTRL = 0x1e, GAIN = 0x40, A = 0x41, B = 0x4f, TEST = 0xe0,
           UNITY = 4096, BURST = 32 };
    const int duration[] = {1, 64, 256, 1024};
    int steps = duration[command - 2], size = 8 + channels * bytes;
    int first = -1, next = 0, earliest = 0;
    uint8_t rx[3 + BURST * (8 + 16 * 3)];
    /* First half fades out, second half fades in. CH15 is the last
     * transmitted word in both layouts and marks the first changed frame. */
    for (int m = 0; m < 16; m++)
        if (reg_write(bus, GAIN + m, m < 8 ? UNITY : 0, 0))
            return -1;
    if (reg_write(bus, FORMAT, bytes == 2 ? 2 : 4, 0) ||
        reg_write(bus, MASK_LO, channels == 2 ? 0x8002 : 0xffff, 0) ||
        reg_write(bus, TEST, 1, 0) || reg_write(bus, CONTROL, 1, 0) ||
        reg_write(bus, A, 0, 0xe5) || reg_write(bus, GAIN_CTRL, 1, 0) ||
        reg_write(bus, A, 0, 0) || reg_read(bus, A) != 0 ||
        reg_write(bus, GAIN_CTRL, 0, 0) || reg_read(bus, A) != UNITY)
        return -1;
    usleep(100000);
    while (next < 3 * BURST + 512 + steps + BURST) {
        if (next == BURST) {
            if (reg_write(bus, GAIN_CTRL, 1, 0))
                return -1;
            for (int m = 0; m < 16; m++) {
                int target = m < 8 ? 0 : UNITY;
                if (reg_write(bus, GAIN + m, target, 0) || reg_read(bus, GAIN + m) != target)
                    return -1;
            }
            if (reg_read(bus, GAIN_CTRL) != 5)
                return -1;
        }
        if (next == 3 * BURST) {
            /* Queued frames must still have the old gains. SPI timing
             * can move the boundary, but never one mic relative to the other. */
            int queued = reg_read(bus, LEVEL);
            if (queued < 0 || reg_write(bus, GAIN_CTRL, command, 0) ||
                reg_read(bus, A) != 0 || reg_read(bus, B) != UNITY)
                return -1;
            earliest = next + queued;
        }
        for (int tries = 0; ; tries++) {
            int level = reg_read(bus, LEVEL);
            if (level < 0 || tries >= 100)
                return -1;
            if (level >= BURST)
                break;
            usleep(250);
        }
        if (transfer(bus, 0x6b, BURST, 0, rx, 3 + BURST * size) < BURST)
            return -1;
        for (int i = 0; i < BURST; i++, next++) {
            uint8_t *p = rx + 3 + i * size;
            if (checked_index(p, size) != next)
                return -1;
            int got[16];
            for (int ch = 0; ch < channels; ch++) {
                uint8_t *s = p + 4 + ch * bytes;
                got[ch] = bytes == 2 ? s[0] + 256 * (int8_t)s[1] :
                                      s[0] + 256 * s[1] + 65536 * (int8_t)s[2];
            }
            if (first < 0 && got[channels - 1] != 0) {
                if (!earliest || next < earliest)
                    return -1;
                first = next;
            }
            int k = first < 0 ? 0 : next - first + 1;
            int gain = k >= steps ? UNITY : UNITY * k / steps;
            for (int ch = 0; ch < channels; ch++) {
                int mic = channels == 2 ? (ch ? 15 : 1) : ch;
                int expected = gain_sample(mic, next, bytes, mic < 8 ? UNITY - gain : gain, 1);
                if (got[ch] != expected) {
                    printf("index=%d mic=%d step=%d got=%d expected=%d\n", next, mic, k, got[ch], expected);
                    return -1;
                }
            }
        }
        if (first >= 0 && next >= first + steps + 16) {
            /* Compare against the observed PCM edge, not the host's commit time. */
            if (timestamps && (reg_read(bus, 0xe8) != 3 ||
                               reg_read(bus, 0xec) != first || reg_read(bus, 0xed) != 0)) {
                printf("gain apply frame mismatch: PCM first=%d\n", first);
                return -1;
            }
            if (reg_read(bus, GAIN_CTRL) || reg_read(bus, DROPS) ||
                reg_write(bus, CONTROL, 0, 0) || reg_read(bus, A) || reg_read(bus, B) != UNITY)
                return -1;
            printf("PCM%d channels=%d steps=%d first=%d frames=%d\n", bytes * 8, channels, steps, first, next);
            return next;
        }
    }
    return -1;
}

static int check_gain(drv_spi_inst_t bus)
{
    int caps = reg_read(bus, 8), diag = reg_read(bus, 9), total = 0, samples = 0, rc = 1;
    if (caps < 0 || diag < 0 || (caps & 0x18f0) != 0x18f0 || (diag & 0x22) != 0x22 ||
        reg_read(bus, MICS) != 16)
        return 1;
    for (int channels = 2; channels <= 16; channels += 14) {
        for (int bytes = 2; bytes <= 3; bytes++) {
            for (int cmd = 2; cmd <= 5; cmd++) {
                int n = gain_case(bus, bytes, cmd, channels, diag & 0x1000);
                if (n < 0) {
                    printf("PCM%d channels=%d command=%d failed\n", bytes * 8, channels, cmd);
                    goto out;
                }
                total += n;
                samples += n * channels;
            }
        }
    }
    printf("gain cases=16 frames=%d samples=%d timestamps=%s\n", total, samples,
           (diag & 0x1000) ? "checked" : "absent");
    rc = 0;
out:
    if (reg_write(bus, CONTROL, 0, 0) || reg_write(bus, 0x12, 4, 0) ||
        reg_write(bus, MASK_LO, 0xffff, 0))
        return 1;
    for (int m = 0; m < 16; m++)
        if (reg_write(bus, 0x40 + m, 4096, 0))
            return 1;
    return rc;
}

/* Default 9C/16 production image, immediately after SRAM load. */
static int check_controls(drv_spi_inst_t bus)
{
    enum { TIME = 0xe8, LIMIT = 0x1c, PHASE = 0x1f, MUTE = 0x2c, N = 96 };
    uint8_t rx[3 + N * FRAME];
    int caps = reg_read(bus, 8), diag = reg_read(bus, 9), rc = 1;
    if (caps < 0 || diag < 0 || (caps & 0xe020) != 0xe020 || !(diag & 0x1000) ||
        reg_read(bus, MICS) != 16 || reg_read(bus, PHASE) != 0x88 ||
        reg_read(bus, LIMIT) || reg_read(bus, TIME) || reg_read(bus, MUTE))
        return 1;
    for (int odd = 5; odd <= 9; odd++) {
        for (int even = 5; even <= 9; even++) {
            int phase = 16 * odd + even;
            if (reg_write(bus, PHASE, phase, 0) || reg_read(bus, PHASE) != phase)
                goto out;
        }
    }
    if (reg_write(bus, PHASE, 0x48, 0xe4) || reg_write(bus, PHASE, 0x8a, 0xe4) ||
        reg_write(bus, PHASE, 0x88, 0) || reg_write(bus, LIMIT, 32768, 0xe4) ||
        reg_write(bus, LIMIT, 32767, 0) || reg_read(bus, LIMIT) != 32767 || reg_write(bus, 0x12, 4, 0) ||
        reg_write(bus, LIMIT, 1, 0) || reg_write(bus, MASK_LO, 0x8002, 0) ||
        reg_write(bus, MUTE, 2, 0) || reg_read(bus, MUTE) != 2 ||
        reg_write(bus, CONTROL, 1, 0) || reg_write(bus, PHASE, 0x77, 0xe5) ||
        reg_write(bus, LIMIT, 0, 0xe5))
        goto out;
    usleep(105000);
    if (reg_read(bus, TIME) != 1 || transfer(bus, 0x6b, N, 0, rx, sizeof(rx)) < N)
        goto out;
    int peak = 0;
    for (int i = 0; i < N; i++) {
        uint8_t *p = rx + 3 + i * FRAME;
        if (frame_index(p) != i || p[4] || p[5] || p[6])
            goto out;
        int sample = abs(p[7] + 256 * p[8] + 65536 * (int8_t)p[9]);
        if (sample > peak)
            peak = sample;
    }
    if (!peak || peak > 256 || reg_write(bus, MUTE, 0, 0))
        goto out;
    usleep(1000);
    if (reg_read(bus, TIME) != 3 || reg_read(bus, 0xec) < N ||
        reg_read(bus, 0xed) || reg_read(bus, 0x41) != 4096 || reg_read(bus, DROPS))
        goto out;
    printf("phases=25 muted=CH1 CH15_peak=%d unmute_frame=%d\n", peak, reg_read(bus, 0xec));
    rc = 0;
out:
    if (reg_write(bus, CONTROL, 0, 0) || reg_write(bus, LIMIT, 0, 0) ||
        reg_write(bus, PHASE, 0x88, 0) || reg_write(bus, MUTE, 0, 0) ||
        reg_write(bus, MASK_LO, 0xffff, 0))
        return 1;
    return rc;
}

int main(int argc, char **argv)
{
    drv_spi_inst_t bus = NULL;
    int rc = 1, running = 0;
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--first-only") && strcmp(argv[1], "--delay") &&
                     strcmp(argv[1], "--processing") && strcmp(argv[1], "--gain") &&
                     strcmp(argv[1], "--controls"))) {
        puts("usage: pdm_probe.elf [--first-only|--delay|--processing|--gain|--controls]");
        return 1;
    }
    if (drv_spi_inst_create(1, true, SPI_HAL_MODE_0, 10000000, 8, 14, 4, &bus))
        return 1;
    if (argc == 2) {
        rc = first_only(bus);
        if (!rc && !strcmp(argv[1], "--controls")) {
            rc = check_controls(bus);
            puts(rc ? "FAIL: capture controls" : "PASS: capture controls");
        }
        if (!rc && !strcmp(argv[1], "--gain")) {
            rc = check_gain(bus);
            puts(rc ? "FAIL: live gain" : "PASS: live gain");
        }
        if (!rc && !strcmp(argv[1], "--processing")) {
            rc = check_processing(bus);
            puts(rc ? "FAIL: processing" : "PASS: processing");
        }
        if (!rc && !strcmp(argv[1], "--delay")) {
            rc = check_delay(bus);
            puts(rc ? "FAIL: PDM delay" : "PASS: PDM delay");
        }
        drv_spi_inst_destroy(&bus);
        return rc;
    }

    int id = reg_read(bus, ID); /* No wake-up clocks before this request. */
    printf("first ID=%04x\n", id);
    if (id != 0xd1 || reg_read(bus, VERSION) != 4 || reg_read(bus, FLAGS) != 0 ||
        reg_read(bus, PAGE) != 0 || reg_read(bus, RATE) != 4)
        goto out;
    int mics = reg_read(bus, MICS), depth = reg_read(bus, DEPTH), diag = reg_read(bus, 9);
    if (diag < 0 || print_identity(bus) || !((mics == 16 && depth == 512) || (mics == 32 && depth == 256)))
        goto out;
    if (request(bus, 0x6b, 0, 0xe1) != 0 || request(bus, 0x20, EXTENSION, 0xe2) < 0 ||
        reg_write(bus, ID, 0, 0xe3) || reg_write(bus, RATE, 5, 0xe4) ||
        reg_read(bus, ID) != id || reg_read(bus, RATE) != 4)
        goto out;
    int pages = reg_read(bus, PAGE_MASK);
    if (pages < 0 || reg_read(bus, PAGE_INFO) != 0x1040)
        goto out;
    for (int page = 15; page >= 0; page--)
        if (reg_write(bus, PAGE, page, 0) || reg_read(bus, PAGE) != page ||
            (!(pages & (1 << page)) && request(bus, 0x20, EXTENSION, 0xe2) < 0) ||
            reg_read(bus, PAGE_MASK) != pages || reg_read(bus, ID) != id)
            goto out;

    /* Slow the producer so the host can drain without a second overrun. */
    running = 1;
    if (reg_write(bus, 0x12, 4, 0) || reg_write(bus, MASK_LO, 3, 0) ||
        reg_write(bus, MASK_HI, 0, 0) || reg_write(bus, RATE, 0, 0) ||
        reg_write(bus, CONTROL, 1, 0) || reg_write(bus, RATE, 4, 0xe5) || reg_read(bus, RATE) != 0)
        goto out;
    usleep(200000); /* 100 ms warmup plus more than one FIFO, without reads. */
    int level = reg_read(bus, LEVEL), peak = reg_read(bus, PEAK), drops = reg_read(bus, DROPS);
    printf("FIFO=%d/%d peak=%d drops=%d\n", level, depth, peak, drops);
    if (level != depth || peak != depth || drops <= 0 || reg_read(bus, FLAGS) != 3)
        goto out;
    int gap = check_replay(bus, depth);
    if (gap < 0 || reg_read(bus, FLAGS) != 3 || stop_capture(bus, diag))
        goto out;
    int saved = reg_read(bus, DROPS), high = reg_read(bus, PEAK);
    printf("STOP snapshot=%d drops=%d peak=%d\n", !!(diag & SNAPSHOT), saved, high);
    if (saved != (diag & SNAPSHOT ? gap : 0) || high != (diag & SNAPSHOT ? depth : 0))
        goto out;
    /* A second STOP retains the snapshot; START resets it before the first frame. */
    if (stop_capture(bus, diag) || reg_read(bus, DROPS) != saved || reg_read(bus, PEAK) != high ||
        reg_write(bus, CONTROL, 1, 0) || ((diag & SNAPSHOT) && reg_read(bus, STATS_READY)) ||
        reg_read(bus, DROPS) || reg_read(bus, PEAK) || stop_capture(bus, diag))
        goto out;
    if (reg_write(bus, MASK_LO, 0xffff, 0) || reg_write(bus, MASK_HI, mics == 32 ? 0xffff : 0, 0) ||
        reg_write(bus, RATE, 4, 0))
        goto out;
    running = 0;
    rc = 0;
out:
    if (running)
        reg_write(bus, CONTROL, 0, 0);
    if (id == 0xd1 && reg_read(bus, FLAGS) == 0)
        reg_write(bus, PAGE, 0, 0);
    drv_spi_inst_destroy(&bus);
    puts(rc ? "FAIL: QSPI fixture" : "PASS: first command, E1-E5, pages, replay, overflow gap and STOP");
    return rc;
}
