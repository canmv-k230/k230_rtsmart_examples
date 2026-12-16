/* Native acceptance checks. No serial audio transport, no SD writes during capture. */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "acceptance.h"
#include "pdm_gain_reference.h"

/* The kernel keeps draining the FIFO while SET_GAIN verifies and commits
 * all physical mics. Slot 1 (physical mic 15) marks the actual transition,
 * since queued frames can precede it by an arbitrary number of reads. */
static int gain_segment(drv_pdm_array_inst_t dev, const drv_pdm_array_stream_t *stream,
                        const uint8_t *map, uint32_t *next, int old, int target, int steps, int wide,
                        uint32_t *applied)
{
    enum { BLOCK = 128 };
    union {
        int16_t s16[BLOCK * 16];
        int32_t s32[BLOCK * 16];
    } pcm = {0}; /* Fault in the destination pages before the RT-Smart ioctl. */
    int narrow = stream->format == DRV_PDM_ARRAY_FMT_S16;
    int bytes = stream->format == DRV_PDM_ARRAY_FMT_S24 ? 3 : stream->sample_bytes;
    int progress = 0;
    uint32_t start = *next;
    while (*next - start < 8192) {
        uint32_t first;
        int n = drv_pdm_array_read(dev, &pcm, BLOCK, 1000, &first);
        if (n <= 0)
            return n ? n : -ETIMEDOUT;
        if (first != *next || n > BLOCK)
            return -EPROTO;
        for (int i = 0; i < n; i++, (*next)++) {
            int observed = narrow ? pcm.s16[16*i + 1] : pcm.s32[16*i + 1];
            int prior = gain_sample(15, *next, bytes, old, wide);
            if (!progress && observed != prior)
                *applied = *next;
            if (progress || observed != prior)
                progress++;
            int weight = progress >= steps ? target : old + (target - old) * progress / steps;
            for (int slot = 0; slot < 16; slot++) {
                int mic = map[slot], pos = 16*i + slot;
                int gain = mic < 8 ? (int)DRV_PDM_ARRAY_GAIN_UNITY - weight : weight;
                int expected = gain_sample(mic, *next, bytes, gain, wide);
                int got = narrow ? pcm.s16[pos] : pcm.s32[pos];
                if (expected != got) {
                    printf("index=%u slot=%d mic=%d step=%d got=%d expected=%d\n",
                           *next, slot, mic, progress, got, expected);
                    return -EBADMSG;
                }
            }
        }
        if (!steps || progress >= steps + 16)
            return 0;
    }
    return -ETIMEDOUT;
}

int pdm_check_gain(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const drv_pdm_array_cfg_t *cfg)
{
    static const unsigned frames[] = {0, 64, 256, 1024};
    drv_pdm_array_options_t opts = {.test = 1, .map_count = 16};
    drv_pdm_array_stream_t stream;
    drv_pdm_array_stats_t stats;
    uint16_t gain[16], actual[16];
    uint32_t next = 0, applied = 0;
    int wide = !!(info->format_mask & DRV_PDM_ARRAY_FIFO_32BIT);
    drv_pdm_array_timing_t initial, current;
    int old = 0, ret;

    if (info->mics != 16 || !(info->diag_caps & 0x20))
        return -ENOSYS;
    for (int m = 0; m < 16; m++) {
        opts.map[m] = m;
        gain[m] = m < 8 ? DRV_PDM_ARRAY_GAIN_UNITY : 0;
    }
    opts.map[1] = 15;
    opts.map[15] = 1;
    if ((ret = drv_pdm_array_set_gain(dev, 0, 16, gain)) ||
        (ret = drv_pdm_array_start_ext(dev, cfg, &opts, &stream)))
        return ret;
    if (stream.channels != 16 || stream.format != cfg->format || stream.rate != cfg->rate ||
        stream.frame_bytes != 16 * (cfg->format == DRV_PDM_ARRAY_FMT_S16 ? 2u : 4u)) {
        ret = -EPROTO;
        goto stop;
    }
    if ((ret = gain_segment(dev, &stream, opts.map, &next, 0, 0, 0, wide, &applied)))
        goto stop;
    if (info->diag_caps & 0x1000) {
        if ((ret = drv_pdm_array_get_timing(dev, &initial)))
            goto stop;
        if (initial.valid != 1 || !initial.epoch) {
            ret = -EPROTO;
            goto stop;
        }
    }
    for (unsigned i = 0; i < sizeof(frames) / sizeof(frames[0]); i++) {
        int target = DRV_PDM_ARRAY_GAIN_UNITY - old;
        for (int m = 0; m < 16; m++)
            gain[m] = m < 8 ? old : target;
        ret = frames[i] == 256 ? drv_pdm_array_set_gain(dev, 0, 16, gain) :
              drv_pdm_array_set_gain_ramp(dev, 0, 16, gain, frames[i]);
        if (ret)
            goto stop;
        if (frames[i] == 1024 && drv_pdm_array_set_gain_ramp(dev, 0, 1, gain, 0) != -EBUSY) {
            ret = -EPROTO;
            goto stop;
        }
        if ((ret = drv_pdm_array_get_gain(dev, 0, 16, actual)))
            goto stop;
        if (memcmp(actual, gain, sizeof(gain))) {
            ret = -EBADMSG;
            goto stop;
        }
        if ((ret = gain_segment(dev, &stream, opts.map, &next, old, target, frames[i] ? frames[i] : 1,
                                wide, &applied)))
            goto stop;
        if (info->diag_caps & 0x1000) {
            if ((ret = drv_pdm_array_get_timing(dev, &current)))
                goto stop;
            printf("epoch=%" PRIu64 " ramp=%u apply=%u observed=%u\n", current.epoch, frames[i],
                   current.apply_frame, applied);
            if (current.valid != 3 || current.epoch != initial.epoch || current.apply_frame != applied) {
                ret = -EPROTO;
                goto stop;
            }
        }
        old = target;
    }
    if ((ret = drv_pdm_array_get_stats(dev, &stats)))
        goto stop;
    printf("build=%08x rate=%u format=%u frames=%u samples=%u bad=%" PRIu64
           " order=%u FPGA=%" PRIu64 " buffer=%" PRIu64 " FIFO=%u/%u\n",
           info->build_id, stream.rate, stream.format, next, 16*next, stats.bad_frames,
           stats.order_errors, stats.fpga_dropped, stats.buffer_dropped, stats.max_fifo_level, info->fifo_depth);
    if (stats.bad_frames || stats.order_errors || stats.fpga_dropped || stats.buffer_dropped)
        ret = -EIO;
stop:
    {
        int stopped = drv_pdm_array_stop(dev);
        return ret ? ret : stopped;
    }
}

static int check_stream(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info,
                        const drv_pdm_array_cfg_t *cfg, const drv_pdm_array_options_t *options,
                        uint32_t frames, const uint8_t *expected)
{
    drv_pdm_array_stream_t stream;
    drv_pdm_array_stats_t stats;
    drv_pdm_array_meters_t meters;
    uint32_t done = 0, first, size = cfg->format == DRV_PDM_ARRAY_FMT_S16 ? 2 : 4;
    uint32_t stride = size * __builtin_popcount(cfg->channel_mask);
    uint8_t *block = malloc(256 * stride);
    if (!block)
        return -ENOMEM;
    int ret = drv_pdm_array_start_ext(dev, cfg, options, &stream);
    if (ret)
        goto out;
    if (stream.channel_mask != cfg->channel_mask || stream.rate != cfg->rate ||
        stream.format != cfg->format || stream.frame_bytes != stride) {
        ret = -EPROTO;
        goto stop;
    }
    while (done < frames) {
        uint32_t want = frames - done < 256 ? frames - done : 256;
        ret = drv_pdm_array_read(dev, block, want, 1000, &first);
        if (ret <= 0) {
            if (!ret)
                ret = -ETIMEDOUT;
            goto stop;
        }
        if (first != done || (uint32_t)ret > want) {
            printf("sequence: expected %u, received %u\n", done, first);
            ret = -EPROTO;
            goto stop;
        }
        if (expected) {
            for (uint32_t i = 0; i < (uint32_t)ret * stride; i++) {
                uint8_t ref = expected[done * stride + i];
                if (block[i] != ref) {
                    printf("frame %u packed channel %u byte %u: got %02x expected %02x\n",
                           done + i / stride, i % stride / size, i % size, block[i], ref);
                    ret = -EBADMSG;
                    goto stop;
                }
            }
        }
        done += ret;
    }
    /* STOP clears FPGA meters, so snapshot them before stopping. */
    ret = drv_pdm_array_get_meters(dev, &meters);
    if (!ret)
        ret = drv_pdm_array_get_stats(dev, &stats);
    if (ret)
        goto stop;
    if (stats.fpga_dropped || stats.bad_frames || stats.buffer_dropped || stats.order_errors ||
        meters.drops || meters.fifo_peak >= info->fifo_depth || stats.max_fifo_level >= info->fifo_depth)
        ret = -EIO;
    if (!expected || ret)
        printf("frames=%u bad=%" PRIu64 " order=%u FPGA=%" PRIu64 " buffer=%" PRIu64
               " hw_drops=%u FIFO=%u/%u clip=%08x\n", done, stats.bad_frames, stats.order_errors,
               stats.fpga_dropped, stats.buffer_dropped, meters.drops, meters.fifo_peak,
               info->fifo_depth, meters.clipped);
stop:
    {
        int stopped = drv_pdm_array_stop(dev);
        if (!ret)
            ret = stopped;
    }
out:
    free(block);
    return ret;
}

int pdm_check_live(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const drv_pdm_array_cfg_t *cfg,
                   uint32_t frames, uint32_t population)
{
    uint32_t disconnected;
    uint32_t all = UINT32_MAX >> (32 - info->mics);
    int ret = drv_pdm_array_detect(dev, &disconnected);
    if (ret)
        return ret;
    printf("present=%08x suspect=%08x expected=%08x\n", all & ~disconnected, disconnected, population);
    if (population != (all & ~disconnected))
        return -ENODEV;
    drv_pdm_array_cfg_t live = *cfg;
    if (!live.channel_mask)
        live.channel_mask = population;
    printf("rate=%u mask=%08x format=%s\n", live.rate, live.channel_mask,
           live.format == DRV_PDM_ARRAY_FMT_S24 ? "s24" : live.format == DRV_PDM_ARRAY_FMT_S16 ? "s16" : "s32");
    return check_stream(dev, info, &live, NULL, frames, NULL);
}

static int read_all(int fd, void *data, size_t size)
{
    uint8_t *p = data;
    while (size) {
        ssize_t n = read(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return n < 0 ? -errno : -EBADMSG;
        p += n;
        size -= n;
    }
    return 0;
}

/* PDM1: little-endian integers and HAL sample layout. Each case is read
 * fully before START. Generated by the FPGA project's pdm_board_vectors.py. */
int pdm_check_vectors(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const char *path)
{
    uint32_t h[4], mics = info->mics, passed = 0, samples = 0;
    uint16_t gains[32], readback[32];
    static uint8_t expected[64 * 32 * 4];
    /* Fault in the destination pages before RT-Smart checks the user buffer. */
    memset(expected, 0, sizeof(expected));
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return -errno;
    int ret = -EINVAL;
    const char *stage = "header";
    if (read_all(fd, h, sizeof(h)) || memcmp(h, "PDM1", 4) || h[1] != mics ||
        h[2] != 50 || h[3] != 64 || (mics != 16 && mics != 32))
        goto out;
    for (; passed < h[2]; passed++) {
        stage = "case header";
        uint32_t c[6];
        drv_pdm_array_options_t opts = {.map_count = mics};
        ret = -EINVAL;
        if (read_all(fd, c, sizeof(c)) || !c[1] || c[2] > 2 || !c[4] ||
            read_all(fd, opts.map, mics) || read_all(fd, gains, mics * sizeof(*gains)))
            goto out;
        drv_pdm_array_cfg_t cfg = {.rate = c[0], .format = c[2], .channel_mask = c[4]};
        opts.test = c[1];
        opts.dc_mode = c[3];
        uint32_t words = h[3] * __builtin_popcount(cfg.channel_mask);
        stage = "PCM";
        if ((ret = read_all(fd, expected, words * (cfg.format == DRV_PDM_ARRAY_FMT_S16 ? 2 : 4))))
            goto out;
        stage = "gain";
        if ((ret = drv_pdm_array_set_gain(dev, 0, mics, gains)) ||
            (ret = drv_pdm_array_get_gain(dev, 0, mics, readback)))
            goto out;
        if (memcmp(gains, readback, mics * sizeof(*gains))) {
            ret = -EBADMSG;
            goto out;
        }
        stage = "polarity";
        if ((ret = drv_pdm_array_set_polarity(dev, c[5])))
            goto out;
        stage = "stream";
        ret = check_stream(dev, info, &cfg, &opts, h[3], expected);
        if (ret) {
            printf("rate=%u test=%x format=%u dc=%u mask=%08x\n", cfg.rate, opts.test,
                   cfg.format, opts.dc_mode, cfg.channel_mask);
            goto out;
        }
        samples += words;
    }
    stage = "file end";
    if (read(fd, expected, 1) != 0)
        ret = -EINVAL;
out:
    if (ret)
        printf("case %u failed at %s (file offset %ld)\n", passed + 1, stage, (long)lseek(fd, 0, SEEK_CUR));
    close(fd);
    printf("vectors=%u/50 samples=%u\n", passed, samples);
    return ret;
}
