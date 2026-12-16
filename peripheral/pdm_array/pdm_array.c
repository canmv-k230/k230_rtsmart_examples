/* Capture from the PDM microphone array, print per-channel levels and the
 * driver's loss counters, and optionally save a .pdmcap file for the host
 * tools in ../pdm_array_usb/host (pdm_capture.py, pdm_capture_gui.py) or one WAV
 * file per mic. The HAL returns interleaved frames; splitting them into
 * channels happens here, as in the MATRIX HAL and ESP-SR examples.
 */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "drv_pdm_array.h"
#include "acceptance.h"

static const uint32_t rate_codes[] = {8000, 16000, 24000, 32000, 48000}; /* .pdmcap "rate" */

/* Frames with consecutive indices, stored one after another in the capture
 * buffer. A read ends where frames were lost, so each gap starts a run. */
struct run {
    uint32_t first; /* frame index, counted from START */
    uint32_t count;
};

struct capture {
    uint8_t *pcm;      /* the frames delivered, interleaved */
    uint32_t frames;   /* how many */
    struct run *runs;  /* where they belong */
    uint32_t run_count, run_room;
};

/* One past the last frame index delivered: the frames from START that the
 * capture covers, delivered or lost. */
static uint32_t capture_end(const struct capture *c)
{
    return c->run_count ? c->runs[c->run_count - 1].first + c->runs[c->run_count - 1].count : 0;
}

/* Record n frames read from index first, after the ones already held. */
static int add_frames(struct capture *c, uint32_t first, uint32_t n)
{
    struct run *last = c->run_count ? &c->runs[c->run_count - 1] : NULL;

    if (last && first == last->first + last->count) {
        last->count += n;
    } else {
        if (c->run_count == c->run_room) {
            uint32_t room = c->run_room ? 2 * c->run_room : 16;
            struct run *runs = realloc(c->runs, room * sizeof(*runs));

            if (!runs)
                return -ENOMEM;
            c->runs = runs;
            c->run_room = room;
        }
        c->runs[c->run_count++] = (struct run){first, n};
    }
    c->frames += n;
    return 0;
}

static const struct format {
    const char *name;
    drv_pdm_array_format_t format;
    unsigned pdmcap_code;  /* .pdmcap "format": 16-, 24- or 32-bit samples */
    unsigned word_bytes;
    unsigned sample_bytes; /* bytes per sample in a .pdmcap file: the low ones */
} formats[] = {
    {"s16", DRV_PDM_ARRAY_FMT_S16, 0x02, 2, 2},
    {"s24", DRV_PDM_ARRAY_FMT_S24, 0x04, 4, 3},
    {"s32", DRV_PDM_ARRAY_FMT_S32, 0x05, 4, 4},
};

/* A sample on the 24-bit filter scale (DC full scale +/-8,000,000). */
static int32_t sample24(const struct format *f, const uint8_t *p)
{
    switch (f->format) {
    case DRV_PDM_ARRAY_FMT_S16:
        return (int32_t)(int16_t)(p[0] | p[1] << 8) * 256;
    case DRV_PDM_ARRAY_FMT_S24:
        return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
    default:
        return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24) / 256;
    }
}

static void print_levels(const struct format *f, const drv_pdm_array_stream_t *s, const uint8_t *pcm,
                         uint32_t frames)
{
    uint32_t skip = frames >= s->rate ? s->rate / 4 : 0;
    printf("mic      mean    min..max (24-bit scale), AC RMS dBFS (skip %u frames)\n", skip);
    for (uint32_t ch = 0, mic = 0; ch < s->channels; ch++, mic++) {
        int64_t sum = 0;
        double energy = 0;
        int32_t lo = INT32_MAX, hi = INT32_MIN;

        while (!(s->channel_mask & (UINT32_C(1) << mic)))
            mic++;
        for (uint32_t i = skip; i < frames; i++) {
            int32_t v = sample24(f, pcm + (size_t)i * s->frame_bytes + ch * f->word_bytes);
            sum += v;
            energy += (double)v * v;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
        double mean = (double)sum / (frames - skip);
        double power = energy / (frames - skip) - mean * mean;
        printf("%3u %9.2f %9d..%d %.2f\n", mic, mean, lo, hi,
               power > 0 ? 10 * log10(power / (8000000.0 * 8000000.0)) : -INFINITY);
    }
}

static void put_le32(uint8_t *p, uint32_t v)
{
    for (int i = 0; i < 4; i++)
        p[i] = v >> (8 * i);
}

/* .pdmcap packets: 'P' 'D' type, length (LE32), payload. */
static bool packet(FILE *out, char type, const void *payload, uint32_t len)
{
    uint8_t header[7] = {'P', 'D', (uint8_t)type};

    put_le32(header + 3, len);
    return fwrite(header, 1, sizeof(header), out) == sizeof(header) &&
           (!payload || fwrite(payload, 1, len, out) == len);
}

/* A 'D' packet per run, so lost frames show as gaps, as in the captures
 * pdm_array_usb sends. */
static int save_pdmcap(const char *path, const struct format *f, const drv_pdm_array_info_t *info,
                       const drv_pdm_array_stream_t *s, uint32_t rate_code, uint32_t asked, const struct capture *c,
                       const drv_pdm_array_stats_t *st, uint32_t dc_mode)
{
    unsigned row_bytes = s->channels * f->sample_bytes;
    uint32_t end = capture_end(c);
    const uint8_t *frame = c->pcm;
    char json[512];
    bool ok;
    int n;
    FILE *out = fopen(path, "wbx");

    if (!out) {
        perror(path);
        return -1;
    }
    n = snprintf(json, sizeof(json),
                 "{\"firmware\":\"k230-pdm-array\",\"mode\":\"ram\",\"device\":%u,"
                 "\"map_version\":%u,\"format_mask\":%u,\"fpga_build\":\"%08x\","
                 "\"fpga_git\":\"%08x\",\"build_flags\":%u,\"page_mask\":%u,\"audio_caps\":%u,"
                 "\"mics\":%" PRIu32 ",\"depth\":%" PRIu32 ",\"rate\":%" PRIu32 ",\"format\":%u,"
                 "\"sample_bytes\":%u,\"mask\":%" PRIu32 ",\"frames\":%" PRIu32 ",\"dc\":%u}",
                 info->device_id, info->map_version, info->format_mask, info->build_id,
                 info->git_hash, info->build_flags, info->page_mask, info->audio_caps,
                 info->mics, info->fifo_depth, rate_code, f->pdmcap_code, f->sample_bytes, s->channel_mask, asked, dc_mode);
    ok = n > 0 && (size_t)n < sizeof(json) && packet(out, 'H', json, n);
    for (uint32_t r = 0; ok && r < c->run_count; r++) {
        uint8_t run[8];

        put_le32(run, c->runs[r].first);
        put_le32(run + 4, c->runs[r].count);
        ok = packet(out, 'D', NULL, sizeof(run) + c->runs[r].count * row_bytes) &&
             fwrite(run, 1, sizeof(run), out) == sizeof(run);
        for (uint32_t i = 0; ok && i < c->runs[r].count; i++, frame += s->frame_bytes) {
            for (uint32_t ch = 0; ok && ch < s->channels; ch++)
                ok = fwrite(frame + ch * f->word_bytes, 1, f->sample_bytes, out) == f->sample_bytes;
        }
    }
    /* "dropped" counts the indices skipped, as pdm_array_usb's does. */
    n = snprintf(json, sizeof(json),
                 "{\"stop\":\"frames\",\"frames\":%" PRIu32 ",\"next\":%" PRIu32 ",\"dropped\":%" PRIu32
                 ",\"crc_errors\":%" PRIu64 ",\"header_errors\":0,\"order_errors\":%" PRIu32 ",\"fill_errors\":0,"
                 "\"overrun\":%d,\"max_level\":%" PRIu32 "}",
                 c->frames, end, end - c->frames, st->bad_frames, st->order_errors, st->fpga_dropped != 0, st->max_fifo_level);
    ok = ok && n > 0 && (size_t)n < sizeof(json) && packet(out, 'E', json, n);
    if (fclose(out) || !ok) {
        fprintf(stderr, "Could not write %s\n", path);
        unlink(path);
        return -1;
    }
    printf("Saved %s\n", path);
    return 0;
}

/* Copy channel ch out of interleaved frames, keeping the low `bytes` bytes
 * of each sample (little-endian, so the significant ones for S16 and S24). */
static void extract_channel(const drv_pdm_array_stream_t *s, const uint8_t *pcm, uint32_t frames, uint32_t ch,
                            uint32_t bytes, uint8_t *out)
{
    const uint8_t *in = pcm + (size_t)ch * s->sample_bytes;

    for (uint32_t i = 0; i < frames; i++, in += s->frame_bytes, out += bytes)
        memcpy(out, in, bytes);
}

static void put_le16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

/* 44-byte header for mono PCM. */
static void wav_header(uint8_t *h, uint32_t rate, uint32_t bytes, uint32_t data_bytes)
{
    memcpy(h, "RIFF", 4);
    put_le32(h + 4, 36 + data_bytes + (data_bytes & 1)); /* a pad byte keeps chunks even */
    memcpy(h + 8, "WAVEfmt ", 8);
    put_le32(h + 16, 16);
    put_le16(h + 20, 1); /* PCM */
    put_le16(h + 22, 1); /* mono */
    put_le32(h + 24, rate);
    put_le32(h + 28, rate * bytes);
    put_le16(h + 32, bytes);
    put_le16(h + 34, bytes * 8);
    memcpy(h + 36, "data", 4);
    put_le32(h + 40, data_bytes);
}

/* One mono WAV file per enabled mic: <prefix>00.wav, <prefix>01.wav, ...
 * S16 gives 16-bit PCM, S24 24-bit and S32 32-bit; samples are unchanged.
 * Each file starts at START; lost frames are silence. */
static int save_wavs(const char *prefix, const drv_pdm_array_stream_t *s, const struct capture *c)
{
    uint32_t bytes = s->format == DRV_PDM_ARRAY_FMT_S24 ? 3 : s->sample_bytes;
    uint64_t data_bytes = (uint64_t)capture_end(c) * bytes;
    uint8_t header[44], *samples;
    char path[256];
    bool ok = true;

    if (data_bytes > UINT32_MAX - 37) {
        fprintf(stderr, "WAV files are limited to 4 GiB\n");
        return -1;
    }
    samples = malloc(data_bytes ? data_bytes : 1);
    if (!samples) {
        perror("WAV buffer");
        return -1;
    }
    wav_header(header, s->rate, bytes, (uint32_t)data_bytes);
    for (uint32_t ch = 0, mic = 0; ok && ch < s->channels; ch++, mic++) {
        FILE *out;
        int n;

        while (!(s->channel_mask & (UINT32_C(1) << mic)))
            mic++;
        n = snprintf(path, sizeof(path), "%s%02" PRIu32 ".wav", prefix, mic);
        if (n < 0 || (size_t)n >= sizeof(path)) {
            fprintf(stderr, "WAV path too long\n");
            ok = false;
            break;
        }
        out = fopen(path, "wbx");
        if (!out) {
            perror(path);
            ok = false;
            break;
        }
        memset(samples, 0, data_bytes);
        for (uint32_t r = 0, at = 0; r < c->run_count; at += c->runs[r++].count)
            extract_channel(s, c->pcm + (size_t)at * s->frame_bytes, c->runs[r].count, ch, bytes,
                            samples + (size_t)c->runs[r].first * bytes);
        ok = fwrite(header, 1, sizeof(header), out) == sizeof(header) &&
             fwrite(samples, 1, data_bytes, out) == data_bytes && (!(data_bytes & 1) || fputc(0, out) != EOF);
        if (fclose(out))
            ok = false;
        if (!ok) {
            fprintf(stderr, "Could not write %s\n", path);
            unlink(path);
        }
    }
    free(samples);
    if (ok)
        printf("Saved %" PRIu32 " WAV files %sNN.wav\n", s->channels, prefix);
    return ok ? 0 : -1;
}

static void usage(const char *program)
{
    printf("Usage: %s [-d array] [-r Hz] [-f s16|s24|s32] [-m mic_mask] [-n frames] [-o file.pdmcap]\n"
           "       [-w wav_prefix] [-D 0|1|2|3] (DC: bypass/10/20/80 Hz)\n"
           "       -T vector_file (diagnostic FPGA) or -P population_mask (live soak, no files)\n"
           "       -G live gain test (16-channel diagnostic FPGA, accepts -r and -f)\n"
           "Defaults: array 0, 16000 Hz, s24, all mics, one second of frames.\n"
           "-w writes one WAV file per mic, <wav_prefix>NN.wav.\n",
           program);
}

static int parse_u32(const char *text, uint32_t *value)
{
    char *end;
    unsigned long v;

    errno = 0;
    v = strtoul(text, &end, 0);
    if (errno || end == text || *end || v > UINT32_MAX)
        return -1;
    *value = (uint32_t)v;
    return 0;
}

int main(int argc, char **argv)
{
    drv_pdm_array_cfg_t cfg = {.rate = 16000, .format = DRV_PDM_ARRAY_FMT_S24, .channel_mask = 0};
    const struct format *f = &formats[1];
    drv_pdm_array_inst_t inst = NULL;
    drv_pdm_array_info_t info;
    drv_pdm_array_stream_t stream;
    drv_pdm_array_stats_t st;
    uint32_t id = 0, frames = 0, rate_code, end;
    const char *path = NULL, *wav_prefix = NULL;
    const char *vectors = NULL;
    bool gain_test = false;
    uint32_t population = 0;
    drv_pdm_array_options_t options = {0};
    struct capture c = {0};
    int opt, ret, rc = EXIT_FAILURE;

    while ((opt = getopt(argc, argv, "d:r:f:m:n:o:w:T:P:D:Gh")) != -1) {
        switch (opt) {
        case 'G':
            gain_test = true;
            break;
        case 'D':
            if (parse_u32(optarg, &options.dc_mode) || options.dc_mode > 3)
                goto invalid;
            break;
        case 'T':
            vectors = optarg;
            break;
        case 'P':
            if (parse_u32(optarg, &population) || !population)
                goto invalid;
            break;
        case 'd':
            if (parse_u32(optarg, &id))
                goto invalid;
            break;
        case 'r':
            if (parse_u32(optarg, &cfg.rate))
                goto invalid;
            break;
        case 'm':
            if (parse_u32(optarg, &cfg.channel_mask) || !cfg.channel_mask)
                goto invalid;
            break;
        case 'n':
            if (parse_u32(optarg, &frames) || !frames)
                goto invalid;
            break;
        case 'f':
            f = NULL;
            for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
                if (!strcmp(optarg, formats[i].name))
                    f = &formats[i];
            if (!f)
                goto invalid;
            cfg.format = f->format;
            break;
        case 'o':
            path = optarg;
            break;
        case 'w':
            wav_prefix = optarg;
            break;
        case 'h':
            usage(argv[0]);
            return EXIT_SUCCESS;
        default:
            goto invalid;
        }
    }
    if (optind != argc || ((vectors || population || gain_test) && (path || wav_prefix || options.dc_mode)) ||
        ((vectors || gain_test) && (population || frames || cfg.channel_mask)) || (vectors && gain_test))
        goto invalid;
    for (rate_code = 0; rate_code < sizeof(rate_codes) / sizeof(rate_codes[0]) && rate_codes[rate_code] != cfg.rate;
         rate_code++)
        ;
    if (path && rate_code == sizeof(rate_codes) / sizeof(rate_codes[0])) {
        fprintf(stderr, "-o: .pdmcap has no code for %" PRIu32 " Hz\n", cfg.rate);
        return EXIT_FAILURE;
    }
    if (!frames)
        frames = cfg.rate;

    if ((ret = drv_pdm_array_inst_create((int)id, &inst))) {
        fprintf(stderr, "open array %" PRIu32 ": %s\n", id, strerror(-ret));
        return EXIT_FAILURE;
    }
    if ((ret = drv_pdm_array_get_info(inst, &info))) {
        fprintf(stderr, "array info: %s\n", strerror(-ret));
        goto out;
    }
    printf("device=%04x map=%u format_mask=%04x build=%08x git=%08x flags=%x pages=%04x SCK=%u link=%04x\n",
           info.device_id, info.map_version, info.format_mask, info.build_id,
           info.git_hash, info.build_flags, info.page_mask, info.sck_hz, info.link_config);
    printf("PDM array %" PRIu32 ": %" PRIu32 " mics, FIFO %" PRIu32 " frames, rates", id, info.mics, info.fifo_depth);
    for (uint32_t i = 0; i < info.rate_count; i++)
        printf(" %" PRIu32, info.rates[i]);
    printf(" Hz\n");

    if (vectors || population || gain_test) {
        ret = gain_test ? pdm_check_gain(inst, &info, &cfg) :
              vectors ? pdm_check_vectors(inst, &info, vectors) :
                        pdm_check_live(inst, &info, &cfg, frames, population);
        if (ret)
            fprintf(stderr, "FAIL: %s (%d)\n", strerror(-ret), ret);
        else {
            printf("PASS: %s\n", gain_test ? "HAL gain" : vectors ? "digital vectors" : "live stream");
            rc = EXIT_SUCCESS;
        }
        goto out;
    }

    if ((ret = drv_pdm_array_start_ext(inst, &cfg, options.dc_mode ? &options : NULL, &stream))) {
        fprintf(stderr, "start at %" PRIu32 " Hz, %s, mask 0x%" PRIx32 ": %s\n", cfg.rate, f->name, cfg.channel_mask,
                strerror(-ret));
        goto out;
    }
    c.pcm = malloc((size_t)frames * stream.frame_bytes);
    if (!c.pcm) {
        perror("capture buffer");
        goto out;
    }
    while (c.frames < frames) {
        uint32_t index;

        ret = drv_pdm_array_read(inst, c.pcm + (size_t)c.frames * stream.frame_bytes, frames - c.frames, 1000,
                                 &index);
        if (ret <= 0) {
            fprintf(stderr, "read after %" PRIu32 " frames: %s\n", c.frames,
                    ret ? strerror(-ret) : "no frames for 1 s");
            goto out;
        }
        if (add_frames(&c, index, (uint32_t)ret)) {
            perror("capture runs");
            goto out;
        }
    }
    if ((ret = drv_pdm_array_get_stats(inst, &st))) {
        fprintf(stderr, "stats: %s\n", strerror(-ret));
        goto out;
    }
    drv_pdm_array_stop(inst);

    end = capture_end(&c);
    print_levels(f, &stream, c.pcm, frames);
    printf("frames %" PRIu64 ", FPGA dropped %" PRIu64 ", bad %" PRIu64 ", buffer dropped %" PRIu64
           ", peak FIFO %" PRIu32 "/%" PRIu32 "\n",
           st.frames, st.fpga_dropped, st.bad_frames, st.buffer_dropped, st.max_fifo_level, info.fifo_depth);
    if (end != c.frames)
        printf("indices 0..%" PRIu32 ": %" PRIu32 " frames missing in %" PRIu32 " gap(s)\n", end - 1, end - c.frames,
               c.run_count - (c.runs[0].first == 0));
    if (path && save_pdmcap(path, f, &info, &stream, rate_code, frames, &c, &st, options.dc_mode))
        goto out;
    if (wav_prefix && save_wavs(wav_prefix, &stream, &c))
        goto out;
    if (end != c.frames || st.fpga_dropped || st.bad_frames || st.buffer_dropped || st.order_errors) {
        printf("FAIL: frames were lost\n");
        goto out;
    }
    printf("PASS: %" PRIu32 " frames at %" PRIu32 " Hz, %s, %" PRIu32 " channels (mask 0x%08" PRIx32 ")\n", frames,
           cfg.rate, f->name, stream.channels, stream.channel_mask);
    rc = EXIT_SUCCESS;

out:
    free(c.pcm);
    free(c.runs);
    drv_pdm_array_inst_destroy(&inst);
    return rc;

invalid:
    usage(argv[0]);
    return EXIT_FAILURE;
}
