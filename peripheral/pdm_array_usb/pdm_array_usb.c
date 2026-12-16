/* PDM microphone array capture server on the USB serial port (/dev/ttyGS0).
 *
 * Speaks the capture protocol of the host tools beside this file,
 * pdm_capture.py and pdm_capture_gui.py; README.md describes it. The host
 * sends one command line; the reply is a series of packets:
 * 'P' 'D', a type byte, a little-endian u32 payload length, the payload.
 *
 *   info
 *       'H' device JSON, then 'E'.
 *   capture mode=stream|ram rate=0..4 format=0x02|0x04|0x05
 *           mask=MICS frames=N watermark=W gain=G[,G...] test=T dc=D map=M[,M...]
 *       'H' capture JSON, 'D' data and 'S' status packets, then 'E'.
 *       watermark= sets the FPGA FIFO level at which the driver drains it
 *       (0 or absent: the driver's default, half the FIFO).
 *       gain= sets the FPGA's per-mic gain for this capture, unsigned Q4.12
 *       (4096 = 0 dB, 0 = mute, 65535 = +24.08 dB): one value for every
 *       mic, or values for mics 0, 1, ... with the rest at 0 dB. Without
 *       it every mic is at 0 dB. 'H' reports as "gain" what the FPGA's
 *       registers hold, read back once the capture runs.
 *       stream sends frames as they arrive; ram keeps them in memory and
 *       sends them after the capture. frames=0 runs until the host stops
 *       it. Without mask=, every mic the FPGA reports is captured.
 *       While it runs, a line "resend first=N frames=M" from the host is
 *       answered at once, between the live packets: 'D' packets for the
 *       frames of [N, N+M) still held (stream: the history ring of frames
 *       already sent; ram: the RAM being filled), then 'R'. A live
 *       "gain ID RAMP G0,...,Gn" command gets a 'G' reply. Other input
 *       or a control line exceeding RESEND_WAIT_US or CONTROL_LINE_MAX bytes
 *       stops the capture; a stop
 *       drops whatever else the host has sent by then. A resend line that
 *       arrives as the capture ends is answered after its 'E', as a command.
 *   resend first=N frames=M
 *       'D' packets for the frames of [N, N+M) the last capture holds, then
 *       'E' with stop "resent". A snapshot, or a stream's history ring,
 *       stays in memory until the next capture, so a host can ask again for
 *       frames its USB driver lost (Windows' usbser.sys drops bytes when it
 *       throttles the device).
 *
 * 'D' is the first frame index (u32), the frame count (u32), then each
 * frame's selected mics in ascending order. Frames in one 'D' packet have
 * consecutive indices; a jump between live packets is frames lost. 'S'
 * (protocol 2) reports progress and USB throughput twice a second while
 * capturing; 'E' ends with the totals, including the RAM upload rate.
 * The server keeps a stream's newest frames ("history_frames" in its
 * 'H'), answers resend during a capture
 * with 'R' {"first":N,"asked":M,"frames":sent}, and adds "asked" to the
 * resend 'E'. Protocol 5 puts a CRC32 after the index/count (covering
 * the first 15 bytes), then continues that CRC over PCM for the trailer.
 *
 * Run it from the RT-Smart shell; it serves until killed. A second copy
 * refuses to start: two servers would split the host's bytes between them.
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "drv_pdm_array.h"
#include "../pdm_array/pdm_store.h"
#include "pdm_agc.h"
#include "drv_uart.h"

#define USB_DEVICE        "/dev/ttyGS0"
#define CAPTURER          "K230"
#define FIRMWARE          "k230-pdm-array"
#define PROTOCOL          5
#define LINK              "usb-hs-cdc"
#define LINK_BYTES_PER_S  24000000u /* 75% of the 32 MB/s measured to a Windows host */
#define CHUNK_FRAMES      1024u    /* frames per read, and per 'D' packet when streaming */
#define READ_TIMEOUT_MS   20
#define BATCH_WAIT_MAX_MS 20u      /* longest wait for a chunk to gather; also the host's latency */
#define STATUS_US         500000u  /* 'S' packet interval */
#define TX_IDLE_US        2000000u /* give up when the host takes nothing for this long */
#define TX_PIECE          65536u   /* bytes per write() */
#define UPLOAD_BYTES      65536u   /* sample bytes per 'D' packet when uploading RAM */
/* Snapshot RAM: at most ram_max (RAM_DEFAULT_MB, or --ram-mb), less if the
 * heap has less. Small by default, as a K230D has 128 MB in all. */
#define RAM_DEFAULT_MB    16u
#define RAM_LIMIT_MB      1024u
#define RAM_MIN           (1u << 20)
/* A stream's ring of sent frames, with their indices, for resend. The host
 * asks as soon as it parses past a damaged packet, a packet or two later, so
 * a second of audio is ample; and memory is scarce (a K230D has 128 MB). */
#define HISTORY_MS        1000u
#define HISTORY_MAX       (4u << 20)
#define HISTORY_MIN       (64u << 10)
#define CONTROL_LINE_MAX  224      /* gain + id + ramp + 32 decimal Q4.12 values */
#define RESEND_WAIT_US    200000u  /* ...and the time it may take to arrive */
#define LINE_MAX          (2 * sizeof(struct pdm_snapshot) + 64)
#define LOCK_FILE         "/tmp/pdm_array_usb.lock"
/* Frame indices are 32-bit, in the driver and in 'D' packets: a capture
 * ends ("index") before they wrap, after 24.8 hours at 48 kHz. */
#define INDEX_LIMIT       UINT32_MAX

static const uint32_t rate_hz[] = {8000, 16000, 24000, 32000, 48000};

/* The capture protocol's format codes, each with the driver format it reads
 * and the bytes a 'D' packet keeps from each sample. */
static const struct wire_format {
    uint8_t code;
    uint8_t sample_bytes; /* in 'D' packets */
    drv_pdm_array_format_t driver;
} wire_formats[] = {
    {0x02, 2, DRV_PDM_ARRAY_FMT_S16}, /* 16-bit */
    {0x04, 3, DRV_PDM_ARRAY_FMT_S24}, /* 24-bit: the low 3 bytes of the sign-extended sample */
    {0x05, 4, DRV_PDM_ARRAY_FMT_S32}, /* USB protocol 5: S32_LE (FPGA PCM_FORMAT 0x08) */
};

static drv_uart_inst_t *usb;
static size_t ram_max = (size_t)RAM_DEFAULT_MB << 20;

/* Command input. Bytes after a command line are kept: during a capture
 * they are the host's stop or resend request. */
static uint8_t input[256];
static size_t input_pos, input_len;
static bool swallow_lf; /* the command ended in CR; its LF is not a stop */

/* The command line being read. A resend line that arrives during a capture
 * collects here too; if the capture ends first, the main loop finishes it
 * as a command. */
static char line[LINE_MAX];
static size_t line_len;
static bool collecting;     /* in-capture resend or gain line */
static uint64_t collect_us; /* when that line began */

/* Link counters, reset per capture. */
static uint64_t tx_bytes, tx_busy_us;

/* A run of consecutive frames held in RAM mode. */
struct run {
    uint32_t first, count;
    size_t offset;
};

/* A stream's frames already sent, for resend: frame i lives in slot
 * i % capacity, which remembers the index it holds. An empty slot holds an
 * index that does not map to it, so it never matches. One allocation holds
 * the indices, then the rows. */
struct history {
    uint8_t *block, *rows;
    uint32_t *index;
    uint32_t capacity; /* frames */
    uint32_t end;      /* index after the newest frame stored */
    size_t row, bytes;
};

/* The last capture's frames, kept for resend: a ram capture's snapshot or a
 * stream's history ring. The next capture frees them first, so the two
 * never need memory at once. */
static struct {
    uint8_t *ram;
    struct run *runs;
    size_t run_count, row, bytes;
    struct history history;
} kept;

static void history_free(struct history *h)
{
    free(h->block);
    memset(h, 0, sizeof(*h));
}

static void kept_free(void)
{
    free(kept.ram);
    free(kept.runs);
    history_free(&kept.history);
    memset(&kept, 0, sizeof(kept));
}

static uint64_t now_us(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static void put_le32(uint8_t *p, uint32_t v)
{
    for (int i = 0; i < 4; i++)
        p[i] = (uint8_t)(v >> (8 * i));
}

/* Send everything, as ide_dbg does: fail if the host drops DTR or takes
 * nothing for TX_IDLE_US. A CDC write without DTR would be discarded. */
static bool usb_send(const void *data, size_t len)
{
    const uint8_t *p = data;
    uint64_t start = now_us(), progress = start;

    while (len) {
        size_t piece = len < TX_PIECE ? len : TX_PIECE;
        ssize_t n;

        if (drv_uart_is_dtr_asserted(usb) <= 0)
            return false;
        n = drv_uart_write(usb, p, piece);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
            tx_bytes += (uint64_t)n;
            progress = now_us();
            continue;
        }
        if (now_us() - progress > TX_IDLE_US)
            return false;
        usleep(1000);
    }
    tx_busy_us += now_us() - start;
    return true;
}

static bool send_packet(char type, const void *payload, uint32_t len)
{
    uint8_t header[7] = {'P', 'D', (uint8_t)type};

    put_le32(header + 3, len);
    return usb_send(header, sizeof(header)) && (!len || usb_send(payload, len));
}

static bool send_json(char type, const char *json)
{
    return send_packet(type, json, (uint32_t)strlen(json));
}

/* text as the body of a JSON string, in at most size bytes with the NUL.
 * Error messages quote the host's command, which may hold anything. */
static void json_escape(char *out, size_t size, const char *text)
{
    size_t n = 0;

    for (; *text; text++) {
        unsigned char c = (unsigned char)*text;
        char esc[7];
        size_t len;

        if (c == '"' || c == '\\')
            len = (size_t)snprintf(esc, sizeof(esc), "\\%c", c);
        else if (c < 0x20 || c >= 0x7f) /* control bytes, and bytes that may not be UTF-8 */
            len = (size_t)snprintf(esc, sizeof(esc), "\\u%04x", c);
        else {
            esc[0] = (char)c;
            len = 1;
        }
        if (n + len >= size)
            break;
        memcpy(out + n, esc, len);
        n += len;
    }
    out[n] = 0;
}

static void send_end(const char *stop, const char *error, const char *extra)
{
    static char json[4608];
    char text[512];
    size_t n = (size_t)snprintf(json, sizeof(json), "{\"stop\":\"%s\"", stop);

    if (error && *error) {
        json_escape(text, sizeof(text), error);
        n += (size_t)snprintf(json + n, sizeof(json) - n, ",\"error\":\"%s\"", text);
    }
    if (extra && *extra && n < sizeof(json))
        n += (size_t)snprintf(json + n, sizeof(json) - n, ",%s", extra);
    if (n < sizeof(json))
        snprintf(json + n, sizeof(json) - n, "}");
    send_json('E', json);
}

/* Read "first=N frames=M" (M > 0) of a resend command. */
static bool parse_resend(char *args, uint32_t *first, uint32_t *frames, char *error, size_t size)
{
    bool have_first = false, have_frames = false;

    for (char *token = strtok(args, " \t"); token; token = strtok(NULL, " \t")) {
        char *value = strchr(token, '='), *end;
        unsigned long number;

        if (!value) {
            snprintf(error, size, "expected key=value, got '%s'", token);
            return false;
        }
        *value++ = 0;
        errno = 0;
        number = strtoul(value, &end, 0);
        if (*value && !*end && !errno && number <= UINT32_MAX) {
            if (!strcmp(token, "first")) {
                *first = (uint32_t)number;
                have_first = true;
                continue;
            }
            if (!strcmp(token, "frames") && number) {
                *frames = (uint32_t)number;
                have_frames = true;
                continue;
            }
        }
        snprintf(error, size, "bad setting %s=%s", token, value);
        return false;
    }
    if (!have_first || !have_frames) {
        snprintf(error, size, "resend needs first=N frames=M");
        return false;
    }
    return true;
}

enum request { REQUEST_NONE, REQUEST_STOP, REQUEST_RESEND, REQUEST_GAIN, REQUEST_MUTE };

/* A stop: as before protocol 4, whatever else the host sent goes with it. */
static enum request host_stop(void)
{
    collecting = false;
    line_len = 0;
    swallow_lf = false;
    input_pos = input_len = 0;
    while (drv_uart_poll(usb, 0) > 0 && drv_uart_read(usb, input, sizeof(input)) > 0)
        ;
    input_pos = input_len = 0;
    return REQUEST_STOP;
}

/* Only resend, gain and mute lines are controls. Other input stops capture. */
static enum request host_request(uint32_t *first, uint32_t *frames)
{
    for (;;) {
        while (input_pos < input_len) {
            char c = (char)input[input_pos++], error[96];

            if (swallow_lf && c == '\n') {
                swallow_lf = false;
                continue;
            }
            swallow_lf = false;
            if (!collecting) {
                if (c != 'r' && c != 'g' && c != 'm')
                    return host_stop();
                collecting = true;
                collect_us = now_us();
                line_len = 0;
            }
            if (c == '\n' || c == '\r') {
                swallow_lf = c == '\r';
                collecting = false;
                line[line_len] = 0;
                line_len = 0;
                if (!strncmp(line, "gain ", 5))
                    return REQUEST_GAIN;
                if (!strncmp(line, "mute ", 5))
                    return REQUEST_MUTE;
                if (strncmp(line, "resend ", 7) || !parse_resend(line + 7, first, frames, error, sizeof(error)))
                    return host_stop();
                return REQUEST_RESEND;
            }
            if (line_len == CONTROL_LINE_MAX)
                return host_stop();
            line[line_len++] = c;
        }
        if (drv_uart_poll(usb, 0) <= 0)
            break;
        ssize_t n = drv_uart_read(usb, input, sizeof(input));
        if (n <= 0)
            break;
        input_pos = 0;
        input_len = (size_t)n;
    }
    if (collecting && now_us() - collect_us > RESEND_WAIT_US)
        return host_stop();
    return REQUEST_NONE;
}

/* The largest snapshot buffer the heap gives, up to `want` bytes. */
static uint8_t *ram_alloc(size_t want, size_t *size)
{
    size_t try = want < ram_max ? want : ram_max;

    for (; try >= RAM_MIN; try /= 2) {
        uint8_t *p = malloc(try);

        if (p) {
            *size = try;
            return p;
        }
    }
    *size = 0;
    return NULL;
}

/* A history ring for HISTORY_MS of frames at `rate` Hz, within HISTORY_MIN
 * and HISTORY_MAX bytes, or half that again and again down to HISTORY_MIN if
 * the heap has less. False, and no ring, if not even that. */
static bool history_alloc(struct history *h, size_t row, uint32_t rate)
{
    size_t want = (size_t)rate * HISTORY_MS / 1000 * (row + sizeof(uint32_t));

    if (want > HISTORY_MAX)
        want = HISTORY_MAX;
    if (want < HISTORY_MIN)
        want = HISTORY_MIN;
    memset(h, 0, sizeof(*h));
    for (size_t bytes = want; bytes >= HISTORY_MIN; bytes /= 2) {
        uint32_t capacity = (uint32_t)(bytes / (row + sizeof(uint32_t)));
        uint8_t *block = malloc((size_t)capacity * (row + sizeof(uint32_t)));

        if (!block)
            continue;
        h->block = block;
        h->index = (uint32_t *)block;
        h->rows = block + (size_t)capacity * sizeof(uint32_t);
        h->capacity = capacity;
        h->row = row;
        h->bytes = (size_t)capacity * (row + sizeof(uint32_t));
        for (uint32_t slot = 0; slot < capacity; slot++)
            h->index[slot] = slot + 1; /* maps to the next slot: empty */
        return true;
    }
    return false;
}

/* Store n consecutive packed frames from index first. */
static void history_put(struct history *h, uint32_t first, uint32_t n, const uint8_t *rows)
{
    if (!h->capacity)
        return;
    if (n > h->capacity) {
        rows += (size_t)(n - h->capacity) * h->row;
        first += n - h->capacity;
        n = h->capacity;
    }
    if (first + n > h->end)
        h->end = first + n;
    while (n) {
        uint32_t slot = first % h->capacity;
        uint32_t k = h->capacity - slot < n ? h->capacity - slot : n;

        memcpy(h->rows + (size_t)slot * h->row, rows, (size_t)k * h->row);
        for (uint32_t i = 0; i < k; i++)
            h->index[slot + i] = first + i;
        rows += (size_t)k * h->row;
        first += k;
        n -= k;
    }
}

/* Single server thread: live data is packed directly in this buffer.
 * RAM uploads and both kinds of resend use exactly the same framing. */
#define DATA_HEADER 19u
#define MAX_PCM_BYTES (CHUNK_FRAMES * 32u * 4u)
_Static_assert(MAX_PCM_BYTES >= UPLOAD_BYTES, "packet must hold an upload chunk");
static uint8_t packet[DATA_HEADER + MAX_PCM_BYTES + 4];
static uint32_t crc_table[256];

static void init_crc(void)
{
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (unsigned b = 0; b < 8; ++b)
            c = (c >> 1) ^ (c & 1 ? 0xedb88320u : 0);
        crc_table[i] = c;
    }
}

static uint32_t data_crc(uint32_t previous, const uint8_t *data, size_t size)
{
    uint32_t crc = ~previous;
    while (size--)
        crc = (crc >> 8) ^ crc_table[(crc ^ *data++) & 0xff];
    return ~crc;
}

static bool send_data(uint32_t first, uint32_t n, size_t row, const uint8_t *pcm)
{
    size_t bytes = n * row;
    if (bytes > MAX_PCM_BYTES)
        return false;
    memcpy(packet, "PDD", 3);
    put_le32(packet + 3, 16 + bytes);
    put_le32(packet + 7, first);
    put_le32(packet + 11, n);
    uint32_t header_crc = data_crc(0, packet, 15);
    put_le32(packet + 15, header_crc);
    if (pcm != packet + DATA_HEADER)
        memcpy(packet + DATA_HEADER, pcm, bytes);
    /* Skip the stored header CRC itself: including it would give every
     * header the same CRC residue and fail to bind PCM to its index. */
    put_le32(packet + DATA_HEADER + bytes, data_crc(header_crc, packet + DATA_HEADER, bytes));
    return usb_send(packet, DATA_HEADER + bytes + 4);
}

/* Send the frames of [first, end) that the ring holds, in 'D' packets of at
 * most UPLOAD_BYTES samples. False when the host is gone. */
static bool history_send(const struct history *h, uint32_t first, uint32_t end, uint64_t *sent)
{
    uint32_t per_packet;

    if (!h->capacity)
        return true;
    per_packet = UPLOAD_BYTES / h->row ? (uint32_t)(UPLOAD_BYTES / h->row) : 1;
    /* Only the newest `capacity` indices can still be there. */
    if (h->end > h->capacity && first < h->end - h->capacity)
        first = h->end - h->capacity;
    if (end > h->end)
        end = h->end;
    while (first < end) {
        uint32_t slot = first % h->capacity, n = 0;

        while (first + n < end && n < per_packet && slot + n < h->capacity && h->index[slot + n] == first + n)
            n++;
        if (!n) {
            first++;
            continue;
        }
        if (!send_data(first, n, h->row, h->rows + (size_t)slot * h->row))
            return false;
        *sent += n;
        first += n;
    }
    return true;
}

static int open_array(drv_pdm_array_inst_t *array, drv_pdm_array_info_t *info, char *error, size_t size)
{
    int ret = drv_pdm_array_inst_create(0, array);

    if (!ret)
        ret = drv_pdm_array_get_info(*array, info);
    if (ret) {
        snprintf(error, size, "/dev/pdm_array0: %s%s", strerror(-ret),
                 ret == -ENODEV ? "; is the FPGA loaded?" : ret == -EBUSY ? "; another program has it open" : "");
        drv_pdm_array_inst_destroy(array);
    }
    return ret;
}

static int flash_read(void *ctx, unsigned index, uint32_t *value)
{
    return drv_pdm_array_flash_read(ctx, index, value);
}

static int flash_program(void *ctx, unsigned index, uint32_t value)
{
    return drv_pdm_array_flash_program(ctx, index, value);
}

static int flash_erase(void *ctx, unsigned slot)
{
    return drv_pdm_array_flash_erase(ctx, slot);
}

struct board_cal {
    struct pdm_record record;
    char active[42], factory[42];
    bool delay_supported;
};

static int board_read(drv_pdm_array_inst_t array, unsigned mics, struct board_cal *board)
{
    struct pdm_store store = {array, flash_read, flash_program, flash_erase};
    drv_pdm_array_meters_t meters;
    memset(board, 0, sizeof(*board));
    int ret = drv_pdm_array_get_meters(array, &meters);
    if (ret)
        return ret;
    board->delay_supported = (meters.audio_caps & 0x200) != 0;
    if ((meters.diag_caps & 0x140) != 0x140)
        return -ENOSYS;
    if ((ret = pdm_store_load(&store, &board->record)))
        return ret;
    for (unsigned i = mics; i < sizeof(board->record.delay); i++)
        if (board->record.delay[i])
            return -EBADMSG;
    if (board->record.calibration[0] &&
        (pdm_calibration_id(board->record.calibration, mics, board->active) ||
         pdm_calibration_id(board->record.factory, mics, board->factory)))
        return -EBADMSG;
    return 0;
}

static void flash_info(char *json, size_t size, drv_pdm_array_inst_t array, unsigned mics,
                       int detected, uint32_t disconnected);

static void command_info(void)
{
    drv_pdm_array_inst_t array = NULL;
    drv_pdm_array_info_t info;
    char error[128], json[1536], flash[768];
    drv_pdm_array_meters_t meters;
    size_t ram_bytes;
    uint8_t *probe;
    uint32_t disconnected = 0;
    int n;

    if (open_array(&array, &info, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    int detected = drv_pdm_array_detect(array, &disconnected);
    flash_info(flash, sizeof(flash), array, info.mics, detected, disconnected);
    unsigned audio_caps = drv_pdm_array_get_meters(array, &meters) ? 0 : meters.audio_caps;
    drv_pdm_array_inst_destroy(&array);
    probe = ram_alloc(ram_max, &ram_bytes);
    free(probe);
    if (kept.bytes > ram_bytes) /* a capture frees the kept snapshot first */
        ram_bytes = kept.bytes;
    n = snprintf(json, sizeof(json),
                 "{\"capturer\":\"%s\",\"firmware\":\"%s\",\"protocol\":%d,\"link\":\"%s\","
                 "\"link_bytes_per_s\":%u,\"mode\":\"info\",\"device\":%u,\"map_version\":%u,"
                 "\"format_mask\":%u,\"link_config\":%u,\"sck_hz\":%" PRIu32
                 ",\"mics\":%" PRIu32 ",\"depth\":%" PRIu32 ",\"running\":0,\"ram_bytes\":%zu"
                 ",\"fpga_build\":\"%08" PRIx32 "\",\"fpga_git\":\"%08" PRIx32
                 "\",\"build_flags\":%" PRIu32 ",\"page_mask\":%" PRIu32
                 ",\"diag_caps\":%" PRIu32 ",\"audio_caps\":%u,\"rates\":[",
                 CAPTURER, FIRMWARE, PROTOCOL, LINK, LINK_BYTES_PER_S, info.device_id, info.map_version,
                 info.format_mask, info.link_config, info.sck_hz, info.mics, info.fifo_depth,
                 ram_bytes, info.build_id, info.git_hash, info.build_flags, info.page_mask,
                 info.diag_caps, audio_caps ? audio_caps : info.audio_caps);
    for (uint32_t i = 0; i < info.rate_count; i++)
        n += snprintf(json + n, sizeof(json) - n, "%s%" PRIu32, i ? "," : "", info.rates[i]);
    if (!detected)
        snprintf(json + n, sizeof(json) - n, "],\"disconnected\":%" PRIu32 ",%s}", disconnected, flash);
    else
        snprintf(json + n, sizeof(json) - n, "],%s}", flash);
    if (send_json('H', json))
        send_end("info", NULL, NULL);
}

struct settings {
    bool ram;
    uint32_t rate;   /* code, 0..4 */
    uint32_t format; /* USB format code */
    uint32_t mask;   /* valid when mask_set; otherwise every mic */
    bool mask_set;
    bool exclude;
    uint32_t polarity;
    const char *cal_id;
    uint32_t frames;    /* 0: until stopped (or RAM is full) */
    uint32_t watermark; /* FIFO frames per drain; 0: the driver's default */
    drv_pdm_array_options_t options;
    unsigned delay_count;
    unsigned agc_db;
    uint16_t gain[32];  /* Q4.12 per mic from gain= */
    uint32_t gain_count; /* values given: 0 none, 1 every mic */
};

/* "G[,G...]": 1 to 32 values of 0..65535. */
static bool parse_gain(const char *value, struct settings *s)
{
    s->gain_count = 0;
    for (;;) {
        char *end;
        unsigned long g;

        errno = 0;
        g = strtoul(value, &end, 0);
        if (end == value || errno || g > 0xffff || s->gain_count == 32 || (*end && *end != ','))
            return false;
        s->gain[s->gain_count++] = (uint16_t)g;
        if (!*end)
            return true;
        value = end + 1;
    }
}

/* The ID is SN-CRC32. The small immutable record on the SD card is
 * "V1:SN:population:polarity:q0,q1,...". Keep the full report on the PC. */
struct profile {
    uint32_t population;
    struct settings trim;
};

static int trim_gain(uint16_t *gain, unsigned count, const struct profile *profile)
{
    if (profile) {
        for (unsigned i = 0; i < count; i++) {
            uint32_t q = ((uint32_t)gain[i] * profile->trim.gain[i] + 2048u) >> 12;
            if (q > UINT16_MAX)
                return (int)i;
            gain[i] = (uint16_t)q;
        }
    }
    return -1;
}

/* The read cursor is a lower bound, not a timestamp: older frames can
 * still be queued in the driver when the FPGA accepts a transaction. */
static bool live_control(drv_pdm_array_inst_t array, unsigned count, const struct profile *profile,
                         uint32_t next, char *args, bool mute, bool timed)
{
    char json[384], *end;
    struct settings values;
    uint16_t actual[32];
    uint32_t id = 0, ramp = 0, mask = 0;
    const char *error = "Invalid control command";
    unsigned long n = strtoul(args, &end, 10);
    if (end == args || *end != ' ' || !n || n > UINT32_MAX)
        goto reject;
    id = n;
    args = end + 1;
    if (mute) {
        errno = 0;
        n = strtoul(args, &end, 0);
        if (end == args || *end || errno || n > UINT32_MAX || (count == 16 && n > UINT16_MAX))
            goto reject;
        mask = n;
        int ret = drv_pdm_array_set_mute(array, mask);
        if (ret) {
            error = ret == -EBUSY ? "Ramp busy" : "Mute unchanged or rejected";
            goto reject;
        }
        snprintf(json, sizeof(json), "{\"id\":%u,\"next\":%u,\"ramp\":256,\"mute\":%u", id, next, mask);
        goto acknowledge;
    }
    n = strtoul(args, &end, 10);
    if (end == args || *end != ' ' || (n && n != 64 && n != 256 && n != 1024) ||
        !parse_gain(end + 1, &values) || values.gain_count != count)
        goto reject;
    ramp = n;
    if (trim_gain(values.gain, count, profile) >= 0) {
        error = "Calibrated gain exceeds range";
        goto reject;
    }
    int ret = drv_pdm_array_set_gain_ramp(array, 0, count, values.gain, ramp);
    if (ret) {
        error = ret == -EBUSY ? "Gain update busy" : "Gain commit failed";
        goto reject;
    }
    if (drv_pdm_array_get_gain(array, 0, count, actual) ||
        memcmp(values.gain, actual, count * sizeof(*actual))) {
        error = "Gain readback unconfirmed";
        goto reject;
    }
    size_t pos = snprintf(json, sizeof(json), "{\"id\":%u,\"next\":%u,\"ramp\":%u,\"gain\":[", id, next, ramp);
    for (unsigned m = 0; m < count; m++)
        pos += snprintf(json + pos, sizeof(json) - pos, "%s%u", m ? "," : "", (unsigned)actual[m]);
    snprintf(json + pos, sizeof(json) - pos, "]");
acknowledge:
    if (timed) {
        /* The first updated frame follows the inter-frame table write.
         * Don't stall USB during warmup or claim a predicted frame. */
        uint64_t deadline = now_us() + 2000;
        do {
            drv_pdm_array_timing_t time;
            if (drv_pdm_array_get_timing(array, &time) || !(time.valid & 1))
                break;
            if (time.valid & 2) {
                snprintf(json + strlen(json), sizeof(json) - strlen(json),
                         ",\"apply_frame\":%" PRIu32, time.apply_frame);
                break;
            }
        } while (now_us() < deadline);
    }
    strcat(json, "}");
    return send_json('G', json);
reject:
    snprintf(json, sizeof(json), "{\"id\":%u,\"error\":\"%s\"}", id, error);
    return send_json('G', json);
}

static bool profile_path(const char *id, char path[80])
{
    size_t len = strlen(id);
    if (len < 10 || len > 41 || id[len-9] != '-' ||
        strspn(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") != len)
        return false;
    snprintf(path, 80, "/sdcard/pdm_%s.cal", id);
    return true;
}

static bool decode_profile(const char *id, const char *data, struct profile *p)
{
    char sn[33], expected[42];
    int pos = 0;
    if (sscanf(data, "V1:%32[A-Za-z0-9_-]:%8" SCNx32 ":%8" SCNx32 ":%n",
               sn, &p->population, &p->trim.polarity, &pos) != 3 || !pos ||
        !p->population || (p->trim.polarity & ~p->population) ||
        !parse_gain(data + pos, &p->trim))
        return false;
    snprintf(expected, sizeof(expected), "%s-%08" PRIx32, sn, data_crc(0, (const uint8_t *)data, strlen(data)));
    if (strcmp(expected, id) || (p->trim.gain_count != 16 && p->trim.gain_count != 32) ||
        (p->trim.gain_count == 16 && p->population >> 16))
        return false;
    for (uint32_t i = 0; i < p->trim.gain_count; i++) {
        uint16_t q = p->trim.gain[i];
        if ((p->population >> i & 1) ? (q < 2048 || q > 8192) : q != 0)
            return false;
    }
    return true;
}

static bool read_profile_data(const char *id, struct profile *p, char data[256])
{
    char path[80];
    if (!profile_path(id, path))
        return false;
    FILE *f = fopen(path, "rb");
    if (!f)
        return false;
    size_t len = fread(data, 1, 256, f);
    bool ok = !ferror(f) && len < 256 && !memchr(data, 0, len);
    fclose(f);
    if (!ok)
        return false;
    data[len] = 0;
    return decode_profile(id, data, p);
}

static bool read_profile(const char *id, struct profile *p)
{
    char data[256];
    return read_profile_data(id, p, data);
}

static void append_delay(char *json, size_t size, const uint8_t *delay, unsigned mics)
{
    for (unsigned i = 0; i < mics; i++)
        snprintf(json + strlen(json), size - strlen(json), "%s%u", i ? "," : ",\"delay\":[", delay[i]);
    snprintf(json + strlen(json), size - strlen(json), "]");
}

static void flash_info(char *json, size_t size, drv_pdm_array_inst_t array, unsigned mics,
                       int detected, uint32_t disconnected)
{
    struct board_cal b;
    struct profile p = {0};
    int ret = board_read(array, mics, &b);
    if (ret || (b.active[0] && !decode_profile(b.active, b.record.calibration, &p))) {
        snprintf(json, size, "\"flash\":{\"state\":\"%s\"}", ret == -ENOSYS ? "unsupported" : "error");
        return;
    }
    uint32_t all = mics == 16 ? 0xffff : UINT32_MAX;
    const char *state = detected ? "scan_failed" : !b.active[0] ? "empty" :
                        p.population != (all & ~disconnected) ? "mismatch" : "ready";
    int n = snprintf(json, size, "\"flash\":{\"state\":\"%s\",\"slot\":%d,\"generation\":%" PRIu32
                     ",\"active\":\"%s\",\"factory\":\"%s\",\"population\":%" PRIu32
                     ",\"invert\":%" PRIu32 ",\"gain\":[", state, b.record.slot, b.record.generation,
                     b.active, b.factory, p.population, p.trim.polarity);
    for (unsigned i = 0; i < p.trim.gain_count; i++)
        n += snprintf(json + n, size - n, "%s%u", i ? "," : "", p.trim.gain[i]);
    snprintf(json + n, size - n, "]");
    if (b.delay_supported)
        append_delay(json, size, b.record.delay, mics);
    snprintf(json + strlen(json), size - strlen(json), "}");
}

static void command_flash(char *args, bool restore)
{
    char id[42], extra, error[160] = "";
    uint32_t generation, missing;
    struct profile p;
    struct board_cal b;
    drv_pdm_array_inst_t array = NULL;
    drv_pdm_array_info_t info;
    if (sscanf(args, "%41s %" SCNu32 "%c", id, &generation, &extra) != 2) {
        send_end("error", "expected calibration ID and generation", NULL);
        return;
    }
    if (open_array(&array, &info, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    struct pdm_store store = {array, flash_read, flash_program, flash_erase};
    if (board_read(array, info.mics, &b) || b.record.generation != generation) {
        snprintf(error, sizeof(error), "Flash unavailable or changed; refresh device info");
        goto out;
    }
    if (restore) {
        if (strcmp(id, b.factory) || !decode_profile(id, b.record.factory, &p)) {
            snprintf(error, sizeof(error), "factory calibration unavailable or changed");
            goto out;
        }
        strcpy(b.record.calibration, b.record.factory);
    } else if (!read_profile_data(id, &p, b.record.calibration)) {
        snprintf(error, sizeof(error), "invalid or missing SD calibration");
        goto out;
    }
    uint32_t all = info.mics == 16 ? 0xffff : UINT32_MAX;
    if (p.trim.gain_count != info.mics || drv_pdm_array_detect(array, &missing) ||
        p.population != (all & ~missing)) {
        snprintf(error, sizeof(error), "wrong slot count, failed scan or population mismatch");
        goto out;
    }
    int ret = pdm_store_save(&store, &b.record, info.mics);
    if (ret)
        snprintf(error, sizeof(error), "Flash save rejected: %s", strerror(-ret));
    else if (board_read(array, info.mics, &b) || strcmp(b.active, id))
        snprintf(error, sizeof(error), "Flash verification failed; refresh device info");
out:
    drv_pdm_array_inst_destroy(&array);
    send_end(error[0] ? "error" : "saved", error, NULL);
}

static void command_cal_save(char *args)
{
    char path[80], temp[88];
    struct profile profile;
    char *data = strchr(args, ' ');
    if (!data)
        goto fail;
    *data++ = 0;
    if (!profile_path(args, path) || !decode_profile(args, data, &profile))
        goto fail;
    if (!read_profile(args, &profile)) {
        snprintf(temp, sizeof(temp), "%s.tmp", path);
        FILE *f = fopen(temp, "wb");
        if (!f)
            goto fail;
        bool ok = fputs(data, f) >= 0 && !fflush(f);
        if (fclose(f) || !ok || rename(temp, path)) {
            remove(temp);
            goto fail;
        }
        if (!read_profile(args, &profile))
            goto fail;
    }
    send_end("saved", NULL, NULL);
    return;
fail:
    send_end("error", "invalid calibration or SD write/readback failed", NULL);
}

static unsigned parse_delay(const char *value, uint8_t delay[32])
{
    for (unsigned i = 0; i < 32; i++) {
        size_t digits = strspn(value, "0123456789");
        if (!digits || digits > 2 || (value[digits] && value[digits] != ','))
            return 0;
        unsigned tap = strtoul(value, NULL, 10);
        if (tap > 63)
            return 0;
        delay[i] = tap;
        if (!value[digits])
            return i + 1;
        value += digits + 1;
    }
    return 0;
}

static void command_delay_save(char *args)
{
    drv_pdm_array_inst_t array = NULL;
    drv_pdm_array_info_t info;
    struct board_cal b;
    uint8_t taps[32] = {0};
    char error[160] = "", *end;
    unsigned long generation = strtoul(args, &end, 10);
    if (end == args || *end != ' ' || generation > UINT32_MAX || *args == '-') {
        send_end("error", "expected generation and physical delay table", NULL);
        return;
    }
    if (open_array(&array, &info, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    struct pdm_store store = {array, flash_read, flash_program, flash_erase};
    if (parse_delay(end + 1, taps) != info.mics)
        snprintf(error, sizeof(error), "expected one delay (0..63) per physical mic");
    else if (board_read(array, info.mics, &b) || !b.delay_supported || b.record.generation != generation)
        snprintf(error, sizeof(error), "delay unavailable or Flash changed; refresh device info");
    else if (memcmp(b.record.delay, taps, sizeof(taps))) {
        memcpy(b.record.delay, taps, sizeof(taps));
        int ret = pdm_store_save(&store, &b.record, info.mics);
        if (ret)
            snprintf(error, sizeof(error), "Flash save rejected: %s", strerror(-ret));
        else if (board_read(array, info.mics, &b) || memcmp(b.record.delay, taps, sizeof(taps)))
            snprintf(error, sizeof(error), "delay readback failed; refresh device info");
    }
    drv_pdm_array_inst_destroy(&array);
    send_end(error[0] ? "error" : "saved", error, NULL);
}

static bool parse_map(const char *value, drv_pdm_array_options_t *opts)
{
    opts->map_count = 0;
    for (;;) {
        char *end;
        unsigned long mic = strtoul(value, &end, 10);

        if (end == value || mic > 31 || opts->map_count == 32 || (*end && *end != ','))
            return false;
        opts->map[opts->map_count++] = (uint8_t)mic;
        if (!*end)
            return true;
        value = end + 1;
    }
}

static bool parse_settings(char *args, struct settings *s, char *error, size_t size)
{
    *s = (struct settings){.ram = false, .rate = 4, .format = 0x04, .frames = 0};
    for (char *token = strtok(args, " \t"); token; token = strtok(NULL, " \t")) {
        char *value = strchr(token, '='), *end;
        unsigned long number;
        bool numeric;

        if (!value) {
            snprintf(error, size, "expected key=value, got '%s'", token);
            return false;
        }
        *value++ = 0;
        errno = 0;
        number = strtoul(value, &end, 0);
        numeric = *value && !*end && !errno && number <= UINT32_MAX;
        if (!strcmp(token, "mode") && (!strcmp(value, "stream") || !strcmp(value, "ram")))
            s->ram = !strcmp(value, "ram");
        else if (!strcmp(token, "rate") && numeric && number < 5)
            s->rate = (uint32_t)number;
        else if (!strcmp(token, "format") && numeric)
            s->format = (uint32_t)number;
        else if (!strcmp(token, "mask") && numeric) {
            s->mask = (uint32_t)number;
            s->mask_set = true;
        }
        else if (!strcmp(token, "frames") && numeric)
            s->frames = (uint32_t)number;
        else if (!strcmp(token, "watermark") && numeric)
            s->watermark = (uint32_t)number;
        else if (!strcmp(token, "test") && numeric && number && number <= 0x1f05)
            s->options.test = (uint32_t)number;
        else if (!strcmp(token, "dc") && numeric && number <= 3)
            s->options.dc_mode = (uint32_t)number;
        else if (!strcmp(token, "fir") && numeric && number <= 3)
            s->options.fir_profile = number;
        else if (!strcmp(token, "mute") && numeric)
            s->options.mute_mask = number;
        else if (!strcmp(token, "limit") && numeric && number <= 32767)
            s->options.limit_level = number;
        else if (!strcmp(token, "phase") && numeric && (number >> 4) >= 5 && (number >> 4) <= 9 &&
                 (number & 15) >= 5 && (number & 15) <= 9)
            s->options.rx_phase = number;
        else if (!strcmp(token, "spike") && numeric && number <= 32768) {
            s->options.spike_set = 1;
            s->options.spike_threshold = number;
        } else if (!strcmp(token, "agc") && numeric &&
                   (number == 0 || number == 6 || number == 12 || number == 18))
            s->agc_db = number;
        else if (!strcmp(token, "exclude") && numeric && number <= 1)
            s->exclude = number != 0;
        else if (!strcmp(token, "invert") && numeric)
            s->polarity = (uint32_t)number;
        else if (!strcmp(token, "cal"))
            s->cal_id = value;
        else if (!strcmp(token, "delay")) {
            if (s->delay_count || !(s->delay_count = parse_delay(value, s->options.delay))) {
                snprintf(error, size, "delay= takes 1 to 32 physical taps of 0..63");
                return false;
            }
        }
        else if (!strcmp(token, "map")) {
            if (!parse_map(value, &s->options)) {
                snprintf(error, size, "map= takes a permutation starting at slot 0");
                return false;
            }
        }
        else if (!strcmp(token, "gain")) {
            if (!parse_gain(value, s)) {
                snprintf(error, size, "gain= takes 1 to 32 values of 0..65535, 4096 = 0 dB; got '%s'", value);
                return false;
            }
        }
        else if (!strcmp(token, "sck")) {
            snprintf(error, size, "SCK is set by the kernel (BSP_PDM_ARRAY_MAX_HZ); leave out sck=");
            return false;
        } else {
            snprintf(error, size, "bad setting %s=%s", token, value);
            return false;
        }
    }
    return true;
}

/* Where the frames delivered so far stand. */
struct progress {
    struct pdm_agc agc;
    unsigned mics;
    uint64_t start_us, last_us;
    uint64_t frames, last_frames, last_tx, last_busy;
    uint32_t next;    /* index after the last delivered frame */
    uint64_t dropped; /* indices skipped */
    uint64_t order_errors;
};

/* Account for a run of n frames from index first. */
static void advance(struct progress *p, uint32_t first, uint32_t n)
{
    if (first > p->next)
        p->dropped += first - p->next;
    else if (first < p->next)
        p->order_errors++;
    p->frames += n;
    p->next = first + n;
}

/* Only serialize complete windows. Density uses physical IDs; PCM uses slots. */
static void append_windows(char *json, size_t size, unsigned mics, const drv_pdm_array_meters_t *m)
{
    if (!m->snapshot || !m->metric_caps)
        return;
    snprintf(json + strlen(json), size - strlen(json),
             ",\"metric_caps\":%u,\"pdm_epoch\":%u,\"pcm_epoch\":%u,\"pdm_length\":%u",
             m->metric_caps, m->pdm_epoch, m->pcm_epoch, m->pdm_length);
    static const char *const names[] = {"pdm_ones", "rms_q8", "dc_q10", "window_spikes", "first_spike"};
    for (unsigned field = 0; field < 5; ++field) {
        if (!(m->metric_caps & (1u << field)) ||
            (!field && !(m->pdm_epoch & 0x8000)) ||
            (field > 0 && field < 4 && !(m->pcm_epoch & 0x8000)))
            continue;
        snprintf(json + strlen(json), size - strlen(json), ",\"%s\":[", names[field]);
        for (unsigned i = 0; i < mics; ++i) {
            int64_t value;
            switch (field) {
            case 0: value = m->pdm_ones[i]; break;
            case 1: value = m->rms_q8[i]; break;
            case 2: value = m->dc_q10[i]; break;
            case 3: value = m->window_spikes[i]; break;
            default: value = m->first_spike[i]; break;
            }
            snprintf(json + strlen(json), size - strlen(json), "%s%" PRId64, i ? "," : "", value);
        }
        snprintf(json + strlen(json), size - strlen(json), "]");
    }
}

static void append_health(char *json, size_t size, const struct progress *p,
                          const drv_pdm_array_meters_t *meters)
{
    if (p->agc.target)
        snprintf(json + strlen(json), size - strlen(json), ",\"agc_gain_q24\":%" PRIu32, p->agc.gain);
    if (meters->diag_caps & 0x200) {
        for (unsigned i = 0; i < p->mics; i++)
            snprintf(json + strlen(json), size - strlen(json), "%s%u",
                     i ? "," : ",\"spikes\":[", meters->spikes[i]);
        snprintf(json + strlen(json), size - strlen(json), "]");
    }
}

static bool send_status(struct progress *p, drv_pdm_array_inst_t array, size_t ram_used, uint64_t now)
{
    drv_pdm_array_stats_t st = {0};
    double seconds = (double)(now - p->last_us) / 1e6;
    char json[1024];

    drv_pdm_array_get_stats(array, &st);
    snprintf(json, sizeof(json),
             "{\"elapsed_us\":%" PRIu64 ",\"frames\":%" PRIu64 ",\"next\":%" PRIu32 ",\"dropped\":%" PRIu64
             ",\"crc_errors\":%" PRIu64 ",\"max_level\":%" PRIu32 ",\"fpga_dropped\":%" PRIu64
             ",\"buffer_dropped\":%" PRIu64 ",\"tx_bytes\":%" PRIu64 ",\"tx_bytes_per_s\":%.0f"
             ",\"frames_per_s\":%.0f,\"usb_busy\":%.3f,\"ram_used\":%zu,\"order_errors\":%" PRIu64,
             now - p->start_us, p->frames, p->next, p->dropped, st.bad_frames, st.max_fifo_level, st.fpga_dropped,
             st.buffer_dropped, tx_bytes, (double)(tx_bytes - p->last_tx) / seconds,
             (double)(p->frames - p->last_frames) / seconds,
             (double)(tx_busy_us - p->last_busy) / 1e6 / seconds, ram_used, p->order_errors + st.order_errors);
    drv_pdm_array_meters_t meters = {0};
    if (!drv_pdm_array_get_meters(array, &meters)) {
        append_health(json, sizeof(json), p, &meters);
        if (meters.audio_caps & 2)
            snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"clip_mask\":%" PRIu32, meters.clipped);
    } else
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"meter_error\":true");
    snprintf(json + strlen(json), sizeof(json) - strlen(json), "}");
    p->last_us = now;
    p->last_frames = p->frames;
    p->last_tx = tx_bytes;
    p->last_busy = tx_busy_us;
    return send_json('S', json);
}

/* Copy the kept (low, little-endian) bytes of each sample from driver
 * frames into packed rows. Only 24-bit keeps fewer bytes than the driver
 * gives, 3 of 4: a vector segment load splits the samples' four bytes into
 * four register groups, and a segment store interleaves the first three. */
static void pack(const struct wire_format *f, const drv_pdm_array_stream_t *s, const uint8_t *in, uint32_t frames,
                 uint8_t *out)
{
    size_t samples = (size_t)frames * s->channels, vl;

    if (f->sample_bytes == s->sample_bytes) {
        memcpy(out, in, samples * f->sample_bytes);
        return;
    }
    for (; samples; samples -= vl, in += 4 * vl, out += 3 * vl)
        __asm__ volatile("vsetvli %0, %1, e8, m2, ta, ma\n"
                         "vlseg4e8.v v8, (%2)\n"
                         "vsseg3e8.v v8, (%3)\n"
                         : "=&r"(vl)
                         : "r"(samples), "r"(in), "r"(out)
                         : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
}

/* Send the frames of [first, end) that the runs hold, in 'D' packets of at
 * most UPLOAD_BYTES samples. False when the host is gone. */
static bool upload(const struct run *runs, size_t run_count, const uint8_t *ram, size_t row, uint32_t first,
                   uint32_t end, uint64_t *sent)
{
    uint32_t per_packet = UPLOAD_BYTES / row ? (uint32_t)(UPLOAD_BYTES / row) : 1;

    for (size_t r = 0; r < run_count; r++) {
        uint32_t run_end = runs[r].first + runs[r].count;
        uint32_t a = runs[r].first > first ? runs[r].first : first;
        uint32_t b = run_end < end ? run_end : end;

        while (a < b) {
            uint32_t n = b - a < per_packet ? b - a : per_packet;

            if (!send_data(a, n, row, ram + runs[r].offset + (size_t)(a - runs[r].first) * row))
                return false;
            *sent += n;
            a += n;
        }
    }
    return true;
}

static void command_capture(char *args)
{
    const struct wire_format *f = NULL;
    drv_pdm_array_inst_t array = NULL;
    drv_pdm_array_info_t info;
    drv_pdm_array_stream_t stream;
    drv_pdm_array_stats_t st = {0};
    struct settings set;
    struct progress p = {0};
    struct run *runs = NULL;
    struct history history = {0};
    size_t run_count = 0, run_space = 0, ram_bytes = 0, ram_used = 0, row;
    uint8_t *frames_in = NULL, *ram = NULL;
    const char *stop = "done";
    char error[160] = "";
    static char json[3936];
    drv_pdm_array_meters_t meters;
    uint16_t gain[32];
    uint32_t all, limit, disconnected, resend_first = 0, resend_frames = 0;
    uint64_t now, capture_tx, capture_busy, upload_us = 0;
    int ret;

    if (!parse_settings(args, &set, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    for (size_t i = 0; i < sizeof(wire_formats) / sizeof(wire_formats[0]); i++)
        if (wire_formats[i].code == set.format)
            f = &wire_formats[i];
    if (!f) {
        send_end("error", "unsupported format", NULL);
        return;
    }
    if (open_array(&array, &info, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    all = info.mics == 32 ? 0xffffffffu : 0xffffu;
    if (!(info.format_mask & (1u << f->driver))) {
        snprintf(error, sizeof(error), "unsupported FPGA format");
        goto fail;
    }
    if (!set.mask_set)
        set.mask = all;
    if (!set.mask || (set.mask & ~all)) {
        snprintf(error, sizeof(error), "mic mask 0x%" PRIx32 " is not within the %" PRIu32 " mics", set.mask,
                 info.mics);
        goto fail;
    }
    drv_pdm_array_options_t *opt = &set.options;
    if (set.agc_db && opt->test) {
        snprintf(error, sizeof(error), "AGC invalid for digital verification");
        goto fail;
    }
    p.mics = info.mics;
    agc_init(&p.agc, set.agc_db, rate_hz[set.rate]);
    if (opt->map_count > info.mics || set.delay_count > info.mics) {
        snprintf(error, sizeof(error), "map or delay exceeds the FPGA mic count");
        goto fail;
    }
    int detected = opt->test ? -ENOSYS : drv_pdm_array_detect(array, &disconnected);
    struct profile profile;
    struct board_cal board;
    bool from_flash = false;
    if (set.cal_id && !strcmp(set.cal_id, "off"))
        set.cal_id = NULL;
    else if (!set.cal_id && !opt->test) {
        ret = board_read(array, info.mics, &board);
        if (ret && ret != -ENOSYS) {
            snprintf(error, sizeof(error), "Flash calibration read failed: %s", strerror(-ret));
            goto fail;
        }
        if (!ret && !set.delay_count && board.delay_supported) {
            memcpy(opt->delay, board.record.delay, sizeof(opt->delay));
            set.delay_count = info.mics;
        }
        if (!ret && board.active[0]) {
            set.cal_id = board.active;
            from_flash = true;
        }
    }
    if (set.cal_id) {
        if (detected || !(from_flash ? decode_profile(set.cal_id, board.record.calibration, &profile)
                                     : read_profile(set.cal_id, &profile)) ||
            profile.trim.gain_count != info.mics || profile.population != (all & ~disconnected)) {
            snprintf(error, sizeof(error), "invalid calibration, unavailable scan or wrong population");
            goto fail;
        }
        set.polarity ^= profile.trim.polarity;
    }
    if (set.exclude) {
        if (detected) {
            snprintf(error, sizeof(error), "mic detection unavailable: %s", strerror(-detected));
            goto fail;
        }
        for (uint32_t slot = 0; slot < info.mics; slot++) {
            uint32_t mic = slot < opt->map_count ? opt->map[slot] : slot;
            if (disconnected & (1u << mic))
                set.mask &= ~(1u << slot);
        }
        if (!set.mask) {
            snprintf(error, sizeof(error), "all selected mics appear disconnected");
            goto fail;
        }
    }
    if (set.watermark > info.fifo_depth) {
        snprintf(error, sizeof(error), "watermark %" PRIu32 " is above the FIFO depth, %" PRIu32 " frames",
                 set.watermark, info.fifo_depth);
        goto fail;
    }
    if (set.gain_count > info.mics) {
        snprintf(error, sizeof(error), "gain= has %" PRIu32 " values; the FPGA has %" PRIu32 " mics", set.gain_count,
                 info.mics);
        goto fail;
    }
    for (uint32_t mic = 0; mic < info.mics; mic++)
        gain[mic] = set.gain_count == 1 ? set.gain[0] : mic < set.gain_count ? set.gain[mic] : DRV_PDM_ARRAY_GAIN_UNITY;
    const struct profile *trim = set.cal_id ? &profile : NULL;
    int overflow = trim_gain(gain, info.mics, trim);
    if (overflow >= 0) {
        snprintf(error, sizeof(error), "calibrated gain out of range on mic %d", overflow);
        goto fail;
    }
    unsigned audio_caps = drv_pdm_array_get_meters(array, &meters) ? 0 : meters.audio_caps;
    if (set.polarity && (ret = drv_pdm_array_set_polarity(array, set.polarity))) {
        snprintf(error, sizeof(error), "polarity: %s", strerror(-ret));
        goto fail;
    }
    if ((set.gain_count || set.cal_id) && (ret = drv_pdm_array_set_gain(array, 0, info.mics, gain))) {
        snprintf(error, sizeof(error), "gain: %s", strerror(-ret));
        goto fail;
    }
    kept_free();
    row = (size_t)__builtin_popcount(set.mask) * f->sample_bytes;
    frames_in = malloc((size_t)CHUNK_FRAMES * __builtin_popcount(set.mask) * 4);
    if (!frames_in) {
        snprintf(error, sizeof(error), "out of memory");
        goto fail;
    }
    if (set.ram) {
        size_t want = set.frames ? (size_t)set.frames * row : ram_max;

        ram = ram_alloc(want > RAM_MIN ? want : RAM_MIN, &ram_bytes);
        if (!ram) {
            snprintf(error, sizeof(error), "no memory for a snapshot");
            goto fail;
        }
    } else {
        history_alloc(&history, row, rate_hz[set.rate]); /* without one, resend finds nothing */
    }

    drv_pdm_array_cfg_t cfg = {.rate = rate_hz[set.rate], .format = f->driver,
                               .channel_mask = set.mask, .watermark = set.watermark};
    ret = drv_pdm_array_start_ext(array, &cfg, opt, &stream);
    if (ret) {
        snprintf(error, sizeof(error), "start at %" PRIu32 " Hz: %s", rate_hz[set.rate], strerror(-ret));
        goto fail;
    }
    /* 'H' reports the gains the FPGA holds, read back while it captures. */
    uint16_t requested[32];
    memcpy(requested, gain, info.mics * sizeof(*gain));
    if ((ret = drv_pdm_array_get_gain(array, 0, info.mics, gain))) {
        snprintf(error, sizeof(error), "gain readback: %s", strerror(-ret));
        goto fail;
    }
    if (memcmp(requested, gain, info.mics * sizeof(*gain))) {
        snprintf(error, sizeof(error), "FPGA gain readback mismatch");
        goto fail;
    }
    snprintf(json, sizeof(json),
             "{\"capturer\":\"%s\",\"firmware\":\"%s\",\"protocol\":%d,\"link\":\"%s\","
             "\"link_bytes_per_s\":%u,\"mode\":\"%s\",\"device\":%u,\"map_version\":%u,"
             "\"format_mask\":%u,\"link_config\":%u,\"sck_hz\":%" PRIu32
             ",\"mics\":%" PRIu32 ",\"depth\":%" PRIu32 ",\"watermark\":%" PRIu32 ",\"rate\":%" PRIu32
             ",\"format\":%" PRIu32 ",\"sample_bytes\":%u,\"mask\":%" PRIu32 ",\"frames\":%" PRIu32
             ",\"ram_bytes\":%zu,\"fpga_build\":\"%08" PRIx32 "\",\"fpga_git\":\"%08" PRIx32
             "\",\"build_flags\":%" PRIu32 ",\"page_mask\":%" PRIu32 ",\"diag_caps\":%" PRIu32,
             CAPTURER, FIRMWARE, PROTOCOL, LINK, LINK_BYTES_PER_S, set.ram ? "ram" : "stream",
             info.device_id, info.map_version, info.format_mask, info.link_config, info.sck_hz, info.mics,
             info.fifo_depth, stream.watermark, set.rate, set.format, f->sample_bytes, set.mask, set.frames,
             set.ram ? ram_bytes : (size_t)0, info.build_id, info.git_hash, info.build_flags, info.page_mask,
             info.diag_caps);
    snprintf(json + strlen(json), sizeof(json) - strlen(json),
             ",\"audio_caps\":%u,\"mute\":%u,\"limit\":%u,\"phase\":%u",
             audio_caps, opt->mute_mask, opt->limit_level, opt->rx_phase ? opt->rx_phase : 0x88);
    if (audio_caps & 0x800)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"live_gain\":%u",
                 audio_caps & 0x1000 ? 2u : 1u);
    if (!detected)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"disconnected\":%" PRIu32, disconnected);
    if (set.cal_id)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"cal\":\"%s\"", set.cal_id);
    if (set.polarity)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"invert\":%" PRIu32, set.polarity);
    if (opt->test)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"test\":%" PRIu32, opt->test);
    if (opt->dc_mode)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"dc\":%" PRIu32, opt->dc_mode);
    if (set.delay_count)
        append_delay(json, sizeof(json), opt->delay, info.mics);
    if (opt->fir_profile)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"fir\":%" PRIu32, opt->fir_profile);
    if (opt->spike_set)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"spike\":%" PRIu32, opt->spike_threshold);
    if (set.agc_db)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"agc\":%u", set.agc_db);
    if (opt->map_count) {
        for (uint32_t i = 0; i < info.mics; i++)
            snprintf(json + strlen(json), sizeof(json) - strlen(json), "%s%u", i ? "," : ",\"map\":[",
                     (unsigned)(i < opt->map_count ? opt->map[i] : i));
        snprintf(json + strlen(json), sizeof(json) - strlen(json), "]");
    }
    if (!set.ram)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), ",\"history_frames\":%" PRIu32,
                 history.capacity);
    for (uint32_t mic = 0; mic < info.mics; mic++)
        snprintf(json + strlen(json), sizeof(json) - strlen(json), "%s%u", mic ? "," : ",\"gain\":[",
                 (unsigned)gain[mic]);
    snprintf(json + strlen(json), sizeof(json) - strlen(json), "]}");
    tx_bytes = tx_busy_us = 0;
    if (!send_json('H', json))
        goto quiet; /* the host is gone; nobody to tell */

    limit = set.frames ? set.frames : INDEX_LIMIT;
    p.start_us = p.last_us = now_us();
    for (;;) {
        uint32_t first, n, want = CHUNK_FRAMES;

        now = now_us();
        if (now - p.last_us >= STATUS_US && !send_status(&p, array, ram_used, now)) {
            stop = "usb";
            break;
        }
        enum request req = host_request(&resend_first, &resend_frames);
        switch (req) {
        case REQUEST_NONE:
            break;
        case REQUEST_STOP:
            stop = "host";
            break;
        case REQUEST_GAIN:
        case REQUEST_MUTE:
            if (!live_control(array, info.mics, trim, p.next, line + 5,
                              req == REQUEST_MUTE, info.diag_caps & 0x1000))
                stop = "usb";
            break;
        case REQUEST_RESEND: {
            /* Frames the host's USB driver lost, sent again at once. */
            uint32_t end = resend_frames > UINT32_MAX - resend_first ? UINT32_MAX : resend_first + resend_frames;
            uint64_t sent = 0;
            bool ok = set.ram ? upload(runs, run_count, ram, row, resend_first, end, &sent)
                              : history_send(&history, resend_first, end, &sent);

            /* newest: the index after the newest frame sent, so the host can
             * see how far behind its request came. */
            snprintf(json, sizeof(json),
                     "{\"first\":%" PRIu32 ",\"asked\":%" PRIu32 ",\"frames\":%" PRIu64 ",\"newest\":%" PRIu32 "}",
                     resend_first, resend_frames, sent, p.next);
            if (!ok || !send_json('R', json))
                stop = "usb";
            break;
        }
        }
        if (strcmp(stop, "done"))
            break;
        if (set.ram) {
            size_t room = (ram_bytes - ram_used) / row;

            if (!room) {
                stop = "full";
                break;
            }
            want = room < want ? (uint32_t)room : want;
        }
        ret = drv_pdm_array_read(array, frames_in, want, READ_TIMEOUT_MS, &first);
        if (ret < 0) {
            snprintf(error, sizeof(error), "read: %s", strerror(-ret));
            stop = "error";
            break;
        }
        if (!ret)
            continue;
        n = (uint32_t)ret;
        if (first >= limit) {
            advance(&p, limit, 0); /* frames lost up to the end */
            break;
        }
        if (n > limit - first)
            n = limit - first;
        if (set.agc_db) {
            if (first != p.next)
                agc_init(&p.agc, set.agc_db, rate_hz[set.rate]);
            agc_process(&p.agc, frames_in, n, stream.channels, set.format);
        }
        if (set.ram) {
            if (run_count && runs[run_count - 1].first + runs[run_count - 1].count == first) {
                runs[run_count - 1].count += n;
            } else {
                if (run_count == run_space) {
                    size_t space = run_space ? 2 * run_space : 64;
                    struct run *grown = realloc(runs, space * sizeof(*runs));

                    if (!grown) {
                        snprintf(error, sizeof(error), "out of memory");
                        stop = "error";
                        break;
                    }
                    runs = grown;
                    run_space = space;
                }
                runs[run_count++] = (struct run){first, n, ram_used};
            }
            pack(f, &stream, frames_in, n, ram + ram_used);
            ram_used += (size_t)n * row;
        } else {
            pack(f, &stream, frames_in, n, packet + DATA_HEADER);
            history_put(&history, first, n, packet + DATA_HEADER);
            if (!send_data(first, n, row, packet + DATA_HEADER)) {
                stop = "usb";
                break;
            }
        }
        advance(&p, first, n);
        if (p.next >= limit)
            break;
        /* A read returns what the driver holds, a FIFO drain's worth or
         * less, and each pass of this loop costs system calls. After a
         * short read, let a chunk gather in the driver's buffer
         * (BSP_PDM_ARRAY_BUFFER_MS, 200 ms by default) first. Wait in
         * poll() so that a stop or resend from the host ends the wait. */
        if ((uint32_t)ret < want) {
            uint64_t ms = ((uint64_t)(want - (uint32_t)ret) * 1000u + rate_hz[set.rate] - 1) / rate_hz[set.rate];

            drv_uart_poll(usb, (int)(ms < BATCH_WAIT_MAX_MS ? ms : BATCH_WAIT_MAX_MS));
        }
    }
    if (!set.frames && p.next >= limit && !strcmp(stop, "done"))
        stop = "index";
    now = now_us();
    capture_tx = tx_bytes;
    capture_busy = tx_busy_us;
    int stats_result = drv_pdm_array_get_stats(array, &st);
    bool snapshot = (info.diag_caps & 0x400) != 0;
    int meter_result = snapshot ? 0 : drv_pdm_array_get_meters(array, &meters);
    int stop_result = drv_pdm_array_stop(array);
    drv_pdm_array_timing_t timing = {0};
    if (!stop_result && (info.diag_caps & 0x1000))
        stop_result = drv_pdm_array_get_timing(array, &timing);
    if (snapshot) {
        meter_result = stop_result ? stop_result : drv_pdm_array_get_meters(array, &meters);
        if (!meter_result && !meters.snapshot)
            meter_result = -EIO;
    }
    if (!strcmp(stop, "done") && (stats_result || meter_result || stop_result)) {
        ret = stats_result ? stats_result : meter_result ? meter_result : stop_result;
        snprintf(error, sizeof(error), "final counters or stop: %s", strerror(-ret));
        stop = "error";
    }

    if (set.ram && strcmp(stop, "usb")) {
        uint64_t sent = 0;

        if (!upload(runs, run_count, ram, row, 0, UINT32_MAX, &sent))
            stop = "usb";
        upload_us = now_us() - now;
    }
    if (strcmp(stop, "usb")) {
        /* Stream: the link's load during the capture. RAM: its rate during the
         * upload, which sends as fast as the host reads. */
        uint64_t bytes = upload_us ? tx_bytes - capture_tx : tx_bytes;
        uint64_t busy = upload_us ? tx_busy_us - capture_busy : tx_busy_us;
        uint64_t span = upload_us ? upload_us : now - p.start_us;
        int n;

        n = snprintf(json, sizeof(json),
                 "\"frames\":%" PRIu64 ",\"next\":%" PRIu32 ",\"dropped\":%" PRIu64 ",\"crc_errors\":%" PRIu64
                 ",\"order_errors\":%" PRIu64 ",\"elapsed_us\":%" PRIu64 ",\"max_level\":%" PRIu32 ",\"overrun\":%d,"
                 "\"ram_peak\":%zu,\"fpga_dropped\":%" PRIu64 ",\"buffer_dropped\":%" PRIu64
                 ",\"tx_bytes\":%" PRIu64 ",\"tx_bytes_per_s\":%.0f,\"usb_busy\":%.3f",
                 p.frames, p.next, p.dropped, st.bad_frames, p.order_errors + st.order_errors, now - p.start_us,
                 st.max_fifo_level, st.fpga_dropped != 0 || (!meter_result && meters.drops != 0),
                 ram_used, st.fpga_dropped, st.buffer_dropped, tx_bytes,
                 span ? (double)bytes * 1e6 / (double)span : 0.0, span ? (double)busy / (double)span : 0.0);
        if (timing.valid & 1)
            n += snprintf(json + n, sizeof(json) - n, ",\"epoch_ticks\":%" PRIu64, timing.epoch);
        if (timing.valid & 2)
            n += snprintf(json + n, sizeof(json) - n, ",\"apply_frame\":%" PRIu32, timing.apply_frame);
        if (upload_us)
            snprintf(json + n, sizeof(json) - n, ",\"upload_us\":%" PRIu64 ",\"upload_bytes\":%" PRIu64, upload_us,
                     bytes);
        if (!meter_result) {
            n = (int)strlen(json);
            n += snprintf(json + n, sizeof(json) - n, ",\"stats_snapshot\":%u", !!meters.snapshot);
            if (meters.audio_caps & 2)
                n += snprintf(json + n, sizeof(json) - n, ",\"clip_mask\":%" PRIu32, meters.clipped);
            if (meters.diag_caps & 2)
                n += snprintf(json + n, sizeof(json) - n, ",\"hw_drops\":%" PRIu32, meters.drops);
            if (meters.diag_caps & 4)
                n += snprintf(json + n, sizeof(json) - n, ",\"fifo_peak\":%" PRIu32, meters.fifo_peak);
            if (meters.diag_caps & 16) {
                for (uint32_t i = 0; i < info.mics; ++i)
                    n += snprintf(json + n, sizeof(json) - n, "%s%u", i ? "," : ",\"peak16\":[",
                                  (unsigned)meters.peak[i]);
                snprintf(json + n, sizeof(json) - n, "]");
            }
        }
        if (!meter_result) {
            append_health(json, sizeof(json), &p, &meters);
            append_windows(json, sizeof(json), info.mics, &meters);
        }
        send_end(stop, error, json);
    }
    goto quiet;

fail:
    send_end("error", error, NULL);
quiet:
    drv_pdm_array_inst_destroy(&array);
    if (set.ram && run_count) {
        /* Keep the snapshot for resend, even if the host went away. */
        kept.ram = ram;
        kept.runs = runs;
        kept.run_count = run_count;
        kept.row = row;
        kept.bytes = ram_bytes;
        ram = NULL;
        runs = NULL;
    } else if (history.end) {
        /* Keep the frames sent for resend, likewise. */
        kept.history = history;
        kept.bytes = history.bytes;
        memset(&history, 0, sizeof(history));
    }
    /* A resend line the capture began to read is finished as a command. */
    collecting = false;
    history_free(&history);
    free(runs);
    free(ram);
    free(frames_in);
}

static void command_resend(char *args)
{
    uint32_t first = 0, frames = 0, end;
    uint64_t start, sent = 0;
    char error[96] = "", json[256];
    bool ok;

    if (!parse_resend(args, &first, &frames, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    if (!kept.ram && !kept.history.capacity) {
        send_end("error", "nothing to resend; a capture keeps its frames until the next one", NULL);
        return;
    }
    tx_bytes = tx_busy_us = 0;
    start = now_us();
    end = frames > UINT32_MAX - first ? UINT32_MAX : first + frames;
    ok = kept.ram ? upload(kept.runs, kept.run_count, kept.ram, kept.row, first, end, &sent)
                  : history_send(&kept.history, first, end, &sent);
    if (!ok)
        return; /* the host is gone */
    snprintf(json, sizeof(json),
             "\"first\":%" PRIu32 ",\"asked\":%" PRIu32 ",\"frames\":%" PRIu64 ",\"upload_us\":%" PRIu64
             ",\"upload_bytes\":%" PRIu64,
             first, frames, sent, now_us() - start, tx_bytes);
    send_end("resent", NULL, json);
}

/* Both pages travel in a single CRC-protected command. No partial command
 * may erase a page. The normal calibration API still owns profile changes. */
static void command_snapshot(const char *args, bool recover)
{
    struct pdm_snapshot image;
    uint8_t *data = (uint8_t *)&image;
    static const char hex[] = "0123456789abcdef";
    char error[128];
    if (recover) {
        if (strlen(args) != 9 + sizeof(image) * 2 || args[8] != ' ' ||
            strspn(args, hex) != 8 || strspn(args + 9, hex) != sizeof(image) * 2) {
            send_end("error", "invalid backup length or encoding", NULL);
            return;
        }
        for (size_t i = 0; i < sizeof(image); i++)
            data[i] = ((strchr(hex, args[9 + i*2]) - hex) << 4) | (strchr(hex, args[10 + i*2]) - hex);
        if (data_crc(0, data, sizeof(image)) != strtoul(args, NULL, 16)) {
            send_end("error", "backup CRC mismatch", NULL);
            return;
        }
    }
    drv_pdm_array_inst_t array = NULL;
    drv_pdm_array_info_t info;
    if (open_array(&array, &info, error, sizeof(error))) {
        send_end("error", error, NULL);
        return;
    }
    struct pdm_store store = {array, flash_read, flash_program, flash_erase};
    int ret = recover ? pdm_store_recover(&store, &image, info.mics)
                      : pdm_store_backup(&store, &image, info.mics);
    drv_pdm_array_inst_destroy(&array);
    if (ret) {
        snprintf(error, sizeof(error), "User Flash %s failed: %s", recover ? "recovery" : "backup", strerror(-ret));
        send_end("error", error, NULL);
        return;
    }
    if (!recover) {
        char json[sizeof(image) * 2 + 128];
        int n = snprintf(json, sizeof(json), "{\"protocol\":%d,\"mode\":\"flash\",\"mics\":%" PRIu32
                         ",\"crc32\":\"%08" PRIx32 "\",\"pages\":\"", PROTOCOL, info.mics,
                         data_crc(0, data, sizeof(image)));
        for (size_t i = 0; i < sizeof(image); i++) {
            json[n++] = hex[data[i] >> 4];
            json[n++] = hex[data[i] & 15];
        }
        strcpy(json + n, "\"}");
        if (!send_json('H', json))
            return;
    }
    send_end(recover ? "recovered" : "backup", NULL, NULL);
}

static void handle_line(char *command)
{
    char *args = command;

    while (*args && *args != ' ')
        args++;
    if (*args)
        *args++ = 0;
    if (!strcmp(command, "info"))
        command_info();
    else if (!strcmp(command, "flash-backup") || !strcmp(command, "flash-recover"))
        command_snapshot(args, !strcmp(command, "flash-recover"));
    else if (!strcmp(command, "cal-save"))
        command_cal_save(args);
    else if (!strcmp(command, "delay-save"))
        command_delay_save(args);
    else if (!strcmp(command, "cal-write") || !strcmp(command, "cal-restore"))
        command_flash(args, !strcmp(command, "cal-restore"));
    else if (!strcmp(command, "capture"))
        command_capture(args);
    else if (!strcmp(command, "resend"))
        command_resend(args);
    else if (!strcmp(command, "raw"))
        send_end("error", "raw is not supported: the driver checks every frame's CRC itself", NULL);
    else
        send_end("error", "unknown command", NULL);
}

/* One server per port: a second would read some of the host's bytes, so a
 * stop request could reach the wrong one. The lock goes with the process. */
static bool lock_server(void)
{
    struct flock fl = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    int fd = open(LOCK_FILE, O_RDWR | O_CREAT, 0644);

    if (fd < 0) {
        fprintf(stderr, "warning: %s: %s; cannot check for another server\n", LOCK_FILE, strerror(errno));
        return true;
    }
    if (!fcntl(fd, F_SETLK, &fl))
        return true; /* held while fd stays open, until exit */
    close(fd);
    return false;
}

static void usage(const char *program)
{
    fprintf(stderr,
            "usage: %s [--ram-mb N]\n"
            "  --ram-mb N  snapshot RAM limit in MB, 1-%u (default %u; a snapshot takes less if\n"
            "              the heap has less)\n",
            program, RAM_LIMIT_MB, RAM_DEFAULT_MB);
}

int main(int argc, char **argv)
{
    init_crc();
    for (int i = 1; i < argc; i++) {
        char *end;
        unsigned long mb;

        if (strcmp(argv[i], "--ram-mb") || i + 1 == argc) {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
        mb = strtoul(argv[++i], &end, 10);
        if (*end || !mb || mb > RAM_LIMIT_MB) {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
        ram_max = (size_t)mb << 20;
    }
    if (!lock_server()) {
        fprintf(stderr, "another pdm_array_usb.elf is already serving %s (see list_process)\n", USB_DEVICE);
        return EXIT_FAILURE;
    }
    if (drv_uart_inst_create_usb(USB_DEVICE, &usb)) {
        fprintf(stderr, "cannot open %s; is the USB device (CDC) enabled?\n", USB_DEVICE);
        return EXIT_FAILURE;
    }
    printf("PDM array capture server on %s; run pdm_capture.py or pdm_capture_gui.py on the host\n",
           USB_DEVICE);
    for (;;) {
        int ready;
        ssize_t n;

        if (input_pos == input_len) {
            ready = drv_uart_poll(usb, 1000);
            if (ready < 0) {
                /* Reported once after the host opens or closes the port. */
                usleep(100000);
                continue;
            }
            if (!ready)
                continue;
            n = drv_uart_read(usb, input, sizeof(input));
            if (n <= 0)
                continue;
            input_pos = 0;
            input_len = (size_t)n;
        }
        while (input_pos < input_len) {
            char c = (char)input[input_pos++];

            if (c == '\n' && swallow_lf) {
                swallow_lf = false;
                continue;
            }
            swallow_lf = false;
            if (c == '\n' || c == '\r') {
                char command[LINE_MAX];

                swallow_lf = c == '\r';
                if (line_len) {
                    /* A capture may collect the next line into line[]. */
                    memcpy(command, line, line_len);
                    command[line_len] = 0;
                    line_len = 0;
                    handle_line(command);
                    break; /* handlers may have consumed input */
                }
                continue;
            }
            if (line_len < sizeof(line) - 1)
                line[line_len++] = c;
        }
    }
}
