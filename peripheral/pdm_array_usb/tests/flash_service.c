/* Host integration test: real command parser, journal and gain computation.
 * Stop at START; no samples, UART, or SD files are needed. */
#include <assert.h>
#include <stdio.h>
#include <string.h>

static char sd[256];
static FILE *test_open(const char *name, const char *mode)
{
    assert(!strncmp(name, "/sdcard/pdm_", 12) && !strcmp(mode, "rb"));
    return sd[0] ? fmemopen(sd, strlen(sd), "r") : NULL;
}

#define main server_main
#define fopen test_open
#include "../pdm_array_usb.c"
#undef fopen
#undef main

static uint32_t words[1024], missing = 0x40, inversion;
static uint16_t gains[32];
static int starts, erases;
static char response[4096];
static size_t used;

int drv_uart_is_dtr_asserted(drv_uart_inst_t *p) { (void)p; return 1; }
int drv_uart_poll(drv_uart_inst_t *p, int timeout)
{
    (void)p;
    (void)timeout;
    return 0;
}
ssize_t drv_uart_read(drv_uart_inst_t *p, uint8_t *b, size_t n)
{
    (void)p;
    (void)b;
    (void)n;
    return 0;
}
ssize_t drv_uart_write(drv_uart_inst_t *p, const uint8_t *b, size_t n)
{
    (void)p;
    assert(used + n < sizeof(response));
    for (size_t i = 0; i < n; i++)
        response[used++] = b[i] ? b[i] : ' ';
    response[used] = 0;
    return n;
}

int drv_pdm_array_inst_create(int id, drv_pdm_array_inst_t *a)
{
    (void)id;
    *a = (void *)words;
    inversion = 0;
    starts = 0;
    for (int i = 0; i < 16; i++)
        gains[i] = 4096;
    return 0;
}
void drv_pdm_array_inst_destroy(drv_pdm_array_inst_t *a) { *a = NULL; }
int drv_pdm_array_get_info(drv_pdm_array_inst_t a, drv_pdm_array_info_t *i)
{
    (void)a;
    *i = (drv_pdm_array_info_t){.mics=16, .fifo_depth=512, .device_id=0xd1, .map_version=4,
                                .format_mask=0x107, .audio_caps=0x200, .page_mask=0x0e,
                                .git_hash=0xad29a60d, .build_flags=2};
    return 0;
}
int drv_pdm_array_flash_read(drv_pdm_array_inst_t a, unsigned i, uint32_t *v)
{
    (void)a;
    assert(i < 1024);
    *v = words[i];
    return 0;
}
int drv_pdm_array_flash_program(drv_pdm_array_inst_t a, unsigned i, uint32_t v)
{
    (void)a;
    assert(i < 1024);
    assert(!words[i]);
    words[i] = v;
    return 0;
}
int drv_pdm_array_flash_erase(drv_pdm_array_inst_t a, unsigned slot)
{
    (void)a;
    assert(slot < 2);
    erases++;
    memset(words + 512 * slot, 0, 2048);
    return 0;
}
int drv_pdm_array_get_meters(drv_pdm_array_inst_t a, drv_pdm_array_meters_t *m)
{
    (void)a;
    m->diag_caps = 0x140;
    m->audio_caps = 0x200;
    return 0;
}
int drv_pdm_array_detect(drv_pdm_array_inst_t a, uint32_t *mask)
{
    (void)a;
    *mask = missing;
    return 0;
}
int drv_pdm_array_set_polarity(drv_pdm_array_inst_t a, uint32_t mask)
{
    (void)a;
    inversion = mask;
    return 0;
}
int drv_pdm_array_set_gain(drv_pdm_array_inst_t a, uint32_t first, uint32_t n, const uint16_t *g)
{
    (void)a;
    memcpy(gains + first, g, n * sizeof(*g));
    return 0;
}
static uint8_t delay[32];
int drv_pdm_array_start_ext(drv_pdm_array_inst_t a, const drv_pdm_array_cfg_t *cfg,
                            const drv_pdm_array_options_t *o, drv_pdm_array_stream_t *s)
{
    (void)a;
    (void)cfg;
    (void)s;
    starts++;
    memset(delay, 0, sizeof(delay));
    if (o)
        memcpy(delay, o->delay, sizeof(delay));
    return -EIO;
}
int drv_pdm_array_read(drv_pdm_array_inst_t a, void *p, uint32_t n, int t, uint32_t *i)
{
    (void)a;
    (void)p;
    (void)n;
    (void)t;
    (void)i;
    abort();
}
int drv_pdm_array_get_stats(drv_pdm_array_inst_t a, drv_pdm_array_stats_t *s)
{
    (void)a;
    (void)s;
    abort();
}
int drv_pdm_array_get_gain(drv_pdm_array_inst_t a, uint32_t first, uint32_t n, uint16_t *g)
{
    (void)a;
    memcpy(g, gains + first, n * sizeof(*g));
    return 0;
}
int drv_pdm_array_set_gain_ramp(drv_pdm_array_inst_t a, uint32_t first, uint32_t n, const uint16_t *g,
                                uint32_t frames)
{
    if (frames == 64)
        return -EBUSY;
    return drv_pdm_array_set_gain(a, first, n, g);
}
int drv_pdm_array_stop(drv_pdm_array_inst_t a) { (void)a; abort(); }
int drv_pdm_array_get_timing(drv_pdm_array_inst_t a, drv_pdm_array_timing_t *t)
{
    (void)a;
    *t = (drv_pdm_array_timing_t){.valid = 3, .apply_frame = 517};
    return 0;
}
int drv_pdm_array_set_mute(drv_pdm_array_inst_t a, uint32_t mask)
{
    (void)a;
    return mask == 2 ? 0 : -EINVAL;
}

static void request(const char *line, const char *expect)
{
    char buf[256];
    strcpy(buf, line);
    used = 0;
    handle_line(buf);
    if (!strstr(response, expect)) {
        fprintf(stderr, "%s: %s\n", line, response);
        abort();
    }
}

int main(void)
{
    init_crc();
    /* Max-width window data must fit in a single end packet. */
    drv_pdm_array_meters_t m = {.snapshot=1, .metric_caps=31, .pdm_epoch=0xffff,
                                .pcm_epoch=0xffff, .pdm_length=65535};
    char json[3936] = "\"frames\":4294967295";
    for (int i = 0; i < 32; ++i) {
        m.pdm_ones[i] = 65535;
        m.rms_q8[i] = 4194304;
        m.dc_q10[i] = -16777216;
        m.window_spikes[i] = 1024;
        m.first_spike[i] = UINT32_MAX;
    }
    append_windows(json, sizeof(json), 32, &m);
    assert(strstr(json, "\"dc_q10\":[-16777216,") && strlen(json) < sizeof(json)-1536);
    send_end("done", NULL, json);
    assert(strstr(response, ",4294967295]}"));
    used = 0;
    m.pdm_epoch = m.pcm_epoch = 0;
    json[0] = 0;
    append_windows(json, sizeof(json), 32, &m);
    assert(!strstr(json, "rms_q8") && !strstr(json, "pdm_ones") && strstr(json, "first_spike"));
    ram_max = RAM_MIN;
    request("info", "\"state\":\"empty\"");
    strcpy(sd, "V1:SN7:0000ffbf:00000002:4096,4096,4096,4096,4096,4096,0,"
               "4096,4096,4096,4096,4096,4096,4096,4096,4096");
    request("cal-write SN7-9370cb95 0", "\"saved\"");
    char second[42], save_cmd[96];
    memcpy(strrchr(sd, ',') + 1, "6144", 4);
    assert(!pdm_calibration_id(sd, 16, second));
    snprintf(save_cmd, sizeof(save_cmd), "cal-write %s 1", second);
    request(save_cmd, "\"saved\"");
    request(save_cmd, "changed");
    assert(erases == 2);
    sd[0] = 0;
    request("info", second);
    assert(strstr(response, "\"factory\":\"SN7-9370cb95\""));
    request("capture gain=2048 invert=1", "start at");
    assert(starts == 1 && gains[15] == 3072 && inversion == 3 && !gains[6]);
    request("capture cal=off", "start at");
    assert(starts == 1 && gains[15] == 4096 && inversion == 0);
    missing = 0;
    request("capture", "population");
    assert(!starts);
    request("cal-restore SN7-9370cb95 2", "population");
    assert(erases == 2);
    missing = 0x40;
    request("cal-restore SN7-9370cb95 2", "\"saved\"");
    request("capture", "start at");
    assert(starts == 1 && gains[15] == 4096 && inversion == 2 && erases == 3);
    request("delay-save 3 1,2", "one delay");
    request("delay-save 2 1,2,0,0,0,0,0,0,0,0,0,0,0,0,0,63", "changed");
    request("delay-save 3 1,2,0,0,0,0,0,0,0,0,0,0,0,0,0,63", "\"saved\"");
    request("info", "\"delay\":[1,2,0");
    assert(erases == 4 && strstr(response, "SN7-9370cb95"));
    request("capture map=1,0", "start at");
    assert(delay[0] == 1 && delay[1] == 2 && delay[15] == 63);
    request("capture delay=0", "start at");
    assert(!delay[0] && !delay[15] && inversion == 2);
    request("capture cal=off", "start at");
    assert(!delay[0] && !delay[15] && !inversion);
    request("capture delay=64", "0..63");
    request("capture delay=1,2,", "0..63");
    request("capture delay=1 delay=2", "0..63");
    request("capture delay=1,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0", "exceeds");
    request("capture agc=12 fir=2 spike=0", "start at");
    request("capture test=4 agc=12", "AGC invalid");
    request("capture agc=5", "bad setting");
    request("capture spike=32769", "bad setting");
    request("capture fir=4", "bad setting");
    request("capture phase=0x98 limit=32767", "start at");
    request("capture phase=0x98 limit=32768", "bad setting");
    request("capture phase=0x84", "bad setting");
    struct profile trim = {.trim.gain = {6144, 4096}};
    char cmd[] = "gain 7 256 2048,4096\nresend first=1 frames=2\n";
    memcpy(input, cmd, sizeof(cmd)-1);
    input_len = sizeof(cmd)-1;
    input_pos = 0;
    uint32_t first, count;
    assert(host_request(&first, &count) == REQUEST_GAIN);
    used = 0;
    assert(live_control(NULL, 2, &trim, 400, line+5, false, true));
    assert(strstr(response, "\"apply_frame\":517"));
    assert(strstr(response, "\"id\":7,\"next\":400,\"ramp\":256,\"gain\":[3072,4096]"));
    assert(host_request(&first, &count) == REQUEST_RESEND && first == 1 && count == 2);
    const char *bad[] = {"8 256 65535,1", "9 64 2,3", "10 64 2", "11 55 2,3"};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        used = 0;
        strcpy(line, bad[i]);
        assert(live_control(NULL, 2, &trim, 500, line, false, false));
        assert(strstr(response, "\"error\"") && gains[0] == 3072 && gains[1] == 4096);
    }
    used = 0;
    strcpy(line, "12 0x2");
    assert(live_control(NULL, 16, NULL, 512, line, true, true));
    assert(strstr(response, "\"mute\":2,\"apply_frame\":517") && gains[0] == 3072);
    puts("PASS: Flash, auto gain/polarity, SD-free restore, live gain, mute, timing, busy, overflow, resend");
    return 0;
}
