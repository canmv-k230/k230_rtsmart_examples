/* Copyright (c) 2026, Canaan Bright Sight Co., Ltd
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
 * CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
 * INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Two MIPI sensors, one VICAP preview channel each.
 *
 *   CSI s1 (default 0, OV9732) → VICAP CHN1 → VO VIDEO0
 *   CSI s2 (default 1, OV9286) → VICAP CHN1 → VO VIDEO1
 *
 * The panel stays in its native orientation. Each picture is only scaled
 * down, the same way sample_vicap_sensor previews one sensor. A portrait
 * panel stacks the two pictures; a landscape panel places them side by side.
 *
 * Both sensors use VICAP offline mode. That maps to one ISP in MCM, so each
 * Bayer sensor keeps its own pipeline. Online mode bypasses that mux and the
 * second init overwrites the first sensor.
 *
 *   sample_dual_sensor -c 20
 *   sample_dual_sensor -c 20 -s1 0 -w1 1280 -h1 720 -fps1 30 \
 *                        -s2 1 -w2 1280 -h2 720 -fps2 30
 */

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "k_module.h"
#include "k_sys_comm.h"
#include "k_vb_comm.h"
#include "k_vicap_comm.h"
#include "k_video_comm.h"
#include "k_vo_comm.h"
#include "kd_display.h"
#include "mpi_sensor_api.h"
#include "mpi_sys_api.h"
#include "mpi_vb_api.h"
#include "mpi_vicap_api.h"

#define DEFAULT_WIDTH       1280
#define DEFAULT_HEIGHT      720
#define DEFAULT_FPS         30
#define DEFAULT_CSI1        VICAP_DEV_ID_0
#define DEFAULT_CSI2        VICAP_DEV_ID_1
#define VICAP_BUFFER_COUNT  6
#define PREVIEW_CHN         VICAP_CHN_ID_1
#define SENSOR_COUNT        2

typedef struct {
    const char *name;
    k_vicap_dev csi;
    k_u32 width;
    k_u32 height;
    k_u32 fps;
    k_vo_layer_id layer;
    k_u32 out_width;
    k_u32 out_height;
    k_u32 layer_x;
    k_u32 layer_y;
    k_vicap_sensor_info info;
    k_bool initialized;
    k_bool bound;
    k_bool streaming;
} sensor_slot;

typedef struct {
    k_connector_type connector;
    sensor_slot sensor[SENSOR_COUNT];
    k_u32 screen_width;
    k_u32 screen_height;
    k_bool vb_initialized;
    k_bool display_initialized;
} app_context;

static volatile sig_atomic_t g_exit_requested;

static void signal_handler(int signo)
{
    (void)signo;
    g_exit_requested = 1;
}

static const char *mipi_lanes_name(k_vicap_mipi_lanes lanes)
{
    switch (lanes) {
    case VICAP_MIPI_1LANE:
        return "1lane";
    case VICAP_MIPI_2LANE:
        return "2lane";
    case VICAP_MIPI_4LANE:
        return "4lane";
    default:
        return "unknown";
    }
}

static void print_usage(const char *program)
{
    printf("Usage: %s -c <connector> [options]\n", program);
    printf("  -c <type>     Connector type from list_connector (required)\n");
    printf("  -s1 <0|1|2>   Sensor 1 CSI  [default: %d, OV9732]\n", DEFAULT_CSI1);
    printf("  -w1 <width>   Sensor 1 width  [default: %d]\n", DEFAULT_WIDTH);
    printf("  -h1 <height>  Sensor 1 height [default: %d]\n", DEFAULT_HEIGHT);
    printf("  -fps1 <fps>   Sensor 1 fps    [default: %d]\n", DEFAULT_FPS);
    printf("  -s2 <0|1|2>   Sensor 2 CSI  [default: %d, OV9286]\n", DEFAULT_CSI2);
    printf("  -w2 <width>   Sensor 2 width  [default: %d]\n", DEFAULT_WIDTH);
    printf("  -h2 <height>  Sensor 2 height [default: %d]\n", DEFAULT_HEIGHT);
    printf("  -fps2 <fps>   Sensor 2 fps    [default: %d]\n", DEFAULT_FPS);
    printf("  -h, --help    Show this help\n");
    printf("\nEach sensor opens VICAP CHN1 and is scaled down into half the screen.\n");
    printf("Press Ctrl+C to stop.\n");
}

static k_s32 parse_u32(const char *text, k_u32 *value, k_u32 min_value, k_u32 max_value)
{
    char *end;
    long parsed;

    if (text == NULL || *text == '\0')
        return K_FAILED;
    errno = 0;
    parsed = strtol(text, &end, 10);
    if (errno != 0 || *end != '\0' || parsed < (long)min_value || parsed > (long)max_value)
        return K_FAILED;
    *value = (k_u32)parsed;
    return K_SUCCESS;
}

static k_s32 take_arg(int argc, char **argv, int *index, const char **value)
{
    if (*index + 1 >= argc) {
        printf("ERROR: %s needs a value\n", argv[*index]);
        return K_FAILED;
    }
    *value = argv[++(*index)];
    return K_SUCCESS;
}

static k_s32 parse_options(int argc, char **argv, app_context *ctx)
{
    k_bool connector_set = K_FALSE;
    int i;

    ctx->sensor[0].name = "sensor1";
    ctx->sensor[0].csi = DEFAULT_CSI1;
    ctx->sensor[0].width = DEFAULT_WIDTH;
    ctx->sensor[0].height = DEFAULT_HEIGHT;
    ctx->sensor[0].fps = DEFAULT_FPS;
    ctx->sensor[0].layer = K_VO_LAYER_VIDEO0;

    ctx->sensor[1].name = "sensor2";
    ctx->sensor[1].csi = DEFAULT_CSI2;
    ctx->sensor[1].width = DEFAULT_WIDTH;
    ctx->sensor[1].height = DEFAULT_HEIGHT;
    ctx->sensor[1].fps = DEFAULT_FPS;
    ctx->sensor[1].layer = K_VO_LAYER_VIDEO1;

    for (i = 1; i < argc; ++i) {
        const char *option = argv[i];
        const char *value = NULL;
        k_u32 parsed = 0;

        if (strcmp(option, "-h") == 0 || strcmp(option, "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        }
        if (take_arg(argc, argv, &i, &value) != K_SUCCESS)
            return K_FAILED;

        if (strcmp(option, "-c") == 0) {
            if (parse_u32(value, &parsed, 0, 0x7fffffff) != K_SUCCESS) {
                printf("ERROR: invalid connector type '%s'\n", value);
                return K_FAILED;
            }
            ctx->connector = (k_connector_type)parsed;
            connector_set = K_TRUE;
        } else if (strcmp(option, "-s1") == 0 || strcmp(option, "-s2") == 0) {
            sensor_slot *slot = (option[2] == '1') ? &ctx->sensor[0] : &ctx->sensor[1];
            if (parse_u32(value, &parsed, 0, VICAP_DEV_ID_MAX - 1) != K_SUCCESS) {
                printf("ERROR: %s must be a CSI id in 0-%d\n", option, VICAP_DEV_ID_MAX - 1);
                return K_FAILED;
            }
            slot->csi = (k_vicap_dev)parsed;
        } else if (strcmp(option, "-w1") == 0 || strcmp(option, "-w2") == 0) {
            sensor_slot *slot = (option[2] == '1') ? &ctx->sensor[0] : &ctx->sensor[1];
            if (parse_u32(value, &slot->width, 1, 65535) != K_SUCCESS) {
                printf("ERROR: invalid %s '%s'\n", option, value);
                return K_FAILED;
            }
        } else if (strcmp(option, "-h1") == 0 || strcmp(option, "-h2") == 0) {
            sensor_slot *slot = (option[2] == '1') ? &ctx->sensor[0] : &ctx->sensor[1];
            if (parse_u32(value, &slot->height, 1, 65535) != K_SUCCESS) {
                printf("ERROR: invalid %s '%s'\n", option, value);
                return K_FAILED;
            }
        } else if (strcmp(option, "-fps1") == 0 || strcmp(option, "-fps2") == 0) {
            sensor_slot *slot = (strcmp(option, "-fps1") == 0) ? &ctx->sensor[0] : &ctx->sensor[1];
            if (parse_u32(value, &slot->fps, 1, 240) != K_SUCCESS) {
                printf("ERROR: invalid %s '%s'\n", option, value);
                return K_FAILED;
            }
        } else {
            printf("ERROR: unknown option '%s'\n", option);
            print_usage(argv[0]);
            return K_FAILED;
        }
    }

    if (!connector_set) {
        printf("ERROR: -c is required\n");
        print_usage(argv[0]);
        return K_FAILED;
    }
    if (ctx->sensor[0].csi == ctx->sensor[1].csi) {
        printf("ERROR: the two sensors cannot use the same CSI (%d)\n", ctx->sensor[0].csi);
        return K_FAILED;
    }
    return K_SUCCESS;
}

static k_u32 align_down(k_u32 value, k_u32 alignment)
{
    if (alignment <= 1)
        return value;
    return value - value % alignment;
}

/* Fit the sensor inside the slot. Never scale up: the preview channel used by
 * sample_vicap_sensor only downscales, and upscaling the color sensor came out
 * garbled on this panel. */
static void fit_downscale(k_u32 src_w, k_u32 src_h, k_u32 limit_w, k_u32 limit_h,
                          k_u32 *out_w, k_u32 *out_h)
{
    k_u32 width;
    k_u32 height;

    if (src_w == 0 || src_h == 0 || limit_w < 16 || limit_h < 2) {
        *out_w = 0;
        *out_h = 0;
        return;
    }

    if ((k_u64)src_w * limit_h >= (k_u64)src_h * limit_w) {
        width = limit_w;
        height = (k_u32)((k_u64)limit_w * src_h / src_w);
    } else {
        height = limit_h;
        width = (k_u32)((k_u64)limit_h * src_w / src_h);
    }
    if (width > src_w)
        width = src_w;
    if (height > src_h)
        height = src_h;
    width = align_down(width, 16);
    height = align_down(height, 2);
    *out_w = width;
    *out_h = height;
}

static k_s32 vb_init(app_context *ctx)
{
    k_vb_config config;
    k_vb_supplement_config supplement;
    k_s32 ret;

    memset(&config, 0, sizeof(config));
    config.max_pool_cnt = 64;
    ret = kd_mpi_vb_set_config(&config);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_mpi_vb_set_config failed, ret=%d\n", ret);
        return ret;
    }

    memset(&supplement, 0, sizeof(supplement));
    supplement.supplement_config |= VB_SUPPLEMENT_JPEG_MASK;
    ret = kd_mpi_vb_set_supplement_config(&supplement);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_mpi_vb_set_supplement_config failed, ret=%d\n", ret);
        return ret;
    }

    ret = kd_mpi_vb_init();
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_mpi_vb_init failed, ret=%d\n", ret);
        return ret;
    }
    ctx->vb_initialized = K_TRUE;
    return K_SUCCESS;
}

static k_s32 display_init(app_context *ctx)
{
    k_s32 ret;

    ret = kd_display_init(ctx->connector, 0, 0, GDMA_ROTATE_NONE);
    if (ret != K_SUCCESS) {
        printf("ERROR: connector init failed, ret=%d\n", ret);
        return ret;
    }
    ctx->display_initialized = K_TRUE;

    ret = kd_display_get_resolution(&ctx->screen_width, &ctx->screen_height);
    if (ret != K_SUCCESS || ctx->screen_width == 0 || ctx->screen_height == 0) {
        printf("ERROR: cannot get display resolution for connector %d\n", ctx->connector);
        return ret == K_SUCCESS ? K_FAILED : ret;
    }
    printf("Display: connector=%d screen=%ux%u rotate=0\n",
           ctx->connector, ctx->screen_width, ctx->screen_height);
    return K_SUCCESS;
}

static k_s32 layout_previews(app_context *ctx)
{
    k_bool portrait = ctx->screen_height > ctx->screen_width;
    k_u32 area_w = portrait ? ctx->screen_width : ctx->screen_width / 2;
    k_u32 area_h = portrait ? ctx->screen_height / 2 : ctx->screen_height;
    k_u32 limit_w = align_down(area_w, 16);
    k_u32 limit_h = align_down(area_h, 2);
    int i;

    if (limit_w < 16 || limit_h < 2) {
        printf("ERROR: screen %ux%u is too small for two previews\n",
               ctx->screen_width, ctx->screen_height);
        return K_FAILED;
    }

    for (i = 0; i < SENSOR_COUNT; ++i) {
        sensor_slot *slot = &ctx->sensor[i];
        k_u32 origin_x = portrait ? 0 : (k_u32)i * area_w;
        k_u32 origin_y = portrait ? (k_u32)i * area_h : 0;

        fit_downscale(slot->info.width, slot->info.height, limit_w, limit_h,
                      &slot->out_width, &slot->out_height);
        if (slot->out_width == 0 || slot->out_height == 0) {
            printf("ERROR: %s %ux%u cannot fit in %ux%u\n",
                   slot->name, slot->info.width, slot->info.height, limit_w, limit_h);
            return K_FAILED;
        }
        slot->layer_x = align_down(origin_x + (area_w - slot->out_width) / 2, 2);
        slot->layer_y = align_down(origin_y + (area_h - slot->out_height) / 2, 2);
        printf("INFO: %s preview %ux%u at (%u,%u)\n",
               slot->name, slot->out_width, slot->out_height, slot->layer_x, slot->layer_y);
    }
    return K_SUCCESS;
}

static k_s32 configure_layers(app_context *ctx)
{
    int i;

    for (i = 0; i < SENSOR_COUNT; ++i) {
        sensor_slot *slot = &ctx->sensor[i];
        k_s32 ret = kd_display_layer_configure(slot->layer, PIXEL_FORMAT_YUV_SEMIPLANAR_420,
                                               slot->out_width, slot->out_height,
                                               slot->layer_x, slot->layer_y);
        if (ret != K_SUCCESS) {
            printf("ERROR: configure %s layer failed, ret=%d\n", slot->name, ret);
            return ret;
        }
        ret = kd_display_layer_enable(slot->layer);
        if (ret != K_SUCCESS) {
            printf("ERROR: enable %s layer failed, ret=%d\n", slot->name, ret);
            return ret;
        }
    }
    return K_SUCCESS;
}

static k_s32 probe_sensor(sensor_slot *slot)
{
    k_vicap_probe_config probe_cfg;
    k_vicap_sensor_info sensor_info;
    k_s32 ret;

    memset(&probe_cfg, 0, sizeof(probe_cfg));
    memset(&sensor_info, 0, sizeof(sensor_info));
    probe_cfg.csi_num = slot->csi;
    probe_cfg.width = slot->width;
    probe_cfg.height = slot->height;
    probe_cfg.fps = slot->fps;

    ret = kd_mpi_sensor_adapt_get_ex(&probe_cfg, &sensor_info, VICAP_MIPI_LANE_PREF_ANY);
    if (ret != K_SUCCESS) {
        printf("ERROR: probe %s on CSI %d for %ux%u@%u failed, ret=%d\n",
               slot->name, slot->csi, slot->width, slot->height, slot->fps, ret);
        return ret;
    }

    ret = kd_mpi_vicap_get_sensor_info(sensor_info.sensor_type, &sensor_info);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_mpi_vicap_get_sensor_info(%s) failed, ret=%d\n", slot->name, ret);
        return ret;
    }
    if (sensor_info.sensor_name == NULL || sensor_info.width == 0 || sensor_info.height == 0) {
        printf("ERROR: probe returned incomplete sensor info on CSI %d\n", slot->csi);
        return K_FAILED;
    }
    if (sensor_info.csi_num != (k_vicap_csi_num)(slot->csi + VICAP_CSI0)) {
        printf("ERROR: sensor type %d is on CSI %d, but %s requested CSI %d\n",
               sensor_info.sensor_type, (int)sensor_info.csi_num - 1, slot->name, slot->csi);
        return K_FAILED;
    }
    if (slot->width != sensor_info.width || slot->height != sensor_info.height ||
        slot->fps != sensor_info.fps) {
        printf("WARN: %s requested %ux%u@%u, selected %ux%u@%u\n",
               slot->name, slot->width, slot->height, slot->fps,
               sensor_info.width, sensor_info.height, sensor_info.fps);
    }

    slot->info = sensor_info;
    printf("%s CSI%d: %s %ux%u@%u %s\n",
           slot->name, slot->csi,
           sensor_info.sensor_name, sensor_info.width, sensor_info.height, sensor_info.fps,
           mipi_lanes_name(sensor_info.mipi_lanes));
    return K_SUCCESS;
}

static k_vicap_work_mode select_work_mode(k_u32 width, k_u32 height)
{
    if (width > VICAP_SENSOR_MAX_WIDTH || height > VICAP_SENSOR_MAX_HEIGH) {
        printf("INFO: acq %ux%u > %ux%u, use SW_TILE\n",
               width, height, VICAP_SENSOR_MAX_WIDTH, VICAP_SENSOR_MAX_HEIGH);
        return VICAP_WORK_SW_TILE_MODE;
    }
    return VICAP_WORK_OFFLINE_MODE;
}

static void fill_preview_chn(k_vicap_chn_attr *chn_attr, const k_vicap_dev_attr *dev_attr,
                             k_u32 out_w, k_u32 out_h)
{
    k_u32 src_w = dev_attr->acq_win.width;
    k_u32 src_h = dev_attr->acq_win.height;
    k_u32 crop_w = (src_w >= 1920) ? 1920 : align_down(src_w, 16);
    k_u32 crop_h = (src_h >= 1080) ? 1080 : align_down(src_h, 2);

    if (crop_w > src_w)
        crop_w = align_down(src_w, 16);
    if (crop_h > src_h)
        crop_h = align_down(src_h, 2);
    if (out_w > crop_w)
        out_w = crop_w;
    if (out_h > crop_h)
        out_h = crop_h;

    memset(chn_attr, 0, sizeof(*chn_attr));
    chn_attr->out_win.width = out_w;
    chn_attr->out_win.height = out_h;
    chn_attr->crop_win.h_start = (src_w > crop_w) ? ((src_w - crop_w) / 2) & ~1u : 0;
    chn_attr->crop_win.v_start = (src_h > crop_h) ? ((src_h - crop_h) / 2) & ~1u : 0;
    chn_attr->crop_win.width = crop_w;
    chn_attr->crop_win.height = crop_h;
    chn_attr->scale_win = chn_attr->out_win;
    chn_attr->crop_enable = K_TRUE;
    chn_attr->scale_enable = (out_w != crop_w || out_h != crop_h) ? K_TRUE : K_FALSE;
    chn_attr->chn_enable = K_TRUE;
    chn_attr->pix_format = PIXEL_FORMAT_YUV_SEMIPLANAR_420;
    chn_attr->buffer_num = VICAP_BUFFER_COUNT;
    chn_attr->buffer_size = VB_ALIGN_UP(out_w * out_h * 3 / 2, 4096);
    chn_attr->alignment = 12;
    chn_attr->buffer_pool_id = VB_INVALID_POOLID;
}

static k_s32 vicap_init_slot(sensor_slot *slot)
{
    k_vicap_dev_attr dev_attr;
    k_vicap_chn_attr chn_attr;
    k_s32 ret;

    memset(&dev_attr, 0, sizeof(dev_attr));
    dev_attr.acq_win.width = slot->info.width;
    dev_attr.acq_win.height = slot->info.height;
    dev_attr.input_type = VICAP_INPUT_TYPE_SENSOR;
    dev_attr.mode = select_work_mode(slot->info.width, slot->info.height);
    dev_attr.buffer_num = VICAP_BUFFER_COUNT;
    dev_attr.buffer_size = VB_ALIGN_UP(slot->info.width * slot->info.height * 2, 4096);
    dev_attr.buffer_pool_id = VB_INVALID_POOLID;
    dev_attr.pipe_ctrl.data = 0xFFFFFFFF;
    dev_attr.pipe_ctrl.bits.af_enable = 0;
    dev_attr.pipe_ctrl.bits.ahdr_enable = 0;
    /* 3DNR is one shared block, latched by the first VICAP init. */
    dev_attr.pipe_ctrl.bits.dnr3_enable = 0;
    dev_attr.pipe_ctrl.bits.ae_enable = 1;
    dev_attr.pipe_ctrl.bits.awb_enable = 1;
    dev_attr.dw_enable = K_FALSE;
    dev_attr.mirror = VICAP_MIRROR_NONE;
    memcpy(&dev_attr.sensor_info, &slot->info, sizeof(slot->info));

    printf("INFO: %s work mode %s\n", slot->name,
           dev_attr.mode == VICAP_WORK_OFFLINE_MODE ? "offline/mcm" : "sw_tile");
    ret = kd_mpi_vicap_set_dev_attr(slot->csi, dev_attr);
    if (ret != K_SUCCESS) {
        printf("ERROR: set_dev_attr %s CSI %d failed, ret=%d\n", slot->name, slot->csi, ret);
        return ret;
    }

    fill_preview_chn(&chn_attr, &dev_attr, slot->out_width, slot->out_height);
    slot->out_width = chn_attr.out_win.width;
    slot->out_height = chn_attr.out_win.height;
    printf("INFO: %s CHN1 crop %ux%u@(%u,%u) -> out %ux%u\n",
           slot->name, chn_attr.crop_win.width, chn_attr.crop_win.height,
           chn_attr.crop_win.h_start, chn_attr.crop_win.v_start,
           chn_attr.out_win.width, chn_attr.out_win.height);

    ret = kd_mpi_vicap_set_chn_attr(slot->csi, PREVIEW_CHN, chn_attr);
    if (ret != K_SUCCESS) {
        printf("ERROR: set_chn_attr %s failed, ret=%d\n", slot->name, ret);
        return ret;
    }
    ret = kd_mpi_vicap_set_database_parse_mode(slot->csi, VICAP_DATABASE_PARSE_XML_JSON);
    if (ret != K_SUCCESS) {
        printf("ERROR: set_database_parse_mode %s failed, ret=%d\n", slot->name, ret);
        return ret;
    }
    ret = kd_mpi_vicap_init(slot->csi);
    if (ret != K_SUCCESS) {
        printf("ERROR: vicap init %s CSI %d failed, ret=%d\n", slot->name, slot->csi, ret);
        return ret;
    }
    slot->initialized = K_TRUE;
    return K_SUCCESS;
}

static k_mpp_chn mpp_channel(k_mod_id module, k_s32 device, k_s32 channel)
{
    k_mpp_chn result;

    result.mod_id = module;
    result.dev_id = device;
    result.chn_id = channel;
    return result;
}

static k_s32 bind_slots(app_context *ctx)
{
    int i;

    for (i = 0; i < SENSOR_COUNT; ++i) {
        sensor_slot *slot = &ctx->sensor[i];
        k_mpp_chn vi = mpp_channel(K_ID_VI, slot->csi, PREVIEW_CHN);
        k_mpp_chn vo = mpp_channel(K_ID_VO, K_VO_DISPLAY_DEV_ID, slot->layer);
        k_s32 ret = kd_mpi_sys_bind(&vi, &vo);
        if (ret != K_SUCCESS) {
            printf("ERROR: bind %s CSI %d CHN1 -> VO layer %d failed, ret=0x%x\n",
                   slot->name, slot->csi, slot->layer, ret);
            return ret;
        }
        slot->bound = K_TRUE;
        printf("Bind %s VICAP(csi%d,ch1) -> VO(layer=%d) OK\n",
               slot->name, slot->csi, slot->layer);
    }
    return K_SUCCESS;
}

static void unbind_slots(app_context *ctx)
{
    int i;

    for (i = SENSOR_COUNT - 1; i >= 0; --i) {
        sensor_slot *slot = &ctx->sensor[i];
        k_mpp_chn vi;
        k_mpp_chn vo;
        k_s32 ret;

        if (!slot->bound)
            continue;
        vi = mpp_channel(K_ID_VI, slot->csi, PREVIEW_CHN);
        vo = mpp_channel(K_ID_VO, K_VO_DISPLAY_DEV_ID, slot->layer);
        ret = kd_mpi_sys_unbind(&vi, &vo);
        if (ret != K_SUCCESS)
            printf("WARN: unbind %s failed, ret=0x%x\n", slot->name, ret);
        slot->bound = K_FALSE;
    }
}

static void cleanup(app_context *ctx)
{
    int i;

    for (i = SENSOR_COUNT - 1; i >= 0; --i) {
        if (!ctx->sensor[i].streaming)
            continue;
        kd_mpi_vicap_stop_stream(ctx->sensor[i].csi);
        ctx->sensor[i].streaming = K_FALSE;
    }
    unbind_slots(ctx);
    for (i = SENSOR_COUNT - 1; i >= 0; --i) {
        if (!ctx->sensor[i].initialized)
            continue;
        kd_mpi_vicap_deinit(ctx->sensor[i].csi);
        ctx->sensor[i].initialized = K_FALSE;
    }
    if (ctx->display_initialized) {
        kd_display_layer_disable(K_VO_LAYER_VIDEO0);
        kd_display_layer_disable(K_VO_LAYER_VIDEO1);
        kd_display_deinit();
        ctx->display_initialized = K_FALSE;
    }
    if (ctx->vb_initialized) {
        kd_mpi_vb_exit();
        ctx->vb_initialized = K_FALSE;
    }
}

int main(int argc, char **argv)
{
    app_context ctx;
    k_s32 ret;
    int i;

    memset(&ctx, 0, sizeof(ctx));
    ret = parse_options(argc, argv, &ctx);
    if (ret != K_SUCCESS)
        return ret > 0 ? 0 : 1;

    printf("Two-sensor preview: %s CSI %d %ux%u@%u, %s CSI %d %ux%u@%u\n",
           ctx.sensor[0].name, ctx.sensor[0].csi,
           ctx.sensor[0].width, ctx.sensor[0].height, ctx.sensor[0].fps,
           ctx.sensor[1].name, ctx.sensor[1].csi,
           ctx.sensor[1].width, ctx.sensor[1].height, ctx.sensor[1].fps);

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    ret = vb_init(&ctx);
    if (ret != K_SUCCESS)
        goto done;
    ret = display_init(&ctx);
    if (ret != K_SUCCESS)
        goto done;

    for (i = 0; i < SENSOR_COUNT; ++i) {
        ret = probe_sensor(&ctx.sensor[i]);
        if (ret != K_SUCCESS)
            goto done;
    }
    ret = layout_previews(&ctx);
    if (ret != K_SUCCESS)
        goto done;

    for (i = 0; i < SENSOR_COUNT; ++i) {
        ret = vicap_init_slot(&ctx.sensor[i]);
        if (ret != K_SUCCESS)
            goto done;
    }
    ret = configure_layers(&ctx);
    if (ret != K_SUCCESS)
        goto done;
    ret = bind_slots(&ctx);
    if (ret != K_SUCCESS)
        goto done;

    for (i = 0; i < SENSOR_COUNT; ++i) {
        ret = kd_mpi_vicap_start_stream(ctx.sensor[i].csi);
        if (ret != K_SUCCESS) {
            printf("ERROR: start_stream %s CSI %d failed, ret=%d\n",
                   ctx.sensor[i].name, ctx.sensor[i].csi, ret);
            goto done;
        }
        ctx.sensor[i].streaming = K_TRUE;
    }

    printf("Two-sensor preview running. Press Ctrl+C to stop.\n");
    while (!g_exit_requested)
        usleep(100 * 1000);
    ret = K_SUCCESS;

done:
    if (ret != K_SUCCESS)
        printf("ERROR: sample_dual_sensor failed, ret=%d\n", ret);
    cleanup(&ctx);
    return ret == K_SUCCESS ? 0 : 1;
}
