/* Copyright (c) 2023, Canaan Bright Sight Co., Ltd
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

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <sys/mman.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/select.h>
#include <termios.h>
#include <time.h>

#include "k_module.h"
#include "k_type.h"
#include "k_vb_comm.h"
#include "k_video_comm.h"
#include "k_sys_comm.h"
#include "mpi_vb_api.h"
#include "mpi_vdec_api.h"
#include "mpi_vo_api.h"
#include "mpi_sys_api.h"
#include "k_vdec_comm.h"
//#include "vo_test_case.h"
#include "kd_display.h"

#define ENABLE_VDEC_DEBUG    1
#define BIND_VO_LAYER   K_VO_LAYER_VIDEO0

#ifdef ENABLE_VDEC_DEBUG
    #define vdec_debug  printf
#else
    #define vdec_debug(ARGS...)
#endif

#define MAX_WIDTH 1088
#define MAX_HEIGHT 1920
#define STREAM_BUF_SIZE MAX_WIDTH*MAX_HEIGHT
#define FRAME_BUF_SIZE MAX_WIDTH*MAX_HEIGHT*2
#define INPUT_BUF_CNT   4
#define OUTPUT_BUF_CNT  6

typedef struct
{
    k_u32 offset;
    k_u32 size;
    k_bool keyframe;
    k_bool has_param_set;
} vdec_au_entry_t;

typedef struct
{
    k_pixel_format chn_format;
    k_u32 file_size;
    k_s32 pool_id;
    pthread_t input_tid;
    pthread_t output_tid;
    FILE *input_file;
    k_u32 ch_id;
    char *dump_frame;
    k_u32 dump_frame_size;
    volatile k_bool done;
    k_payload_type type;
    k_vb_blk_handle vb_handle[INPUT_BUF_CNT];
    k_pixel_format pic_format;
    k_u32 act_width;
    k_u32 act_height;
    k_u32 input_pool_id;
    k_u32 output_pool_id;
    k_u32 dec_stream_frames;
    k_u64 latest_frame_pts;
    k_vdec_chn_attr chn_attr;
    vdec_au_entry_t *au_index;
    k_u32 au_count;
    k_u8 *param_sets;
    k_u32 param_sets_size;
    k_u32 cur_frame_idx;
} sample_vdec_conf_t;

static sample_vdec_conf_t g_vdec_conf[VDEC_MAX_CHN_NUMS];
static k_connector_type g_connector_type = LT9611_MIPI_4LAN_1920X1080_60FPS; /* lt9611_1080p60, run `list_connector` to see all supported types */
static k_bool g_display_initialized = K_FALSE;
static k_u32 g_display_hold_seconds = 0;
static k_u32 g_target_fps = 0;
static k_u32 g_speed_x = 1;
static k_bool g_paused = K_FALSE;
static k_bool g_seek_pending = K_FALSE;
static k_s64 g_seek_delta_frames = 0;
static k_bool g_seek_restart = K_FALSE;
static k_bool g_vdec_resetting = K_FALSE;
static pthread_mutex_t g_vdec_ctrl_mutex = PTHREAD_MUTEX_INITIALIZER;

static k_u64 vdec_ticks90k_to_us(k_u64 ticks)
{
    return (ticks / 90ULL) * 1000ULL + ((ticks % 90ULL) * 1000ULL) / 90ULL;
}

static k_u64 vdec_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (k_u64)ts.tv_sec * 1000000ULL + (k_u64)(ts.tv_nsec / 1000);
}

static void sample_vdec_bind_vo(k_u32 chn_id);
static void sample_vdec_unbind_vo(k_u32 chn_id);

static k_u32 annexb_start_code_len(const k_u8 *buf, k_u32 remain)
{
    if (remain >= 4 && buf[0] == 0 && buf[1] == 0 && buf[2] == 0 && buf[3] == 1)
        return 4;
    if (remain >= 3 && buf[0] == 0 && buf[1] == 0 && buf[2] == 1)
        return 3;
    return 0;
}

static k_bool is_param_nal(k_payload_type type, k_u8 header)
{
    if (type == K_PT_H264) {
        k_u8 n = header & 0x1f;
        return n == 7 || n == 8;
    }
    if (type == K_PT_H265) {
        k_u8 n = (header >> 1) & 0x3f;
        return n == 32 || n == 33 || n == 34;
    }
    return K_FALSE;
}

static k_bool is_vcl_nal(k_payload_type type, k_u8 header, k_bool *is_key)
{
    if (type == K_PT_H264) {
        k_u8 n = header & 0x1f;
        if (n >= 1 && n <= 5) {
            *is_key = (n == 5);
            return K_TRUE;
        }
    } else if (type == K_PT_H265) {
        k_u8 n = (header >> 1) & 0x3f;
        if (n <= 31) {
            *is_key = (n >= 16 && n <= 21);
            return K_TRUE;
        }
    }
    return K_FALSE;
}

static k_bool is_first_slice(k_payload_type type, const k_u8 *nal, k_u32 nal_len)
{
    if (type == K_PT_H264 && nal_len >= 2)
        return (nal[1] & 0x80) != 0; /* first_mb_in_slice == 0 (ue(0) starts with bit 1) */
    if (type == K_PT_H265 && nal_len >= 3)
        return (nal[2] & 0x80) != 0; /* first_slice_segment_in_pic_flag */
    return K_TRUE;
}

static void vdec_build_annexb_index(sample_vdec_conf_t *conf)
{
    if (conf->type != K_PT_H264 && conf->type != K_PT_H265)
        return;
    if (!conf->input_file || conf->file_size == 0 || conf->file_size > 64 * 1024 * 1024)
        return;

    k_u8 *buf = (k_u8 *)malloc(conf->file_size);
    if (!buf)
        return;
    fseek(conf->input_file, 0, SEEK_SET);
    size_t nread = fread(buf, 1, conf->file_size, conf->input_file);
    fseek(conf->input_file, 0, SEEK_SET);
    if (nread != conf->file_size) {
        free(buf);
        return;
    }

    k_u32 cap = 256;
    vdec_au_entry_t *entries = (vdec_au_entry_t *)malloc(cap * sizeof(*entries));
    if (!entries) {
        free(buf);
        return;
    }

    k_u32 count = 0;
    k_u32 pos = 0;
    k_u32 au_start = 0;
    k_bool au_open = K_FALSE;
    k_bool au_has_vcl = K_FALSE;
    k_bool au_key = K_FALSE;
    k_bool au_has_ps = K_FALSE;
    k_u32 ps_cap = 1024;
    k_u8 *ps_buf = (k_u8 *)malloc(ps_cap);
    k_u32 ps_len = 0;

    while (pos + 3 < conf->file_size) {
        k_u32 sc = annexb_start_code_len(buf + pos, conf->file_size - pos);
        if (!sc) {
            pos++;
            continue;
        }
        k_u32 nal_start = pos;
        k_u32 next = pos + sc;
        while (next + 3 < conf->file_size && !annexb_start_code_len(buf + next, conf->file_size - next))
            next++;
        if (next + 3 >= conf->file_size)
            next = conf->file_size;

        k_u32 nal_payload_off = nal_start + sc;
        k_u32 nal_payload_len = next > nal_payload_off ? next - nal_payload_off : 0;
        k_u8 header = nal_payload_len ? buf[nal_payload_off] : 0;
        k_bool is_ps = nal_payload_len && is_param_nal(conf->type, header);
        k_bool is_key = K_FALSE;
        k_bool is_vcl = nal_payload_len && is_vcl_nal(conf->type, header, &is_key);
        k_bool new_au = K_FALSE;

        if (!au_open) {
            au_open = K_TRUE;
            au_start = nal_start;
        } else if (au_has_vcl && (is_ps || (is_vcl && is_first_slice(conf->type, buf + nal_payload_off, nal_payload_len)))) {
            new_au = K_TRUE;
        }

        if (new_au) {
            if (count == cap) {
                cap *= 2;
                vdec_au_entry_t *grown = (vdec_au_entry_t *)realloc(entries, cap * sizeof(*entries));
                if (!grown)
                    break;
                entries = grown;
            }
            entries[count++] = (vdec_au_entry_t){
                .offset = au_start,
                .size = nal_start - au_start,
                .keyframe = au_key,
                .has_param_set = au_has_ps,
            };
            au_start = nal_start;
            au_has_vcl = K_FALSE;
            au_key = K_FALSE;
            au_has_ps = K_FALSE;
        }

        if (is_ps) {
            au_has_ps = K_TRUE;
            if (ps_buf && count == 0 && (next - nal_start) <= ps_cap - ps_len) {
                memcpy(ps_buf + ps_len, buf + nal_start, next - nal_start);
                ps_len += next - nal_start;
            }
        }
        if (is_vcl) {
            au_has_vcl = K_TRUE;
            if (is_key)
                au_key = K_TRUE;
        }
        pos = next;
    }

    if (au_open && au_has_vcl && conf->file_size > au_start) {
        if (count == cap) {
            cap += 1;
            vdec_au_entry_t *grown = (vdec_au_entry_t *)realloc(entries, cap * sizeof(*entries));
            if (grown)
                entries = grown;
        }
        if (count < cap) {
            entries[count++] = (vdec_au_entry_t){
                .offset = au_start,
                .size = conf->file_size - au_start,
                .keyframe = au_key,
                .has_param_set = au_has_ps,
            };
        }
    }

    free(buf);
    if (count > 0) {
        conf->au_index = entries;
        conf->au_count = count;
        conf->param_sets = ps_len ? ps_buf : NULL;
        conf->param_sets_size = ps_len;
        if (!ps_len)
            free(ps_buf);
        printf("vdec indexed %u Annex B frames (param_sets=%u bytes)\n", count, ps_len);
    } else {
        free(entries);
        free(ps_buf);
    }
}

static k_u32 vdec_find_seek_frame(const sample_vdec_conf_t *conf, k_u32 cur_idx, k_s64 delta_frames, k_bool restart)
{
    k_s64 target = restart ? 0 : (k_s64)cur_idx + delta_frames;
    if (target <= 0)
        return 0;
    if ((k_u64)target >= conf->au_count)
        target = (k_s64)conf->au_count - 1;

    if (delta_frames > 0 && !restart) {
        for (k_u32 i = (k_u32)target; i < conf->au_count; i++) {
            if (conf->au_index[i].keyframe)
                return i;
        }
    }
    for (k_s64 i = target; i >= 0; i--) {
        if (conf->au_index[i].keyframe)
            return (k_u32)i;
    }
    return 0;
}

static k_s32 vdec_reset_channel(sample_vdec_conf_t *conf)
{
    k_u32 ch = conf->ch_id;
    k_s32 ret;

    pthread_mutex_lock(&g_vdec_ctrl_mutex);
    g_vdec_resetting = K_TRUE;
    pthread_mutex_unlock(&g_vdec_ctrl_mutex);

    sample_vdec_unbind_vo(BIND_VO_LAYER);
    ret = kd_mpi_vdec_stop_chn(ch);
    if (ret == K_SUCCESS)
        ret = kd_mpi_vdec_destroy_chn(ch);
    if (ret == K_SUCCESS)
        ret = kd_mpi_vdec_create_chn(ch, &conf->chn_attr);
    if (ret == K_SUCCESS)
        ret = kd_mpi_vdec_start_chn(ch);
    if (ret == K_SUCCESS)
        sample_vdec_bind_vo(BIND_VO_LAYER);

    pthread_mutex_lock(&g_vdec_ctrl_mutex);
    g_vdec_resetting = K_FALSE;
    pthread_mutex_unlock(&g_vdec_ctrl_mutex);
    return ret;
}

static inline void CHECK_RET(k_s32 ret, const char *func, const int line)
{
    if (ret)
        printf("error ret %d, func %s line %d\n", ret, func, line);
}

static k_s32 sample_vb_init()
{
    k_s32 ret;
    k_vb_config config;

    memset(&config, 0, sizeof(config));
    config.max_pool_cnt = 10;

    ret = kd_mpi_vb_set_config(&config);

    vdec_debug("-----------vdec sample test------------------------\n");

    if (ret)
        vdec_debug("vb_set_config failed ret:%d\n", ret);

    ret = kd_mpi_vb_init();
    if (ret)
        vdec_debug("vb_init failed ret:%d\n", ret);

    return ret;
}

static k_s32 vb_create_pool(int ch)
{
    k_vb_pool_config pool_config;
    memset(&pool_config, 0, sizeof(pool_config));
    pool_config.blk_cnt = INPUT_BUF_CNT;
    pool_config.blk_size = STREAM_BUF_SIZE;
    pool_config.mode = VB_REMAP_MODE_NOCACHE;
    g_vdec_conf[ch].input_pool_id = kd_mpi_vb_create_pool(&pool_config);
    vdec_debug("input_pool_id %d\n", g_vdec_conf[ch].input_pool_id);

    memset(&pool_config, 0, sizeof(pool_config));
    pool_config.blk_cnt = OUTPUT_BUF_CNT;
    pool_config.blk_size = FRAME_BUF_SIZE;
    pool_config.mode = VB_REMAP_MODE_NOCACHE;
    g_vdec_conf[ch].output_pool_id = kd_mpi_vb_create_pool(&pool_config);
    vdec_debug("output_pool_id %d\n", g_vdec_conf[ch].output_pool_id);

    return 0;
}

static k_s32 vb_destory_pool(int ch)
{
    vdec_debug("destory_pool input %d \n", g_vdec_conf[ch].input_pool_id);
    kd_mpi_vb_destory_pool(g_vdec_conf[ch].input_pool_id);
    vdec_debug("destory_pool output %d \n", g_vdec_conf[ch].output_pool_id);
    kd_mpi_vb_destory_pool(g_vdec_conf[ch].output_pool_id);

    return 0;
}

static k_s32 sample_vb_exit(void)
{
    k_s32 ret;
    ret = kd_mpi_vb_exit();
    if (ret)
        vdec_debug("vb_exit failed ret:%d\n", ret);
    return ret;
}

static k_s32 vdec_send_eos(sample_vdec_conf_t *vdec_conf, int poolid, k_u32 blk_size, k_u64 pts)
{
    for (int retry = 0; retry < 200 && !vdec_conf->done; retry++)
    {
        k_vb_blk_handle handle = kd_mpi_vb_get_block(poolid, blk_size, NULL);
        if (handle == VB_INVALID_HANDLE)
        {
            usleep(10000);
            continue;
        }

        k_u64 phys_addr = kd_mpi_vb_handle_to_phyaddr(handle);
        if (phys_addr == 0)
        {
            kd_mpi_vb_release_block(handle);
            return K_FAILED;
        }

        k_vdec_stream stream;
        memset(&stream, 0, sizeof(stream));
        stream.phy_addr = phys_addr;
        stream.len = 0;
        stream.pts = pts;
        stream.end_of_stream = K_TRUE;

        k_s32 ret = kd_mpi_vdec_send_stream(vdec_conf->ch_id, &stream, 500);
        kd_mpi_vb_release_block(handle);
        if (ret == K_SUCCESS)
            return K_SUCCESS;
        if (vdec_conf->done)
            return K_FAILED;
        usleep(10000);
    }
    return K_FAILED;
}

static void *input_thread(void *arg)
{
    sample_vdec_conf_t *vdec_conf;
    k_vdec_stream stream;
    k_vb_blk_handle handle;
    k_s32 pool_id = 0;
    k_u64 phys_addr = 0;
    k_u8 *virt_addr;
    k_u32 blk_size, stream_len;
    k_u32 file_size;
    int i = 0;
    k_s32 ret;

    vdec_conf = (sample_vdec_conf_t *)arg;

    file_size = 0;
    blk_size = STREAM_BUF_SIZE;

    int poolid = vdec_conf->input_pool_id;
    vdec_debug("%s>poolid:%d \n", __func__, poolid);

    if (vdec_conf->au_index && vdec_conf->au_count > 0)
    {
        k_u32 pts_fps = g_target_fps > 0 ? g_target_fps : 30;
        k_u32 frame_idx = 0;
        k_u32 sent_frames = 0;
        k_bool eos_sent = K_FALSE;
        k_bool fatal_error = K_FALSE;
        k_bool need_param_prefix = K_FALSE;
        k_u64 pace_base_us = vdec_now_us();
        k_u32 pace_base_frame = 0;
        k_u32 local_speed = g_speed_x;

        while (!vdec_conf->done && frame_idx < vdec_conf->au_count)
        {
            pthread_mutex_lock(&g_vdec_ctrl_mutex);
            k_bool do_seek = g_seek_pending;
            k_s64 delta_frames = g_seek_delta_frames;
            k_bool restart = g_seek_restart;
            k_bool paused = g_paused;
            k_u32 speed_x = g_speed_x;
            g_seek_pending = K_FALSE;
            g_seek_delta_frames = 0;
            g_seek_restart = K_FALSE;
            pthread_mutex_unlock(&g_vdec_ctrl_mutex);

            if (do_seek) {
                k_u32 target = vdec_find_seek_frame(vdec_conf, frame_idx, delta_frames, restart);
                if (vdec_reset_channel(vdec_conf) != K_SUCCESS) {
                    printf("vdec_reset_channel failed on seek\n");
                    fatal_error = K_TRUE;
                    break;
                }
                frame_idx = target;
                sent_frames = 0;
                need_param_prefix = !vdec_conf->au_index[frame_idx].has_param_set &&
                                    vdec_conf->param_sets != NULL;
                pace_base_us = vdec_now_us();
                pace_base_frame = frame_idx;
                local_speed = speed_x;
                printf("[vdec] seek -> frame %u/%u (pts=%llu ms, speed=%ux)\n",
                       frame_idx, vdec_conf->au_count,
                       (unsigned long long)((k_u64)frame_idx * 1000ULL / pts_fps), speed_x);
                continue;
            }

            if (paused) {
                usleep(20000);
                pace_base_us = vdec_now_us();
                pace_base_frame = frame_idx;
                continue;
            }

            if (speed_x != local_speed) {
                local_speed = speed_x;
                pace_base_us = vdec_now_us();
                pace_base_frame = frame_idx;
            }

            if (g_target_fps > 0) {
                k_u64 due_us = pace_base_us +
                    (k_u64)(frame_idx - pace_base_frame) * 1000000ULL / ((k_u64)g_target_fps * local_speed);
                k_u64 now = vdec_now_us();
                if (due_us > now) {
                    k_u64 wait = due_us - now;
                    usleep(wait > 20000 ? 20000 : (useconds_t)wait);
                    continue;
                }
            }

            const vdec_au_entry_t *au = &vdec_conf->au_index[frame_idx];
            k_u32 prefix = need_param_prefix ? vdec_conf->param_sets_size : 0;
            k_u32 total_len = prefix + au->size;
            if (total_len > blk_size) {
                printf("vdec frame %u size %u exceeds stream buffer %u, skipping\n",
                       frame_idx, total_len, blk_size);
                frame_idx++;
                continue;
            }

            memset(&stream, 0, sizeof(k_vdec_stream));
            handle = kd_mpi_vb_get_block(poolid, blk_size, NULL);
            if (handle == VB_INVALID_HANDLE) {
                usleep(10000);
                continue;
            }

            phys_addr = kd_mpi_vb_handle_to_phyaddr(handle);
            if (phys_addr == 0) {
                kd_mpi_vb_release_block(handle);
                fatal_error = K_TRUE;
                break;
            }

            virt_addr = (k_u8 *)kd_mpi_sys_mmap_cached(phys_addr, blk_size);
            if (virt_addr == NULL) {
                kd_mpi_vb_release_block(handle);
                fatal_error = K_TRUE;
                break;
            }

            if (prefix)
                memcpy(virt_addr, vdec_conf->param_sets, prefix);
            if (fseek(vdec_conf->input_file, au->offset, SEEK_SET) != 0 ||
                fread(virt_addr + prefix, 1, au->size, vdec_conf->input_file) != au->size) {
                printf("vdec frame %u read failed\n", frame_idx);
                kd_mpi_sys_munmap((void *)virt_addr, blk_size);
                kd_mpi_vb_release_block(handle);
                fatal_error = K_TRUE;
                break;
            }
            stream_len = prefix + au->size;

            ret = kd_mpi_sys_mmz_flush_cache(phys_addr, virt_addr, stream_len);
            CHECK_RET(ret, __func__, __LINE__);

            stream.phy_addr = phys_addr;
            stream.len = stream_len;
            stream.pts = (k_u64)frame_idx * 1000ULL / pts_fps;
            stream.end_of_stream = (frame_idx + 1 >= vdec_conf->au_count) ? K_TRUE : K_FALSE;

            ret = kd_mpi_vdec_send_stream(vdec_conf->ch_id, &stream, 500);
            kd_mpi_sys_munmap((void *)virt_addr, blk_size);
            kd_mpi_vb_release_block(handle);
            if (ret != K_SUCCESS) {
                if (vdec_conf->done)
                    break;
                usleep(10000);
                continue;
            }

            need_param_prefix = K_FALSE;
            if (stream.end_of_stream)
                eos_sent = K_TRUE;
            sent_frames++;
            vdec_conf->cur_frame_idx = frame_idx;
            frame_idx++;
        }

        if (!vdec_conf->done && !eos_sent) {
            if (fatal_error) {
                printf("vdec input error, stopping playback\n");
                vdec_conf->done = K_TRUE;
            } else if (sent_frames == 0) {
                printf("vdec no decodable frames sent, stopping playback\n");
                vdec_conf->done = K_TRUE;
            } else {
                k_u64 eos_pts = (k_u64)frame_idx * 1000ULL / pts_fps;
                if (vdec_send_eos(vdec_conf, poolid, blk_size, eos_pts) != K_SUCCESS) {
                    printf("vdec failed to submit EOS, stopping playback\n");
                    vdec_conf->done = K_TRUE;
                }
            }
        }
        return arg;
    }

    k_bool eos_sent = K_FALSE;
    while (!vdec_conf->done && file_size < vdec_conf->file_size)
    {
        memset(&stream, 0, sizeof(k_vdec_stream));
        handle = kd_mpi_vb_get_block(poolid, blk_size, NULL);

        if (handle == VB_INVALID_HANDLE)
        {
            //vdec_debug("%s>no vb\n", __func__);
            usleep(30000);
            continue;
        }

        pool_id = kd_mpi_vb_handle_to_pool_id(handle);
        if (pool_id == VB_INVALID_POOLID)
        {
            vdec_debug("%s get pool id error\n", __func__);
            kd_mpi_vb_release_block(handle);
            break;
        }
        if(i >= INPUT_BUF_CNT)
            i = 0;
        vdec_conf->pool_id = pool_id;
        vdec_conf->vb_handle[i] = handle;

        phys_addr = kd_mpi_vb_handle_to_phyaddr(handle);
        if (phys_addr == 0)
        {
            vdec_debug("%s get phys addr error\n", __func__);
            kd_mpi_vb_release_block(handle);
            break;
        }

        vdec_debug("%s>ch %d, vb_handle 0x%x, pool_id %d, blk_size %d\n", __func__,
                   vdec_conf->ch_id, vdec_conf->vb_handle[i], pool_id, blk_size);

        virt_addr = (k_u8 *)kd_mpi_sys_mmap_cached(phys_addr, blk_size);

        if (virt_addr == NULL)
        {
            vdec_debug("%s mmap error\n", __func__);
            kd_mpi_vb_release_block(handle);
            break;
        }

        if (file_size + blk_size >= vdec_conf->file_size)
        {
            fread(virt_addr, 1, (vdec_conf->file_size - file_size), vdec_conf->input_file);
            stream_len = vdec_conf->file_size - file_size;
            stream.end_of_stream = K_TRUE;
        }
        else
        {
            fread(virt_addr, 1, blk_size, vdec_conf->input_file);
            stream_len = blk_size;
        }

        ret = kd_mpi_sys_mmz_flush_cache(phys_addr, virt_addr, stream_len);
        CHECK_RET(ret, __func__, __LINE__);

        file_size += stream_len;

        stream.phy_addr = phys_addr;
        stream.len = stream_len;

        vdec_debug("ch %d send stream: phys_addr 0x%lx, len %d\n", vdec_conf->ch_id, stream.phy_addr, stream.len);
        ret = kd_mpi_vdec_send_stream(vdec_conf->ch_id, &stream, 500);
        CHECK_RET(ret, __func__, __LINE__);
        if (ret == K_SUCCESS && stream.end_of_stream)
            eos_sent = K_TRUE;

        ret = kd_mpi_sys_munmap((void *)virt_addr, blk_size);
        CHECK_RET(ret, __func__, __LINE__);

        ret = kd_mpi_vb_release_block(handle);
        CHECK_RET(ret, __func__, __LINE__);

        i++;
    }

    if (!vdec_conf->done && !eos_sent)
    {
        printf("vdec input ended without EOS, stopping playback\n");
        vdec_conf->done = K_TRUE;
    }

    return arg;
}

static k_s32 sample_vo_init(k_u32 width, k_u32 height, k_gdma_rotation_e rotate, k_u8 rot_buf_nr)
{
    k_s32 ret;

    ret = kd_display_init(g_connector_type, 0, 0, rotate);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_display_init failed, ret=%d\n", ret);
        return ret;
    }
    g_display_initialized = K_TRUE;

    printf("%s>vo init width %d height %d\n", __func__, width, height);

    ret = kd_display_layer_configure_ex(BIND_VO_LAYER, PIXEL_FORMAT_YUV_SEMIPLANAR_420,
                                        width, height, 0, 0, 0xff, rotate, rot_buf_nr, 0);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_display_layer_configure failed, ret=%d\n", ret);
        kd_display_deinit();
        g_display_initialized = K_FALSE;
        return ret;
    }

    ret = kd_display_layer_enable(BIND_VO_LAYER);
    if (ret != K_SUCCESS) {
        printf("ERROR: kd_display_layer_enable failed, ret=%d\n", ret);
        kd_display_deinit();
        g_display_initialized = K_FALSE;
        return ret;
    }

    printf("enable vo layer:%d\n", BIND_VO_LAYER);
    return 0;
}

static void *output_thread(void *arg)
{
    sample_vdec_conf_t *vdec_conf;
    k_s32 ret;

    vdec_conf = (sample_vdec_conf_t *)arg;
    int first = 0;

    while (!vdec_conf->done)
    {
        k_vdec_chn_status status;

        pthread_mutex_lock(&g_vdec_ctrl_mutex);
        k_bool resetting = g_vdec_resetting;
        pthread_mutex_unlock(&g_vdec_ctrl_mutex);
        if (resetting) {
            usleep(10000);
            continue;
        }

        ret = kd_mpi_vdec_query_status(vdec_conf->ch_id, &status);
        if (ret != K_SUCCESS) {
            usleep(10000);
            continue;
        }
        vdec_conf->latest_frame_pts = vdec_ticks90k_to_us(status.latest_frame_pts);

        if (status.end_of_stream)
        {
            vdec_debug("%s>ch %d, receive eos (frames=%u latest_frame_pts_us=%llu)\n",
                       __func__, vdec_conf->ch_id, status.dec_stream_frames,
                       (unsigned long long)vdec_conf->latest_frame_pts);
            vdec_conf->dec_stream_frames = status.dec_stream_frames;
            break;
        }
        else if (status.width != vdec_conf->act_width && first == 0)
        {
            int width;
            int height;
            int ratation_90;

            vdec_conf->act_width = status.width;
            vdec_conf->act_height = status.height;
            printf("status.width:%d status.height:%d \n",status.width, status.height);


            if(status.width > 1080 && g_connector_type == HX8377_V2_MIPI_4LAN_1080X1920_30FPS)
            {
                width = status.height;//1080;
                height = status.width;//1920;
                ratation_90 = 1;
            }
            else if (g_connector_type == ST7701_V1_MIPI_2LAN_480X800_30FPS)
            {
                width = status.width;
                height = status.height;
                ratation_90 = 1;
            }
            else if (g_connector_type == LT9611_MIPI_4LAN_1920X1080_30FPS)
            {
                width = status.width ;
                height = status.height;
                ratation_90 = 0;
            }
            else
            {
                width = status.width ;
                height = status.height;
                ratation_90 = 0;
            }
            //Note: config.w/config.h CAN NOT be set larger than the physical width/height for your screen.
            ret = sample_vo_init(width, height,
                                 ratation_90 ? GDMA_ROTATE_DEGREE_90 : GDMA_ROTATE_DEGREE_0,
                                 ratation_90 ? 2 : 0);
            if (ret != K_SUCCESS) {
                printf("sample_vo_init failed, ret=%d\n", ret);
                vdec_conf->done = K_TRUE;
                return arg;
            }

            first = 1;
        }
        else
            usleep(10000);

    }

    vdec_conf->done = K_TRUE;

    return arg;
}

static void sample_vdec_bind_vo(k_u32 chn_id)
{
    k_mpp_chn vdec_mpp_chn;
    k_mpp_chn vo_mpp_chn;
    k_s32 ret;

    vdec_mpp_chn.mod_id = K_ID_VDEC;
    vdec_mpp_chn.dev_id = 0;
    vdec_mpp_chn.chn_id = 0;
    vo_mpp_chn.mod_id = K_ID_VO;
    vo_mpp_chn.dev_id = 0;
    vo_mpp_chn.chn_id = chn_id;
    ret = kd_mpi_sys_bind(&vdec_mpp_chn, &vo_mpp_chn);
    if (ret)
    {
        printf("kd_mpi_sys_bind failed:0x%x\n", ret);
    }

    return;
}

static void sample_vdec_unbind_vo(k_u32 chn_id)
{
    k_mpp_chn vdec_mpp_chn;
    k_mpp_chn vo_mpp_chn;

    vdec_mpp_chn.mod_id = K_ID_VDEC;
    vdec_mpp_chn.dev_id = 0;
    vdec_mpp_chn.chn_id = 0;
    vo_mpp_chn.mod_id = K_ID_VO;
    vo_mpp_chn.dev_id = 0;
    vo_mpp_chn.chn_id = chn_id;
    kd_mpi_sys_unbind(&vdec_mpp_chn, &vo_mpp_chn);

    return;
}

static void show_help()
{
    printf("Usage: ./sample_vdec.elf -i test.265 -type %u [-hold seconds] [-fps 30] [-speed 1|2|4]\n", LT9611_MIPI_4LAN_1920X1080_60FPS);
    printf("-i: input file name\n");
    printf("-type: vo connector type, run `list_connector` to see the supported types, default: %u (lt9611_1080p60)\n", LT9611_MIPI_4LAN_1920X1080_60FPS);
    printf("-hold: keep the final frame displayed after EOS (0-60 seconds, default: 0)\n");
    printf("-fps: frame-paced playback rate (1-120, default: 0 un-paced)\n");
    printf("-speed: fast-forward multiplier (1, 2, or 4; implies -fps 30 if -fps not set)\n");
    printf("Interactive keys (H.264/H.265): f(+5s) b(-5s) r(restart) 1/2/4(speed) p(pause) g(progress) q(quit)\n");
}

int main(int argc, char *argv[])
{
    int ch = 0;
    k_vdec_chn_attr attr;
    k_payload_type type = K_PT_BUTT;
    int j;
    int i;
    FILE *input_file = NULL;
    k_s32 ret;

    if (argc <= 1){
        show_help();
        return -1;
    }

    memset(g_vdec_conf, 0, sizeof(sample_vdec_conf_t)*VDEC_MAX_CHN_NUMS);

    for (i = 1; i < argc; i += 2)
    {
        if (strcmp(argv[i], "-help") == 0)
        {
            show_help();
            return -1;
        }

        if (i + 1 >= argc)
        {
            vdec_debug("Error: missing value for %s\n", argv[i]);
            return -1;
        }

        if (strcmp(argv[i], "-i") == 0)
        {
            char *ptr = strrchr(argv[i + 1], '.');

            vdec_debug("infilename: %s\n", argv[i + 1]);
            if (!ptr)
            {
                vdec_debug("Error: input filename has no extension\n");
                return -1;
            }
            if ((input_file = fopen(argv[i + 1], "rb")) == NULL)
            {
                vdec_debug("Cannot open input file!!!\n");
                return -1;
            }
            if (strcmp(ptr, ".h264") == 0 || strcmp(ptr, ".264") == 0)
            {
                type = K_PT_H264;
                vdec_debug("file type is H264\n");
            }
            else if (strcmp(ptr, ".jpeg") == 0 || strcmp(ptr, ".mjpeg") == 0 || strcmp(ptr, ".jpg") == 0)
            {
                type = K_PT_JPEG;
                vdec_debug("file type is JPEG\n");
            }
            else if (strcmp(ptr, ".h265") == 0 || strcmp(ptr, ".hevc") == 0 || strcmp(ptr, ".265") == 0)
            {
                type = K_PT_H265;
                vdec_debug("file type is H265\n");
            }
            else
            {
                vdec_debug("Error input type\n");
                return -1;
            }
        }
        else if (strcmp(argv[i], "-type") == 0) {
            g_connector_type = (k_connector_type)atoi(argv[i + 1]);
            printf("g_connector_type = %d...\n", g_connector_type);
        }
        else if (strcmp(argv[i], "-hold") == 0) {
            char *end;
            long hold_seconds = strtol(argv[i + 1], &end, 10);
            if (argv[i + 1][0] == '\0' || *end != '\0' || hold_seconds < 0 || hold_seconds > 60) {
                vdec_debug("Error: -hold must be between 0 and 60 seconds\n");
                return -1;
            }
            g_display_hold_seconds = (k_u32)hold_seconds;
        }
        else if (strcmp(argv[i], "-fps") == 0) {
            int fps = atoi(argv[i + 1]);
            if (fps < 0 || fps > 120) {
                vdec_debug("Error: -fps must be between 0 and 120\n");
                return -1;
            }
            g_target_fps = (k_u32)fps;
        }
        else if (strcmp(argv[i], "-speed") == 0) {
            int speed = atoi(argv[i + 1]);
            if (speed != 1 && speed != 2 && speed != 4) {
                vdec_debug("Error: -speed must be 1, 2, or 4\n");
                return -1;
            }
            g_speed_x = (k_u32)speed;
            if (g_target_fps == 0 && g_speed_x > 1)
                g_target_fps = 30;
        }
        else
        {
            vdec_debug("Error :Invalid arguments %s\n", argv[i]);
            return -1;
        }
    }

    if (sample_vb_init())
    {
        return -1;
    }

    vb_create_pool(ch);

    g_vdec_conf[ch].ch_id = ch;

    for (j = 0; j < INPUT_BUF_CNT; j++)
    {
        g_vdec_conf[ch].vb_handle[j] = VB_INVALID_HANDLE;
    }

    g_vdec_conf[ch].input_file = input_file;
    if (g_vdec_conf[ch].input_file)
    {
        fseek(g_vdec_conf[ch].input_file, 0L, SEEK_END);
        g_vdec_conf[ch].file_size = ftell(g_vdec_conf[ch].input_file);
        fseek(g_vdec_conf[ch].input_file, 0, SEEK_SET);
    }
    else
        g_vdec_conf[ch].file_size = 0;

    vdec_debug("input file size %d\n", g_vdec_conf[ch].file_size);

    //attach pool vb
    kd_mpi_vdec_attach_vb_pool(ch,g_vdec_conf[ch].output_pool_id);

    attr.pic_width = MAX_WIDTH;
    attr.pic_height = MAX_HEIGHT;
    attr.stream_buf_size = STREAM_BUF_SIZE;
    attr.type = type;
    g_vdec_conf[ch].type = type;
    g_vdec_conf[ch].chn_attr = attr;
    vdec_build_annexb_index(&g_vdec_conf[ch]);
    ret = kd_mpi_vdec_create_chn(ch, &attr);
    CHECK_RET(ret, __func__, __LINE__);

    ret = kd_mpi_vdec_start_chn(ch);
    CHECK_RET(ret, __func__, __LINE__);

    sample_vdec_bind_vo(BIND_VO_LAYER);

    pthread_create(&g_vdec_conf[ch].input_tid, NULL, input_thread, &g_vdec_conf[ch]);
    pthread_create(&g_vdec_conf[ch].output_tid, NULL, output_thread, &g_vdec_conf[ch]);

    struct termios old_tty;
    k_bool tty_raw = K_FALSE;
    if (tcgetattr(STDIN_FILENO, &old_tty) == 0) {
        struct termios raw_tty = old_tty;
        raw_tty.c_lflag &= (tcflag_t)~(ICANON | ECHO);
        raw_tty.c_cc[VMIN] = 1;
        raw_tty.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_tty) == 0)
            tty_raw = K_TRUE;
    }

    if (g_vdec_conf[ch].au_index) {
        printf("Controls: f(+5s) b(-5s) r(restart) 1/2/4(speed) p(pause) g(progress) q(quit)\n");
        fflush(stdout);
    }

    while (1)
    {
        if (g_vdec_conf[ch].done == K_TRUE)
        {
            k_u32 hold_seconds = g_display_hold_seconds;

            if (g_vdec_conf[ch].dec_stream_frames == 1 && type == K_PT_JPEG)
            {
                if (hold_seconds < 3)
                    hold_seconds = 3;
                vdec_debug("one jpeg picture\n");
            }

            if (g_display_initialized && hold_seconds > 0)
            {
                printf("holding final frame for %u seconds\n", hold_seconds);
                sleep(hold_seconds);
            }

            pthread_join(g_vdec_conf[ch].input_tid, NULL);
            pthread_join(g_vdec_conf[ch].output_tid, NULL);

            sample_vdec_unbind_vo(BIND_VO_LAYER);

            kd_display_layer_disable(BIND_VO_LAYER);
            printf("disenable vo layer:%d\n", BIND_VO_LAYER);

            ret = kd_mpi_vdec_stop_chn(ch);
            CHECK_RET(ret, __func__, __LINE__);

            ret = kd_mpi_vdec_destroy_chn(ch);
            CHECK_RET(ret, __func__, __LINE__);

            ret = kd_mpi_vdec_detach_vb_pool(ch);
            CHECK_RET(ret, __func__, __LINE__);

            fclose(g_vdec_conf[ch].input_file);
            free(g_vdec_conf[ch].au_index);
            free(g_vdec_conf[ch].param_sets);
            vb_destory_pool(ch);
            vdec_debug("kill ch %d thread done!\n", ch);
            break;
        }
        else
        {
            fd_set rfds;
            struct timeval tv = { .tv_sec = 0, .tv_usec = 50000 };
            FD_ZERO(&rfds);
            FD_SET(STDIN_FILENO, &rfds);
            if (select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv) > 0 && FD_ISSET(STDIN_FILENO, &rfds)) {
                char key = 0;
                if (read(STDIN_FILENO, &key, 1) == 1) {
                    k_u32 step_frames = (g_target_fps > 0 ? g_target_fps : 30) * 5;
                    pthread_mutex_lock(&g_vdec_ctrl_mutex);
                    switch (key) {
                    case 'f':
                    case ']':
                        if (g_vdec_conf[ch].au_index) {
                            g_seek_delta_frames = (k_s64)step_frames;
                            g_seek_pending = K_TRUE;
                        }
                        break;
                    case 'b':
                    case '[':
                        if (g_vdec_conf[ch].au_index) {
                            g_seek_delta_frames = -(k_s64)step_frames;
                            g_seek_pending = K_TRUE;
                        }
                        break;
                    case 'r':
                        if (g_vdec_conf[ch].au_index) {
                            g_seek_restart = K_TRUE;
                            g_seek_pending = K_TRUE;
                        }
                        break;
                    case '1':
                    case '2':
                    case '4':
                        g_speed_x = (k_u32)(key - '0');
                        if (g_target_fps == 0 && g_speed_x > 1)
                            g_target_fps = 30;
                        printf("[vdec] speed -> %ux (fps=%u)\n", g_speed_x, g_target_fps);
                        fflush(stdout);
                        break;
                    case 'p':
                    case ' ':
                        g_paused = !g_paused;
                        printf("[vdec] %s\n", g_paused ? "paused" : "resumed");
                        fflush(stdout);
                        break;
                    case 'g':
                        printf("[vdec] frame=%u/%u latest_frame_pts_us=%llu speed=%ux\n",
                               g_vdec_conf[ch].cur_frame_idx, g_vdec_conf[ch].au_count,
                               (unsigned long long)g_vdec_conf[ch].latest_frame_pts, g_speed_x);
                        fflush(stdout);
                        break;
                    case 'q':
                    case 'Q':
                        g_vdec_conf[ch].done = K_TRUE;
                        break;
                    default:
                        break;
                    }
                    pthread_mutex_unlock(&g_vdec_ctrl_mutex);
                }
            }
        }
    }

    if (tty_raw)
        tcsetattr(STDIN_FILENO, TCSANOW, &old_tty);

    ret = kd_mpi_vdec_close_fd();
    CHECK_RET(ret, __func__, __LINE__);

    if (g_display_initialized) {
        ret = kd_display_deinit();
        CHECK_RET(ret, __func__, __LINE__);
        g_display_initialized = K_FALSE;
    }

    sample_vb_exit();

    vdec_debug("sample decode done!\n");

    return 0;
}
