#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <pthread.h>
#include <stdlib.h>
#include <getopt.h>
#include <signal.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>

#include "kplayer.h"
#include "player_res.h"
#include "k_type.h"
#include "mp4_format.h"
#include "mpi_ao_api.h"

typedef struct TAG_PLAYER_VIDEO_INFO
{
    k_u32 track_id;
    k_payload_type type;
    k_u32 width;
    k_u32 height;

} PLAYER_VIDEO_INFO;

typedef struct TAG_PLAYER_AUDIO_INFO
{
    k_u32 track_id;
    k_payload_type type;
    k_u32 samplerate;
    k_u32 channel_num;
} PLAYER_AUDIO_INFO;
#define INVALID_STREAM_TRACK -1

static K_PLAYER_EVENT_FN g_pfnCallback = NULL;
static void *g_data_context = NULL;
static void *g_mp4_demuxer_handle = NULL;
static void *g_audio_demuxer_handle;
static k_char g_mp4_filename[256];
static PLAYER_VIDEO_INFO g_player_video_info;
static PLAYER_AUDIO_INFO g_player_audio_info;
static k_s32 g_video_track = INVALID_STREAM_TRACK;
static k_s32 g_audio_track = INVALID_STREAM_TRACK;
static k_bool g_play_start = K_FALSE;
static k_bool g_play_abort = K_FALSE;
static k_bool g_play_pause = K_FALSE;
static pthread_t g_play_tid = 0;
static pthread_t g_present_tid;
static pthread_t g_audio_tid;
typedef enum {
    VIDEO_EOS_NONE = 0,
    VIDEO_EOS_SUBMITTED = 1,
    VIDEO_EOS_FAILED = 2,
} video_eos_state_e;

static k_s32 g_video_eos_state = VIDEO_EOS_NONE;
static k_bool g_video_drained;
static K_PLAYER_PROGRESS_INFO g_progress_info;
static int g_connector_type = 0;

static pthread_mutex_t g_ctrl_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ctrl_cond = PTHREAD_COND_INITIALIZER;
static k_bool g_seek_pending = K_FALSE;
static k_bool g_seek_active = K_FALSE;
static k_u64 g_seek_target_ms = 0;
static k_u64 g_seek_floor_us = 0;
static k_u32 g_seek_gen = 0;
static k_u32 g_speed_x = 1;
static k_bool g_audio_parked = K_TRUE;
static k_bool g_present_parked = K_TRUE;
static k_bool g_audio_done = K_FALSE;
static k_bool g_play_finishing = K_FALSE;

static k_payload_type _get_payload_type(k_mp4_codec_id_e codec_id)
{
    if (codec_id == K_MP4_CODEC_ID_H264)
    {
        return K_PT_H264;
    }
    else if (codec_id == K_MP4_CODEC_ID_H265)
    {
        return K_PT_H265;
    }
    else if (codec_id == K_MP4_CODEC_ID_G711A)
    {
        return K_PT_G711A;
    }
    else if (codec_id == K_MP4_CODEC_ID_G711U)
    {
        return K_PT_G711U;
    }

    return K_PT_BUTT;
}

static k_s32 _init_mp4_demuxer(const k_char *filePath)
{
    memset(&g_player_video_info, 0, sizeof(g_player_video_info));
    memset(&g_player_audio_info, 0, sizeof(g_player_audio_info));
    g_video_track = INVALID_STREAM_TRACK;
    g_audio_track = INVALID_STREAM_TRACK;

    k_mp4_config_s mp4_config;
    memset(&mp4_config, 0, sizeof(mp4_config));
    mp4_config.config_type = K_MP4_CONFIG_DEMUXER;
    if (filePath == NULL || strlen(filePath) >= sizeof(mp4_config.demuxer_config.file_name))
    {
        printf("mp4 file path invalid or too long.\n");
        return -1;
    }
    snprintf(mp4_config.demuxer_config.file_name, sizeof(mp4_config.demuxer_config.file_name), "%s", filePath);

    k_s32 ret = kd_mp4_create(&g_mp4_demuxer_handle, &mp4_config);
    if (ret < 0)
    {
        printf("mp4 muxer create failed.\n");
        return -1;
    }

    k_mp4_file_info_s file_info;
    memset(&file_info, 0, sizeof(file_info));
    ret = kd_mp4_get_file_info(g_mp4_demuxer_handle, &file_info);
    if (ret < 0)
    {
        printf("k_mp4_get_file_info: get file info failed.\n");
        kd_mp4_destroy(g_mp4_demuxer_handle);
        return -1;
    }
    //printf("k_mp4_get_file_info duration:%d,track count:%d\n",file_info.duration ,file_info.track_num);
    g_progress_info.total_time = file_info.duration / 1000; /* us -> ms, disp_play()/vdec expect ms */

    for (int i = 0; i < file_info.track_num; i++)
    {
        k_mp4_track_info_s track_info;
        memset(&track_info, 0, sizeof(track_info));
        ret = kd_mp4_get_track_by_index(g_mp4_demuxer_handle, i, &track_info);
        if (ret < 0)
        {
            printf("k_mp4_get_track_by_index: get track: %d info failed.\n", i);
            kd_mp4_destroy(g_mp4_demuxer_handle);
            return -1;
        }

        if (track_info.track_type == K_MP4_STREAM_VIDEO)
        {
            g_player_video_info.track_id = track_info.video_info.track_id;
            g_player_video_info.width = track_info.video_info.width;
            g_player_video_info.height = track_info.video_info.height;
            g_player_video_info.type = _get_payload_type(track_info.video_info.codec_id);
            g_video_track = track_info.video_info.track_id;

            printf("video track info:type:%d,track_id:%d,width:%d,height:%d\n",
                   g_player_video_info.type, track_info.video_info.track_id,
                   track_info.video_info.width, track_info.video_info.height);
        }
        else if (track_info.track_type == K_MP4_STREAM_AUDIO)
        {
            g_player_audio_info.track_id = track_info.audio_info.track_id;
            g_player_audio_info.type = _get_payload_type(track_info.audio_info.codec_id);
            g_player_audio_info.samplerate = track_info.audio_info.sample_rate;
            g_player_audio_info.channel_num = track_info.audio_info.channels;

            if (g_player_audio_info.type != K_PT_G711A && g_player_audio_info.type != K_PT_G711U)
            {
                continue;
            }
            g_audio_track = track_info.audio_info.track_id;

            printf("audio track info:type:%d,track_id:%d,samplerate:%d,channels:%d\n",
                   g_player_audio_info.type, track_info.audio_info.track_id,
                   track_info.audio_info.sample_rate, track_info.audio_info.channels);
        }
    }

    return 0;
}
k_s32 kd_player_init(k_bool init_vo)
{
    sys_init(init_vo);
    return K_SUCCESS;
}

k_s32 kd_player_deinit(k_bool deinit_vo)
{
    sys_deinit(deinit_vo);

    return K_SUCCESS;
}

void kd_player_set_connector_type(int connector_type)
{
    g_connector_type = connector_type;
}

k_s32 kd_player_setdatasource(const k_char *filePath)
{
    k_s32 ret;
    k_bool avsync;

    memset(g_mp4_filename, 0, sizeof(g_mp4_filename));
    if (filePath == NULL || strlen(filePath) >= sizeof(g_mp4_filename))
    {
        printf("mp4 file path invalid or too long.\n");
        return K_FAILED;
    }
    snprintf(g_mp4_filename, sizeof(g_mp4_filename), "%s", filePath);

    ret = _init_mp4_demuxer(g_mp4_filename);
    if (ret != K_SUCCESS)
    {
        printf("_init_mp4_demuxer failed\n");
        return K_FAILED;
    }
    avsync = g_video_track != INVALID_STREAM_TRACK;

    if (g_video_track != INVALID_STREAM_TRACK)
    {
        ret = disp_open_mode(g_player_video_info.type,g_player_video_info.width,
                             g_player_video_info.height,g_connector_type,K_FALSE);
        if (ret != K_SUCCESS)
        {
            printf("disp_open failed\n");
            kd_mp4_destroy(g_mp4_demuxer_handle);
            g_mp4_demuxer_handle = NULL;
            return K_FAILED;
        }
    }

    if (g_audio_track != INVALID_STREAM_TRACK)
    {
        ret = ao_open(g_player_audio_info.samplerate, g_player_audio_info.channel_num, g_player_audio_info.type, avsync);
        if (ret != K_SUCCESS)
        {
            printf("ao_open failed\n");
            if (g_video_track != INVALID_STREAM_TRACK)
            {
                disp_close();
            }
            kd_mp4_destroy(g_mp4_demuxer_handle);
            g_mp4_demuxer_handle = NULL;
            return K_FAILED;
        }
    }

    return K_SUCCESS;
}

static k_u64 now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (k_u64)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static k_bool player_running(void)
{
    return __atomic_load_n(&g_play_start, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(&g_play_abort, __ATOMIC_ACQUIRE);
}

static k_bool player_paused(void)
{
    return __atomic_load_n(&g_play_pause, __ATOMIC_ACQUIRE);
}

static k_bool is_audio_packet(const k_mp4_frame_data_s *frame)
{
    return frame->codec_id == K_MP4_CODEC_ID_G711A ||
           frame->codec_id == K_MP4_CODEC_ID_G711U;
}

static k_bool _disp_abort_now(void)
{
    if (!player_running())
        return K_TRUE;
    pthread_mutex_lock(&g_ctrl_mutex);
    k_bool abort_now = g_seek_pending;
    pthread_mutex_unlock(&g_ctrl_mutex);
    return abort_now;
}

static ao_ctrl_state_e _audio_ctrl_state(void)
{
    if (!player_running())
        return AO_CTRL_ABORT;
    pthread_mutex_lock(&g_ctrl_mutex);
    k_bool abort_now = g_seek_pending || g_seek_active || g_speed_x > 1;
    pthread_mutex_unlock(&g_ctrl_mutex);
    if (abort_now)
        return AO_CTRL_ABORT;
    if (player_paused())
        return AO_CTRL_PAUSE;
    return AO_CTRL_RUN;
}

/* Fragmented files can place a full run of video packets before the next
 * audio run. Read audio independently so video backpressure cannot starve AO. */
static void *audio_thread(void *arg)
{
    KD_HANDLE input = arg;
    while (player_running()) {
        pthread_mutex_lock(&g_ctrl_mutex);
        while (player_running() &&
               (g_seek_active ||
                (!g_play_finishing && (g_speed_x > 1 || g_audio_done)))) {
            g_audio_parked = K_TRUE;
            pthread_cond_broadcast(&g_ctrl_cond);
            pthread_cond_wait(&g_ctrl_cond, &g_ctrl_mutex);
        }
        k_bool exit_now = !player_running() ||
                          (g_play_finishing && (g_audio_done || g_speed_x > 1));
        if (!exit_now)
            g_audio_parked = K_FALSE;
        pthread_mutex_unlock(&g_ctrl_mutex);
        if (exit_now)
            break;

        if (player_paused()) {
            usleep(5000);
            continue;
        }
        k_mp4_frame_data_s frame = {0};
        if (kd_mp4_get_frame(input, &frame) != K_SUCCESS) {
            printf("audio demux failed\n");
            break;
        }
        if (frame.eof) {
            k_s32 aoret = K_SUCCESS;
            if (player_running())
                aoret = ao_finish(g_progress_info.total_time * 1000ULL);
            if (aoret < 0) {
                printf("ao_finish failed\n");
                break;
            }
            if (aoret == K_SUCCESS) {
                pthread_mutex_lock(&g_ctrl_mutex);
                g_audio_done = K_TRUE;
                pthread_mutex_unlock(&g_ctrl_mutex);
            }
            continue;
        }
        if (is_audio_packet(&frame)) {
            k_s32 aoret = ao_play(frame.data, frame.data_length, frame.time_stamp);
            if (aoret < 0) {
                printf("ao_play failed\n");
                break;
            }
            if (aoret == AO_PLAY_ABORTED)
                continue;
        }
    }
    pthread_mutex_lock(&g_ctrl_mutex);
    g_audio_parked = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    return NULL;
}

static void *present_thread(void *arg)
{
    const k_u64 audio_stall_us = 120000;
    const k_u64 late_us = 80000;
    const k_u64 eos_drain_timeout_us = 2500000;
    const k_u64 eos_fail_drain_us = 250000;
    k_u64 base_pts = 0, base_time = 0;
    k_u64 last_audio_pts = 0, last_audio_advance = 0;
    k_u64 max_late_us = 0;
    unsigned int presented = 0, dropped = 0;
    k_bool have_base = K_FALSE;
    k_bool displayed_any = K_FALSE;
    k_bool audio_master = g_audio_track != INVALID_STREAM_TRACK;
    k_u32 local_seek_gen = 0;
    k_u32 local_speed = 1;
    k_bool drain_active = K_FALSE;
    k_bool vdec_eos_seen = K_FALSE;
    k_u64 drain_start_us = 0;
    (void)arg;

    while (player_running()) {
        pthread_mutex_lock(&g_ctrl_mutex);
        while (player_running() && g_seek_active) {
            g_present_parked = K_TRUE;
            pthread_cond_broadcast(&g_ctrl_cond);
            pthread_cond_wait(&g_ctrl_cond, &g_ctrl_mutex);
        }
        k_bool running = player_running();
        k_u32 seek_gen = g_seek_gen;
        k_u32 speed_x = g_speed_x;
        k_u64 seek_floor_us = g_seek_floor_us;
        if (running)
            g_present_parked = K_FALSE;
        pthread_mutex_unlock(&g_ctrl_mutex);
        if (!running)
            break;

        if (seek_gen != local_seek_gen || speed_x != local_speed) {
            have_base = K_FALSE;
            last_audio_advance = 0;
            if (seek_gen != local_seek_gen) {
                displayed_any = K_FALSE;
                drain_active = K_FALSE;
                vdec_eos_seen = K_FALSE;
                drain_start_us = 0;
            }
            local_seek_gen = seek_gen;
            local_speed = speed_x;
        }

        k_video_frame_info frame;
        if (disp_get_frame(&frame) != K_SUCCESS) {
            k_s32 eos_state = __atomic_load_n(&g_video_eos_state, __ATOMIC_ACQUIRE);
            if (eos_state == VIDEO_EOS_NONE)
                continue;

            pthread_mutex_lock(&g_ctrl_mutex);
            k_bool seek_req = g_seek_pending || g_seek_active;
            k_bool finishing = g_play_finishing;
            pthread_mutex_unlock(&g_ctrl_mutex);
            if (seek_req) {
                drain_active = K_FALSE;
                vdec_eos_seen = K_FALSE;
                drain_start_us = 0;
                continue;
            }
            if (!player_running())
                break;

            k_u64 now = now_us();
            if (!drain_active) {
                drain_active = K_TRUE;
                drain_start_us = now;
                vdec_eos_seen = K_FALSE;
            }
            if (player_paused() && !finishing) {
                drain_start_us = now;
                continue;
            }

            k_bool drain_done = K_FALSE;
            if (eos_state == VIDEO_EOS_FAILED) {
                if (now - drain_start_us >= eos_fail_drain_us)
                    drain_done = K_TRUE;
            } else {
                if (vdec_eos_seen) {
                    /* VDEC already reported EOS and a subsequent get_frame returned empty. */
                    drain_done = K_TRUE;
                } else {
                    k_bool vdec_eos = K_FALSE;
                    k_s32 qret = disp_vdec_eos_reached(&vdec_eos);
                    if (qret == K_SUCCESS && vdec_eos) {
                        vdec_eos_seen = K_TRUE;
                        continue;
                    }
                    if (qret != K_SUCCESS) {
                        printf("video drain status query failed (%d), finishing\n", qret);
                        drain_done = K_TRUE;
                    } else if (now - drain_start_us >= eos_drain_timeout_us) {
                        printf("video drain timeout after %llu ms, finishing\n",
                               (unsigned long long)((now - drain_start_us) / 1000));
                        drain_done = K_TRUE;
                    }
                }
            }

            if (drain_done) {
                pthread_mutex_lock(&g_ctrl_mutex);
                if (g_seek_pending || g_seek_active) {
                    pthread_mutex_unlock(&g_ctrl_mutex);
                    drain_active = K_FALSE;
                    vdec_eos_seen = K_FALSE;
                    drain_start_us = 0;
                    continue;
                }
                g_play_finishing = K_TRUE;
                g_present_parked = K_TRUE;
                __atomic_store_n(&g_video_drained, K_TRUE, __ATOMIC_RELEASE);
                pthread_cond_broadcast(&g_ctrl_cond);
                pthread_mutex_unlock(&g_ctrl_mutex);
                break;
            }
            continue;
        }

        if (drain_active)
            drain_start_us = now_us();

        /* Skip decoded frames before the requested seek target (from keyframe). */
        if (seek_floor_us > 0 && frame.v_frame.pts + 40000 < seek_floor_us) {
            disp_finish_frame(&frame, K_FALSE);
            dropped++;
            continue;
        }

        k_bool show = K_FALSE;
        while (player_running()) {
            k_u64 clock_pts, now = now_us();
            pthread_mutex_lock(&g_ctrl_mutex);
            k_bool seek_now = g_seek_active;
            k_u32 cur_speed = g_speed_x;
            pthread_mutex_unlock(&g_ctrl_mutex);
            if (seek_now) {
                show = K_FALSE;
                break;
            }
            if (cur_speed != speed_x) {
                speed_x = cur_speed;
                local_speed = cur_speed;
                have_base = K_FALSE;
                last_audio_advance = 0;
            }
            if (player_paused()) {
                do {
                    usleep(10000);
                    pthread_mutex_lock(&g_ctrl_mutex);
                    seek_now = g_seek_active;
                    pthread_mutex_unlock(&g_ctrl_mutex);
                } while (player_running() && player_paused() && !seek_now);
                if (seek_now) {
                    show = K_FALSE;
                    break;
                }
                k_u64 paused = now_us() - now;
                base_time += paused;
                if (last_audio_advance)
                    last_audio_advance += paused;
                continue;
            }

            k_bool use_audio_clock = audio_master && speed_x == 1;
            if (use_audio_clock) {
                k_bool audio_ok = kd_mpi_ao_get_play_pts(&clock_pts) == K_SUCCESS;
                if (audio_ok && (!last_audio_advance || clock_pts != last_audio_pts)) {
                    last_audio_pts = clock_pts;
                    last_audio_advance = now;
                    have_base = K_FALSE;
                } else if (!last_audio_advance) {
                    last_audio_advance = now;
                }
                use_audio_clock = now - last_audio_advance < audio_stall_us;
                if (use_audio_clock && !audio_ok) {
                    usleep(5000);
                    continue;
                }
            }

            if (!use_audio_clock) {
                if (!have_base) {
                    base_pts = frame.v_frame.pts;
                    base_time = now;
                    have_base = K_TRUE;
                }
                clock_pts = base_pts + (now - base_time) * speed_x;
            }

            if (frame.v_frame.pts <= clock_pts) {
                k_u64 lateness = clock_pts - frame.v_frame.pts;
                show = !displayed_any || lateness <= late_us * speed_x;
                if (show && lateness > max_late_us)
                    max_late_us = lateness;
                break;
            }
            usleep(5000);
        }
        if (disp_finish_frame(&frame, show) == K_SUCCESS && show) {
            presented++;
            displayed_any = K_TRUE;
            K_PLAYER_PROGRESS_INFO progress;
            k_bool emit_progress = K_FALSE;
            pthread_mutex_lock(&g_ctrl_mutex);
            if (g_seek_gen == local_seek_gen) {
                g_progress_info.cur_time = frame.v_frame.pts / 1000;
                progress = g_progress_info;
                emit_progress = K_TRUE;
            }
            pthread_mutex_unlock(&g_ctrl_mutex);
            if (emit_progress && g_pfnCallback != NULL) {
                g_pfnCallback(K_PLAYER_EVENT_PROGRESS, &progress);
            }
        } else {
            dropped++;
        }
    }
    printf("A/V presentation: master=%s submitted=%u dropped=%u max_late_us=%llu\n",
           audio_master ? "audio" : "monotonic", presented, dropped,
           (unsigned long long)max_late_us);
    pthread_mutex_lock(&g_ctrl_mutex);
    g_present_parked = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    return NULL;
}

static k_s32 _handle_pending_seek(void)
{
    pthread_mutex_lock(&g_ctrl_mutex);
    if (!g_seek_pending) {
        pthread_mutex_unlock(&g_ctrl_mutex);
        return K_SUCCESS;
    }
    k_u64 target_ms = g_seek_target_ms;
    g_seek_pending = K_FALSE;
    g_seek_active = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);

    while (player_running() && (!g_audio_parked || !g_present_parked)) {
        pthread_cond_wait(&g_ctrl_cond, &g_ctrl_mutex);
    }
    k_bool running = player_running();
    k_u32 speed_x = g_speed_x;
    pthread_mutex_unlock(&g_ctrl_mutex);

    k_s32 ret = K_SUCCESS;
    if (running) {
        k_u64 target_us = target_ms * 1000ULL;
        if (kd_mp4_seek(g_mp4_demuxer_handle, target_us) != 0)
            ret = K_FAILED;
        if (ret == K_SUCCESS && g_audio_demuxer_handle &&
            kd_mp4_seek(g_audio_demuxer_handle, target_us) != 0)
            ret = K_FAILED;
        if (ret == K_SUCCESS && g_video_track != INVALID_STREAM_TRACK && disp_reset() != K_SUCCESS)
            ret = K_FAILED;
        if (ret == K_SUCCESS && g_audio_track != INVALID_STREAM_TRACK && ao_reset(target_us) != K_SUCCESS)
            ret = K_FAILED;
        if (ret == K_SUCCESS) {
            printf("[player] seek -> %llu ms / %llu ms (speed %ux)\n",
                   (unsigned long long)target_ms,
                   (unsigned long long)g_progress_info.total_time, speed_x);
        }
    }

    pthread_mutex_lock(&g_ctrl_mutex);
    if (ret == K_SUCCESS) {
        g_progress_info.cur_time = target_ms;
        g_seek_floor_us = target_ms * 1000ULL;
        g_seek_gen++;
        g_audio_done = K_FALSE;
        __atomic_store_n(&g_video_eos_state, VIDEO_EOS_NONE, __ATOMIC_RELEASE);
    }
    g_seek_active = K_FALSE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    return ret;
}

static k_s32 _submit_video_eos(void)
{
    k_u8 h264_eos[] = {0, 0, 0, 1, 0x0a, 0x80};
    k_u8 h265_eos[] = {0, 0, 0, 1, 0x48, 0x01, 0x80};
    k_s32 ret = g_player_video_info.type == K_PT_H265
        ? disp_play(h265_eos, sizeof(h265_eos), 0, K_TRUE)
        : disp_play(h264_eos, sizeof(h264_eos), 0, K_TRUE);
    if (ret == DISP_PLAY_ABORTED)
        return DISP_PLAY_ABORTED;
    if (ret == K_SUCCESS) {
        __atomic_store_n(&g_video_eos_state, VIDEO_EOS_SUBMITTED, __ATOMIC_RELEASE);
    } else {
        printf("video EOS submit failed (%d), draining queued frames\n", ret);
        __atomic_store_n(&g_video_eos_state, VIDEO_EOS_FAILED, __ATOMIC_RELEASE);
    }
    return ret;
}

static void *play_thread(void *arg)
{
    k_s32 ret;
    k_bool failed = K_FALSE;
    k_mp4_frame_data_s frame_data;
    (void)arg;
    while (player_running())
    {
        if (_handle_pending_seek() != K_SUCCESS) {
            printf("player seek failed\n");
            failed = K_TRUE;
            break;
        }
        if (player_paused())
        {
            while (player_paused() && player_running())
            {
                pthread_mutex_lock(&g_ctrl_mutex);
                k_bool need_seek = g_seek_pending;
                pthread_mutex_unlock(&g_ctrl_mutex);
                if (need_seek)
                    break;
                usleep(20 * 1000);
            }
            continue;
        }
        memset(&frame_data, 0, sizeof(frame_data));
        ret = kd_mp4_get_frame(g_mp4_demuxer_handle, &frame_data);

        if (ret < 0)
        {
            printf("k_mp4_get_frame: get frame failed.\n");
            failed = K_TRUE;
            break;
        }
        if (frame_data.eof)
        {
            pthread_mutex_lock(&g_ctrl_mutex);
            k_bool need_seek = g_seek_pending;
            pthread_mutex_unlock(&g_ctrl_mutex);
            if (need_seek)
                continue;

            if (g_video_track == INVALID_STREAM_TRACK) {
                pthread_mutex_lock(&g_ctrl_mutex);
                if (!g_seek_pending) {
                    g_play_finishing = K_TRUE;
                    pthread_cond_broadcast(&g_ctrl_cond);
                }
                need_seek = g_seek_pending;
                pthread_mutex_unlock(&g_ctrl_mutex);
                if (need_seek)
                    continue;
                printf("demuxer finished.\n");
                break;
            }

            /* Submit EOS without setting g_play_finishing yet so a seek during
             * output drain can still cancel drain cleanly. */
            if (_submit_video_eos() == DISP_PLAY_ABORTED) {
                if (!player_running())
                    break;
                continue;
            }

            pthread_mutex_lock(&g_ctrl_mutex);
            while (player_running() &&
                   !__atomic_load_n(&g_video_drained, __ATOMIC_ACQUIRE) &&
                   !g_seek_pending) {
                pthread_cond_wait(&g_ctrl_cond, &g_ctrl_mutex);
            }
            need_seek = g_seek_pending && !__atomic_load_n(&g_video_drained, __ATOMIC_ACQUIRE);
            pthread_mutex_unlock(&g_ctrl_mutex);
            if (need_seek && player_running())
                continue;

            printf("demuxer finished.\n");
            break;
        }

        if (frame_data.codec_id == K_MP4_CODEC_ID_H264 || frame_data.codec_id == K_MP4_CODEC_ID_H265)
        {
            if (g_video_track != INVALID_STREAM_TRACK)
            {
// printf("video data size:%d\n",frame_data.data_length);
#if 0
                printf("video data size:%d,data:0x%x_0x%x_0x%x_0x%x_0x%x_0x%x_0x%x_0x%x_0x%x_0x%x\n",\
                frame_data.data_length,frame_data.data[0],frame_data.data[1],frame_data.data[2],frame_data.data[3],frame_data.data[4],
                frame_data.data[5],frame_data.data[6],frame_data.data[7],frame_data.data[8],frame_data.data[9]);
#endif
                if (frame_data.data_length != 0)
                {
                    k_u64 video_timestamp_ms = frame_data.time_stamp / 1000;
                    k_s32 dret = disp_play(frame_data.data, frame_data.data_length,
                                           video_timestamp_ms, K_FALSE);
                    if (dret == DISP_PLAY_ABORTED)
                        continue;
                    if (dret != K_SUCCESS) {
                        pthread_mutex_lock(&g_ctrl_mutex);
                        k_bool need_seek = g_seek_pending;
                        pthread_mutex_unlock(&g_ctrl_mutex);
                        if (need_seek)
                            continue;
                        printf("disp_play failed (%d)\n", dret);
                        failed = K_TRUE;
                        break;
                    }
                }
            }
        }
        else if (is_audio_packet(&frame_data))
        {
            if (g_audio_track != INVALID_STREAM_TRACK && !g_audio_demuxer_handle)
            {
                //printf("audio data size:%d,timestamp:%d\n", frame_data.data_length,frame_data.time_stamp);
                k_s32 aoret = ao_play(frame_data.data, frame_data.data_length, frame_data.time_stamp);
                if (aoret < 0) {
                    printf("ao_play failed\n");
                    failed = K_TRUE;
                    break;
                }
                if (aoret == AO_PLAY_ABORTED)
                    continue;
                k_u64 audio_ts_ms = frame_data.time_stamp / 1000;
                pthread_mutex_lock(&g_ctrl_mutex);
                g_progress_info.cur_time = audio_ts_ms;
                K_PLAYER_PROGRESS_INFO progress = g_progress_info;
                pthread_mutex_unlock(&g_ctrl_mutex);
                if (g_pfnCallback != NULL)
                {
                    g_pfnCallback(K_PLAYER_EVENT_PROGRESS, &progress);
                }
            }
        }
    }

    pthread_mutex_lock(&g_ctrl_mutex);
    if (failed)
        __atomic_store_n(&g_play_abort, K_TRUE, __ATOMIC_RELEASE);
    g_play_finishing = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);

    //send over frame
    if (g_audio_track != INVALID_STREAM_TRACK && !g_audio_demuxer_handle &&
        player_running() && ao_finish(0) < 0)
        printf("ao_finish failed\n");
    if (g_video_track != INVALID_STREAM_TRACK && player_running() &&
        !__atomic_load_n(&g_video_drained, __ATOMIC_ACQUIRE))
    {
        if (__atomic_load_n(&g_video_eos_state, __ATOMIC_ACQUIRE) == VIDEO_EOS_NONE)
            (void)_submit_video_eos();
        pthread_mutex_lock(&g_ctrl_mutex);
        while (player_running() &&
               !__atomic_load_n(&g_video_drained, __ATOMIC_ACQUIRE)) {
            pthread_cond_wait(&g_ctrl_cond, &g_ctrl_mutex);
        }
        pthread_mutex_unlock(&g_ctrl_mutex);
    }

    if (g_audio_demuxer_handle) {
        pthread_join(g_audio_tid, NULL);
        kd_mp4_destroy(g_audio_demuxer_handle);
        g_audio_demuxer_handle = NULL;
    }
    ret = kd_mp4_destroy(g_mp4_demuxer_handle);
    if (ret < 0)
    {
        printf("destroy mp4 failed.\n");
    }
    g_mp4_demuxer_handle = NULL;

    if (g_pfnCallback != NULL)
    {
        g_pfnCallback(K_PLAYER_EVENT_EOF, g_data_context);
    }

    return NULL;
}

k_s32 kd_player_start()
{
    if (__atomic_load_n(&g_play_start, __ATOMIC_ACQUIRE))
    {
        printf("kd_player_start already start\n");
        return K_FAILED;
    }

    __atomic_store_n(&g_play_pause, K_FALSE, __ATOMIC_RELEASE);
    __atomic_store_n(&g_video_eos_state, VIDEO_EOS_NONE, __ATOMIC_RELEASE);
    __atomic_store_n(&g_video_drained, K_FALSE, __ATOMIC_RELEASE);
    if (g_video_track != INVALID_STREAM_TRACK && g_audio_track != INVALID_STREAM_TRACK) {
        k_mp4_config_s config = {0};
        config.config_type = K_MP4_CONFIG_DEMUXER;
        int len = snprintf(config.demuxer_config.file_name,
                           sizeof(config.demuxer_config.file_name), "%s", g_mp4_filename);
        if (len < 0 || (size_t)len >= sizeof(config.demuxer_config.file_name))
            return K_FAILED;
        if (kd_mp4_create(&g_audio_demuxer_handle, &config) != K_SUCCESS)
            return K_FAILED;
    }
    pthread_mutex_lock(&g_ctrl_mutex);
    g_seek_pending = K_FALSE;
    g_seek_active = K_FALSE;
    g_seek_target_ms = 0;
    g_seek_floor_us = 0;
    g_seek_gen = 0;
    g_speed_x = 1;
    g_audio_parked = (g_audio_demuxer_handle == NULL);
    g_present_parked = (g_video_track == INVALID_STREAM_TRACK);
    g_audio_done = K_FALSE;
    g_play_finishing = K_FALSE;
    g_progress_info.cur_time = 0;
    pthread_mutex_unlock(&g_ctrl_mutex);
    if (g_video_track != INVALID_STREAM_TRACK)
        disp_set_abort_cb(_disp_abort_now);
    if (g_audio_track != INVALID_STREAM_TRACK)
        ao_set_ctrl_cb(_audio_ctrl_state);
    __atomic_store_n(&g_play_abort, K_FALSE, __ATOMIC_RELEASE);
    __atomic_store_n(&g_play_start, K_TRUE, __ATOMIC_RELEASE);
    if (g_video_track != INVALID_STREAM_TRACK &&
        pthread_create(&g_present_tid, NULL, present_thread, NULL) != 0) {
        __atomic_store_n(&g_play_start, K_FALSE, __ATOMIC_RELEASE);
        goto close_audio_input;
    }
    if (g_audio_demuxer_handle &&
        pthread_create(&g_audio_tid, NULL, audio_thread, g_audio_demuxer_handle) != 0) {
        __atomic_store_n(&g_play_start, K_FALSE, __ATOMIC_RELEASE);
        pthread_mutex_lock(&g_ctrl_mutex);
        pthread_cond_broadcast(&g_ctrl_cond);
        pthread_mutex_unlock(&g_ctrl_mutex);
        pthread_join(g_present_tid, NULL);
        goto close_audio_input;
    }
    if (pthread_create(&g_play_tid, NULL, play_thread, NULL) != 0) {
        __atomic_store_n(&g_play_start, K_FALSE, __ATOMIC_RELEASE);
        pthread_mutex_lock(&g_ctrl_mutex);
        g_play_finishing = K_TRUE;
        pthread_cond_broadcast(&g_ctrl_cond);
        pthread_mutex_unlock(&g_ctrl_mutex);
        if (g_video_track != INVALID_STREAM_TRACK)
            pthread_join(g_present_tid, NULL);
        if (g_audio_demuxer_handle)
            pthread_join(g_audio_tid, NULL);
        goto close_audio_input;
    }

    return K_SUCCESS;
close_audio_input:
    disp_set_abort_cb(NULL);
    ao_set_ctrl_cb(NULL);
    if (g_audio_demuxer_handle) {
        kd_mp4_destroy(g_audio_demuxer_handle);
        g_audio_demuxer_handle = NULL;
    }
    return K_FAILED;
}

k_s32 kd_player_pause()
{
    __atomic_store_n(&g_play_pause, K_TRUE, __ATOMIC_RELEASE);
    return K_SUCCESS;
}

k_s32 kd_player_resume()
{
    __atomic_store_n(&g_play_pause, K_FALSE, __ATOMIC_RELEASE);
    return K_SUCCESS;
}

k_s32 kd_player_seek(k_u64 time_ms)
{
    pthread_mutex_lock(&g_ctrl_mutex);
    if (!player_running() || g_play_finishing) {
        pthread_mutex_unlock(&g_ctrl_mutex);
        return K_FAILED;
    }
    if (g_progress_info.total_time > 0 && time_ms > g_progress_info.total_time)
        time_ms = g_progress_info.total_time;
    g_seek_target_ms = time_ms;
    g_seek_pending = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    return K_SUCCESS;
}

k_s32 kd_player_seek_relative(k_s64 delta_ms)
{
    pthread_mutex_lock(&g_ctrl_mutex);
    if (!player_running() || g_play_finishing) {
        pthread_mutex_unlock(&g_ctrl_mutex);
        return K_FAILED;
    }
    k_u64 base = (g_seek_pending || g_seek_active) ? g_seek_target_ms : g_progress_info.cur_time;
    k_u64 target;
    if (delta_ms < 0) {
        k_u64 back = (k_u64)(-delta_ms);
        target = back >= base ? 0 : base - back;
    } else {
        k_u64 fwd = (k_u64)delta_ms;
        target = (fwd > UINT64_MAX - base) ? UINT64_MAX : base + fwd;
    }
    if (g_progress_info.total_time > 0 && target > g_progress_info.total_time)
        target = g_progress_info.total_time;
    g_seek_target_ms = target;
    g_seek_pending = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    return K_SUCCESS;
}

k_s32 kd_player_set_speed(k_u32 speed_x)
{
    if (speed_x != 1 && speed_x != 2 && speed_x != 4)
        return K_FAILED;

    pthread_mutex_lock(&g_ctrl_mutex);
    if (!player_running() || g_play_finishing) {
        pthread_mutex_unlock(&g_ctrl_mutex);
        return K_FAILED;
    }
    k_u32 prev = g_speed_x;
    g_speed_x = speed_x;
    if (speed_x == 1 && prev > 1 && g_audio_track != INVALID_STREAM_TRACK) {
        /* Resync audio to the current presented position when returning to 1x. */
        if (!g_seek_pending && !g_seek_active) {
            g_seek_target_ms = g_progress_info.cur_time;
            g_seek_pending = K_TRUE;
        }
    }
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    printf("[player] speed -> %ux\n", speed_x);
    return K_SUCCESS;
}

k_s32 kd_player_get_progress(K_PLAYER_PROGRESS_INFO *info)
{
    if (!info)
        return K_FAILED;
    pthread_mutex_lock(&g_ctrl_mutex);
    *info = g_progress_info;
    if (g_seek_pending || g_seek_active)
        info->cur_time = g_seek_target_ms;
    pthread_mutex_unlock(&g_ctrl_mutex);
    return K_SUCCESS;
}

k_s32 kd_player_regcallback(K_PLAYER_EVENT_FN pfnCallback, void *pData)
{
    g_pfnCallback = pfnCallback;
    g_data_context = pData;
    return 0;
}

k_s32 kd_player_stop()
{
    if (!__atomic_load_n(&g_play_start, __ATOMIC_ACQUIRE))
    {
        printf("kd_player_start already stop\n");
        return K_FAILED;
    }

    __atomic_store_n(&g_play_start, K_FALSE, __ATOMIC_RELEASE);
    pthread_mutex_lock(&g_ctrl_mutex);
    g_play_finishing = K_TRUE;
    pthread_cond_broadcast(&g_ctrl_cond);
    pthread_mutex_unlock(&g_ctrl_mutex);
    pthread_join(g_play_tid, NULL);
    if (g_video_track != INVALID_STREAM_TRACK)
        pthread_join(g_present_tid, NULL);
    disp_set_abort_cb(NULL);
    // Allow brief tail drain only after natural EOS, not on user stop/quit.
    if (__atomic_load_n(&g_video_drained, __ATOMIC_ACQUIRE))
        usleep(100000);

    if (g_audio_track != INVALID_STREAM_TRACK)
    {
        ao_close();
    }
    if (g_video_track != INVALID_STREAM_TRACK)
    {
        disp_close();
    }

    return K_SUCCESS;
}


static int g_pic_width = 1088;
static int g_pic_height = 1920;
static k_u8 g_pic_data[1920*1088*3/2];
static int g_pic_size = 0;


k_s32 kd_picture_init()
{
    k_s32 ret;
    ret = disp_open(K_PT_JPEG,g_pic_width,g_pic_height,g_connector_type);
    if (ret != K_SUCCESS)
    {
        printf("disp_open failed\n");
        return K_FAILED;
    }

    return K_SUCCESS;
}

k_s32 kd_picture_show(const k_char* filePath)
{
    //read jpeg file
    FILE *fp = fopen(filePath, "rb");
    if (NULL == fp)
    {
        printf("open file:%s failed\n", filePath);
        return -1;
    }

    fseek(fp, 0, SEEK_END);
    g_pic_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    fread(g_pic_data, g_pic_size, 1, fp);
    fclose(fp);

    disp_play(g_pic_data, g_pic_size, 0, K_FALSE);

    return K_SUCCESS;
}

k_s32 kd_picture_deinit()
{
    disp_close();
    return K_SUCCESS;
}
