#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdlib.h>
#include <errno.h>
#include <stdint.h>
#include "player_res.h"
#include "mpi_vdec_api.h"
#include "mpi_vo_api.h"
#include "mpi_sys_api.h"
#include "mpi_ao_api.h"
#include "mpi_adec_api.h"
#include "display_cfg.h"
#include "mpi_vb_api.h"

static k_u32 g_ao_dev = 0;
static k_u32 g_ao_chn = 0;
static k_handle g_adec_hdl = 0;
#define AUDIO_PERSEC_DIV_NUM 25

#define VDEC_MAX_WIDTH 1920
#define VDEC_MAX_HEIGHT 1088
#define OUTPUT_BUF_CNT 6
#define INPUT_BUF_CNT 4
#define STREAM_BUF_SIZE VDEC_MAX_WIDTH * VDEC_MAX_HEIGHT
#define FRAME_BUF_SIZE VDEC_MAX_WIDTH *VDEC_MAX_HEIGHT * 2


#define BIND_VO_LAYER K_VO_LAYER_VIDEO0
static k_u32 g_max_sample_rate = 48000;

static k_audio_stream g_audio_stream;
static k_u32 g_audio_pool_id;
static k_u32 g_enc_frame_len;
static k_u32 g_audio_rate, g_audio_channels, g_audio_bytes;
static k_u64 g_audio_samples;
static k_u8 g_audio_silence;
static ao_ctrl_fn g_ao_ctrl_cb;
static k_bool g_vo_bound;
static k_vdec_chn_attr g_vdec_attr;
static k_s32 kd_sample_ao_stop(k_u32 dev,k_u32 chn);

typedef struct
{
    k_pixel_format chn_format;
    k_u32 file_size;
    k_s32 pool_id;
    pthread_t input_tid;
    pthread_t config_vo_tid;
    sem_t sem_vdec_done;
    FILE *input_file;
    k_u32 ch_id;
    char *dump_frame;
    k_u32 dump_frame_size;
    k_bool done;
    k_payload_type type;
    k_vb_blk_handle vb_handle[INPUT_BUF_CNT];
    k_u32 act_width;
    k_u32 act_height;
    k_u32 input_pool_id;
    k_u32 output_pool_id;
} sample_vdec_conf_t;

static sample_vdec_conf_t g_vdec_conf[VDEC_MAX_CHN_NUMS];
static disp_abort_fn g_disp_abort_cb = NULL;

void disp_set_abort_cb(disp_abort_fn cb)
{
    g_disp_abort_cb = cb;
}

static k_s32 _vdec_vb_create_pool(int ch)
{
    k_vb_pool_config pool_config;
    memset(&pool_config, 0, sizeof(pool_config));
    pool_config.blk_cnt = INPUT_BUF_CNT;
    pool_config.blk_size = STREAM_BUF_SIZE;
    pool_config.mode = VB_REMAP_MODE_NOCACHE;
    g_vdec_conf[ch].input_pool_id = kd_mpi_vb_create_pool(&pool_config);
    printf("input_pool_id %d\n", g_vdec_conf[ch].input_pool_id);

    memset(&pool_config, 0, sizeof(pool_config));
    pool_config.blk_cnt = OUTPUT_BUF_CNT;
    pool_config.blk_size = FRAME_BUF_SIZE;
    pool_config.mode = VB_REMAP_MODE_NOCACHE;
    g_vdec_conf[ch].output_pool_id = kd_mpi_vb_create_pool(&pool_config);
    printf("output_pool_id %d\n", g_vdec_conf[ch].output_pool_id);

    return 0;
}

static k_s32 vb_destory_pool(int ch)
{
    //printf("destory_pool input %d \n", g_vdec_conf[ch].input_pool_id);
    kd_mpi_vb_destory_pool(g_vdec_conf[ch].input_pool_id);
    //printf("destory_pool output %d \n", g_vdec_conf[ch].output_pool_id);
    kd_mpi_vb_destory_pool(g_vdec_conf[ch].output_pool_id);

    return 0;
}

k_s32 sys_init(k_bool init_vo)
{
    k_s32 ret;
    if (init_vo)
    {
        vo_init();
    }

    k_vb_config config;
    memset(&config, 0, sizeof(config));
    config.max_pool_cnt = 64;

     /* vb pool config */
    ret = kd_mpi_vb_set_config(&config);
    if(ret != K_SUCCESS) {
        printf("kd_mpi_vb_set_config failed:0x%08x\n",ret);
        return -1;
    }

    /* vb pool init */
    ret = kd_mpi_vb_init();
    if(ret != K_SUCCESS) {
        printf("kd_mpi_vb_init failed:0x%08x\n",ret);
        return -1;
    }
    return ret;
}

k_s32 sys_deinit(k_bool deinit_vo)
{
    k_s32 ret;

    if (deinit_vo)
    {
        vo_deinit();
    }

    ret = kd_mpi_vb_exit();
    if(ret != K_SUCCESS) {
        printf("kd_mpi_vb_exit failed:0x%08x\n",ret);
        return -1;
    }

    return ret;
}

static k_s32 kd_sample_vdec_bind_vo(k_u32 chn_num, k_u32 vo_dev, k_u32 vo_chn)
{
    k_mpp_chn vdec_mpp_chn;
    k_mpp_chn vo_mpp_chn;
    k_s32 ret;

    vdec_mpp_chn.mod_id = K_ID_VDEC;
    vdec_mpp_chn.dev_id = 0;
    vdec_mpp_chn.chn_id = chn_num;
    vo_mpp_chn.mod_id = K_ID_VO;
    vo_mpp_chn.dev_id = vo_dev;
    vo_mpp_chn.chn_id = vo_chn;
    ret = kd_mpi_sys_bind(&vdec_mpp_chn, &vo_mpp_chn);
    if (ret)
    {
        printf("kd_mpi_sys_bind failed:0x%x\n", ret);
    }
    return ret;
}


static k_s32 kd_sample_vdec_unbind_vo(k_u32 chn_num, k_u32 vo_dev, k_u32 vo_chn)
{
    k_mpp_chn vdec_mpp_chn;
    k_mpp_chn vo_mpp_chn;
    k_s32 ret;

    vdec_mpp_chn.mod_id = K_ID_VDEC;
    vdec_mpp_chn.dev_id = 0;
    vdec_mpp_chn.chn_id = chn_num;
    vo_mpp_chn.mod_id = K_ID_VO;
    vo_mpp_chn.dev_id = vo_dev;
    vo_mpp_chn.chn_id = vo_chn;

    ret = kd_mpi_sys_unbind(&vdec_mpp_chn, &vo_mpp_chn);
    return ret;
}

static k_s32 _initvo(k_u32 width,k_u32 height,k_u32 vdec_chn,int type,k_bool bind)
{
    //init vo
    display_set_connector_type((k_connector_type)type);
    if (display_layer_init(width,height) != K_SUCCESS)
    {
        printf("display_layer_init failed\n");
        return K_FAILED;
    }

    if (bind && K_SUCCESS != kd_sample_vdec_bind_vo(vdec_chn, 0, BIND_VO_LAYER))
    {
        printf("kd_sample_vdec_bind_vo failed\n");
        display_layer_deinit();
        vo_deinit();
        return K_FAILED;
    }

    g_vo_bound = bind;
    return K_SUCCESS;
}

k_s32 disp_open_mode(k_payload_type video_dec_type,k_u32 width,k_u32 height,int type,k_bool bind)
{
    int ch = 0;

    if (_vdec_vb_create_pool(0) != K_SUCCESS)
    {
        printf("_vb_create_pool error\n");
        return K_FAILED;
    }

    if (kd_mpi_vdec_attach_vb_pool(ch,g_vdec_conf[ch].output_pool_id) != K_SUCCESS)
    {
        printf("kd_mpi_vdec_attach_vb_pool error\n");
        return K_FAILED;
    }

    k_vdec_chn_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.pic_width = VDEC_MAX_WIDTH;
    attr.pic_height = VDEC_MAX_HEIGHT;
    attr.stream_buf_size = STREAM_BUF_SIZE;
    attr.type = video_dec_type;
    g_vdec_attr = attr;

    if (K_SUCCESS != kd_mpi_vdec_create_chn(ch, &attr))
    {
        printf("kd_mpi_vdec_create_chn failed\n");
        return K_FAILED;
    }

    if (K_SUCCESS != kd_mpi_vdec_start_chn(ch))
    {
        printf("kd_mpi_vdec_start_chn failed\n");
        return K_FAILED;
    }

    if (_initvo(width, height, ch, type, bind) != K_SUCCESS)
    {
        kd_mpi_vdec_stop_chn(ch);
        kd_mpi_vdec_destroy_chn(ch);
        kd_mpi_vdec_detach_vb_pool(ch);
        vb_destory_pool(0);
        return K_FAILED;
    }

    return K_SUCCESS;
}

k_s32 disp_open(k_payload_type video_dec_type,k_u32 width,k_u32 height,int type)
{
    return disp_open_mode(video_dec_type, width, height, type, K_TRUE);
}

k_s32 disp_get_frame(k_video_frame_info *frame)
{
    k_vdec_supplement_info supplement = {0};
    return kd_mpi_vdec_get_frame(0, frame, &supplement, 50);
}

k_s32 disp_finish_frame(k_video_frame_info *frame, k_bool show)
{
    k_s32 ret = show ? kd_mpi_vo_insert_frame(BIND_VO_LAYER, frame) : K_SUCCESS;
    k_s32 release = kd_mpi_vdec_release_frame(0, frame);
    return ret != K_SUCCESS ? ret : release;
}

k_s32 disp_vdec_eos_reached(k_bool *eos)
{
    if (!eos)
        return K_FAILED;
    *eos = K_FALSE;
    k_vdec_chn_status status;
    memset(&status, 0, sizeof(status));
    k_s32 ret = kd_mpi_vdec_query_status(g_vdec_conf[0].ch_id, &status);
    if (ret != K_SUCCESS)
        return ret;
    *eos = status.end_of_stream ? K_TRUE : K_FALSE;
    return K_SUCCESS;
}

static k_s32 g_mmap_fd_tmp = 0;
static void *_sys_mmap(k_u64 phys_addr, k_u32 size)
{
    void *virt_addr = NULL;
    void *mmap_addr = NULL;
    k_u32 page_size = sysconf(_SC_PAGESIZE);
    k_u64 page_mask = (page_size - 1);
    k_u32 mmap_size = ((size) + (phys_addr & page_mask) + page_mask) & ~(page_mask);

    if (g_mmap_fd_tmp == 0)
    {
        g_mmap_fd_tmp = open("/dev/mem", O_RDWR | O_SYNC);
    }

    mmap_addr = mmap(NULL, mmap_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_mmap_fd_tmp, phys_addr & ~page_mask);

    if (mmap_addr != (void *)-1)
        virt_addr = (void *)((char *)mmap_addr + (phys_addr & page_mask));
    else
    {
        printf("mmap addr error: %p %s.\n", mmap_addr, strerror(errno));
    }

    return virt_addr;
}

static k_s32 _sys_munmap(k_u64 phy_addr, void *virt_addr, k_u32 size)
{
    if (g_mmap_fd_tmp == 0)
    {
        return -1;
    }
    int ret;

    k_u32 page_size = sysconf(_SC_PAGESIZE);
    k_u64 page_mask = page_size - 1;
    k_u32 mmap_size = ((size) + (phy_addr & page_mask) + page_mask) & ~(page_mask);
    ret = munmap((void *)((k_u64)(virt_addr) & ~page_mask), mmap_size);
    if (ret == -1)
    {
        printf("munmap error.\n");
    }

    return 0;
}

static k_s32 kd_sample_sys_get_vb_block_from_pool_id(k_u32 pool_id, k_u64 *phys_addr, k_u64 blk_size, const char* mmz_name)
{
    k_vb_blk_handle handle;
    k_u64 get_phys_addr;

    handle = kd_mpi_vb_get_block(pool_id, blk_size, mmz_name);
    if(handle == VB_INVALID_HANDLE) {
        //printf("kd_mpi_vb_get_block get failed\n");
        return -1;
    }

    get_phys_addr = kd_mpi_vb_handle_to_phyaddr(handle);
    if(get_phys_addr == 0) {
        printf("kd_mpi_vb_handle_to_phyaddr failed111:0x%x,pool_id:%d\n",handle,pool_id);
        return -1;
    }

    *phys_addr = get_phys_addr;

    return 0;
}

static k_s32 kd_sample_sys_release_vb_block(k_u64 phys_addr, k_u64 blk_size)
{
    k_s32 ret;
    k_vb_blk_handle handle;
    (void)blk_size;

    handle = kd_mpi_vb_phyaddr_to_handle(phys_addr);
    if(handle == VB_INVALID_HANDLE) {
        printf("kd_mpi_vb_phyaddr_to_handle failed\n");
        return -1;
    }

    ret = kd_mpi_vb_release_block(handle);
    if(ret != K_SUCCESS) {
        printf("kd_mpi_vb_release_block failed\n");
        return -1;
    }

    return K_SUCCESS;
}

k_s32 disp_play(k_u8*pdata,k_u32 len,k_u64 timestamp,k_bool end_stream)
{
    k_s32 ret;
    sample_vdec_conf_t *vdec_conf;
    k_vdec_stream stream;
    vdec_conf = &g_vdec_conf[0];
    int poolid = vdec_conf->input_pool_id;
    k_u64 phys_addr = 0;
    k_u8 *virt_addr;
    k_u32 blk_size;

    blk_size = len;

    for (int retry = 0; retry < 300; retry++)
    {
        if (g_disp_abort_cb && g_disp_abort_cb())
            return DISP_PLAY_ABORTED;
        ret = kd_sample_sys_get_vb_block_from_pool_id(poolid, &phys_addr, blk_size, NULL);
        if (K_SUCCESS != ret)
        {
            usleep(10000);
            continue;
        }
        break;
    }
    if (phys_addr == 0)
    {
        printf("kd_sample_sys_get_vb_block_from_pool_id timeout\n");
        return K_FAILED;
    }

    vdec_conf->pool_id = poolid;
    virt_addr = (unsigned char*)_sys_mmap(phys_addr, blk_size);
    if (virt_addr == NULL)
    {
        kd_sample_sys_release_vb_block(phys_addr, blk_size);
        return K_FAILED;
    }

    if (len > 0 && pdata)
        memcpy(virt_addr, pdata, len);
    stream.phy_addr = phys_addr;
    stream.len = len;
    stream.pts = timestamp;
    stream.end_of_stream = end_stream;

    if (g_vo_bound) {
        ret = kd_mpi_vdec_send_stream(0, &stream, -1);
    } else {
        int max_tries = end_stream ? 20 : 10;
        for (int send_try = 0; send_try < max_tries; send_try++) {
            if (g_disp_abort_cb && g_disp_abort_cb()) {
                _sys_munmap(phys_addr, virt_addr, blk_size);
                kd_sample_sys_release_vb_block(phys_addr, blk_size);
                return DISP_PLAY_ABORTED;
            }
            ret = kd_mpi_vdec_send_stream(0, &stream, 50);
            if (ret == K_SUCCESS)
                break;
        }
    }
    if (K_SUCCESS != ret)
    {
        if (g_disp_abort_cb && g_disp_abort_cb()) {
            _sys_munmap(phys_addr, virt_addr, blk_size);
            kd_sample_sys_release_vb_block(phys_addr, blk_size);
            return DISP_PLAY_ABORTED;
        }
        printf("kd_mpi_vdec_send_stream failed\n");
        _sys_munmap(phys_addr, virt_addr, blk_size);
        kd_sample_sys_release_vb_block(phys_addr, blk_size);
        return K_FAILED;
    }
    _sys_munmap(phys_addr, virt_addr, blk_size);
    ret = kd_sample_sys_release_vb_block(phys_addr, blk_size);
    if (K_SUCCESS != ret)
    {
        printf("kd_sample_sys_release_vb_block failed\n");
        return K_FAILED;
    }

    if (end_stream && g_vo_bound)
    {
        /* Bound VO mode has no present_thread to poll VDEC EOS; wait bounded & cancellably. */
        for (int retry = 0; retry < 2000; ++retry)
        {
            if (g_disp_abort_cb && g_disp_abort_cb())
                return DISP_PLAY_ABORTED;
            k_bool eos = K_FALSE;
            ret = disp_vdec_eos_reached(&eos);
            if (K_SUCCESS != ret)
            {
                printf("kd_mpi_vdec_query_status failed\n");
                return K_FAILED;
            }
            if (eos)
            {
                printf("%s>ch %d, receive eos\n", __func__, vdec_conf->ch_id);
                return K_SUCCESS;
            }
            usleep(1000);
        }
        printf("%s>ch %d, wait eos timeout\n", __func__, vdec_conf->ch_id);
        return K_FAILED;
    }

    return K_SUCCESS;
}

k_s32 disp_reset(void)
{
    int ch = 0;

    if (g_vo_bound && K_SUCCESS != kd_sample_vdec_unbind_vo(ch, 0, BIND_VO_LAYER)) {
        printf("disp_reset: unbind vo failed\n");
        return K_FAILED;
    }
    if (K_SUCCESS != kd_mpi_vdec_stop_chn(ch)) {
        printf("disp_reset: stop chn failed\n");
        return K_FAILED;
    }
    if (K_SUCCESS != kd_mpi_vdec_destroy_chn(ch)) {
        printf("disp_reset: destroy chn failed\n");
        return K_FAILED;
    }
    if (K_SUCCESS != kd_mpi_vdec_create_chn(ch, &g_vdec_attr)) {
        printf("disp_reset: create chn failed\n");
        return K_FAILED;
    }
    if (K_SUCCESS != kd_mpi_vdec_start_chn(ch)) {
        printf("disp_reset: start chn failed\n");
        return K_FAILED;
    }
    if (g_vo_bound && K_SUCCESS != kd_sample_vdec_bind_vo(ch, 0, BIND_VO_LAYER)) {
        printf("disp_reset: bind vo failed\n");
        return K_FAILED;
    }
    return K_SUCCESS;
}

k_s32 disp_close()
{
    int ch = 0;
    g_disp_abort_cb = NULL;
    if (g_vo_bound && K_SUCCESS != kd_sample_vdec_unbind_vo(ch, 0, BIND_VO_LAYER))
    {
        printf("kd_sample_vdec_unbind_vo failed\n");
        return K_FAILED;
    }
    g_vo_bound = K_FALSE;

    if (K_SUCCESS != kd_mpi_vdec_stop_chn(ch))
    {
        printf("kd_mpi_vdec_stop_chn failed\n");
        return K_FAILED;
    }

    if (K_SUCCESS != kd_mpi_vdec_destroy_chn(ch))
    {
        printf("kd_mpi_vdec_destroy_chn failed\n");
        return K_FAILED;
    }

    kd_mpi_vdec_detach_vb_pool(ch);

    display_layer_deinit();
    vo_deinit();

    if (vb_destory_pool(0) != K_SUCCESS)
    {
        printf("vb_destory_pool error");
        return K_FAILED;
    }

    return K_SUCCESS;
}

static k_s32 kd_sample_adec_bind_ao(k_u32 ao_dev,k_u32 ao_chn, k_handle adec_hdl)
{
    k_mpp_chn ao_mpp_chn;
    k_mpp_chn adec_mpp_chn;

    adec_mpp_chn.mod_id = K_ID_ADEC;
    adec_mpp_chn.dev_id = 0;
    adec_mpp_chn.chn_id = adec_hdl;
    ao_mpp_chn.mod_id = K_ID_AO;
    ao_mpp_chn.dev_id = ao_dev;
    ao_mpp_chn.chn_id = ao_chn;

    return kd_mpi_sys_bind(&adec_mpp_chn, &ao_mpp_chn);
}

static k_s32 kd_sample_adec_unbind_ao(k_u32 ao_dev,k_u32 ao_chn, k_handle adec_hdl)
{
    k_mpp_chn ao_mpp_chn;
    k_mpp_chn adec_mpp_chn;

    adec_mpp_chn.mod_id = K_ID_ADEC;
    adec_mpp_chn.dev_id = 0;
    adec_mpp_chn.chn_id = adec_hdl;
    ao_mpp_chn.mod_id = K_ID_AO;
    ao_mpp_chn.dev_id = ao_dev;
    ao_mpp_chn.chn_id = ao_chn;

    return kd_mpi_sys_unbind(&adec_mpp_chn, &ao_mpp_chn);
}

static k_s32 _ao_vb_create_pool(k_u32 blk_size)
{
    k_vb_pool_config pool_config;
    memset(&pool_config, 0, sizeof(pool_config));
    pool_config.blk_cnt = 1;
    pool_config.blk_size = blk_size;
    pool_config.mode = VB_REMAP_MODE_NOCACHE;
    g_audio_pool_id = kd_mpi_vb_create_pool(&pool_config);
    printf("audio_pool_id %d\n", g_audio_pool_id);

    return (g_audio_pool_id == (k_u32)VB_INVALID_POOLID) ? K_FAILED : K_SUCCESS;
}

static k_s32 kd_sample_ao_start(k_u32 dev,k_u32 chn)
{
    k_s32 ret;
    if (dev != 0)
    {
        printf("dev value not supported\n");
        return K_FAILED;
    }

    if (chn > 2)
    {
        printf("chn value not supported\n");
        return K_FAILED;
    }

    ret = kd_mpi_ao_enable(dev);
    if(ret != K_SUCCESS) {
        printf("kd_mpi_ao_enable failed:0x%x\n", ret);
        return K_FAILED;
    }

    if (2 == chn)
    {
        for (int i =0;i < 2;i ++)
        {
            ret = kd_mpi_ao_enable_chn(dev,i);
            if(ret != K_SUCCESS) {
                printf("kd_mpi_ao_enable_chn(%d) failed:0x%x\n",i, ret);
                return K_FAILED;
            }
        }
    }
    else
    {
        ret = kd_mpi_ao_enable_chn(dev,chn);
        if(ret != K_SUCCESS) {
        printf("kd_mpi_ao_enable_chn failed:0x%x\n", ret);
        return K_FAILED;
        }
    }

    return ret;
}

k_s32 ao_open(k_s32 s32SampleRate, k_s32 s32ChanNum,k_payload_type audio_dec_type, k_bool avsync)
{
    if (s32SampleRate < AUDIO_PERSEC_DIV_NUM ||
        (s32ChanNum != 1 && s32ChanNum != 2))
        return K_FAILED;
    k_aio_dev_attr aio_dev_attr = {0};
    aio_dev_attr.audio_type = KD_AUDIO_OUTPUT_TYPE_I2S;
    aio_dev_attr.avsync = avsync;
    aio_dev_attr.kd_audio_attr.i2s_attr.sample_rate = s32SampleRate;
    aio_dev_attr.kd_audio_attr.i2s_attr.bit_width = KD_AUDIO_BIT_WIDTH_16;
    aio_dev_attr.kd_audio_attr.i2s_attr.chn_cnt = 2;
    aio_dev_attr.kd_audio_attr.i2s_attr.snd_mode = (1==s32ChanNum)?KD_AUDIO_SOUND_MODE_MONO:KD_AUDIO_SOUND_MODE_STEREO;
    aio_dev_attr.kd_audio_attr.i2s_attr.i2s_mode = K_STANDARD_MODE;
    aio_dev_attr.kd_audio_attr.i2s_attr.frame_num = AUDIO_PERSEC_DIV_NUM;
    aio_dev_attr.kd_audio_attr.i2s_attr.point_num_per_frame = s32SampleRate / AUDIO_PERSEC_DIV_NUM;
    aio_dev_attr.kd_audio_attr.i2s_attr.i2s_type =  K_AIO_I2STYPE_INNERCODEC;

    if (K_SUCCESS != kd_mpi_ao_set_pub_attr(g_ao_dev, &aio_dev_attr))
    {
        printf("kd_mpi_ao_set_pub_attr failed\n");
        return K_FAILED;
    }

    if (K_SUCCESS != kd_sample_ao_start(g_ao_dev,g_ao_chn))
    {
        printf("kd_mpi_ao_enable failed\n");
        return K_FAILED;
    }

    k_adec_chn_attr adec_chn_attr = {0};
    adec_chn_attr.type = audio_dec_type;
    adec_chn_attr.buf_size = AUDIO_PERSEC_DIV_NUM;
    adec_chn_attr.point_num_per_frame = s32SampleRate / adec_chn_attr.buf_size;
    adec_chn_attr.mode = K_ADEC_MODE_PACK;

    if (K_SUCCESS != kd_mpi_adec_create_chn(g_adec_hdl, &adec_chn_attr))
    {
        printf("kd_mpi_adec_create_chn faild\n");
        return K_FAILED;
    }

    if(K_SUCCESS != kd_sample_adec_bind_ao(g_ao_dev,g_ao_chn,g_adec_hdl)) {
        printf("kd_sample_adec_bind_ao failed\n");
        return K_FAILED;
    }

    g_audio_rate = s32SampleRate;
    g_audio_channels = s32ChanNum;
    g_audio_bytes = 0;
    g_audio_samples = 0;
    g_audio_silence = audio_dec_type == K_PT_G711A ? 0xd5 : 0xff;
    g_enc_frame_len = aio_dev_attr.kd_audio_attr.i2s_attr.point_num_per_frame * g_audio_channels;
    if (K_SUCCESS != _ao_vb_create_pool(g_enc_frame_len))
    {
        kd_sample_adec_unbind_ao(g_ao_dev,g_ao_chn,g_adec_hdl);
        kd_mpi_adec_destroy_chn(g_adec_hdl);
        kd_sample_ao_stop(g_ao_dev,g_ao_chn);
        return K_FAILED;
    }
    if (K_SUCCESS != kd_sample_sys_get_vb_block_from_pool_id(g_audio_pool_id, &g_audio_stream.phys_addr, g_enc_frame_len, NULL))
    {
        kd_mpi_vb_destory_pool(g_audio_pool_id);
        kd_sample_adec_unbind_ao(g_ao_dev,g_ao_chn,g_adec_hdl);
        kd_mpi_adec_destroy_chn(g_adec_hdl);
        kd_sample_ao_stop(g_ao_dev,g_ao_chn);
        return K_FAILED;
    }
    g_audio_stream.stream = _sys_mmap(g_audio_stream.phys_addr,g_enc_frame_len);
    if (g_audio_stream.stream == NULL)
    {
        kd_sample_sys_release_vb_block(g_audio_stream.phys_addr, g_enc_frame_len);
        kd_mpi_vb_destory_pool(g_audio_pool_id);
        kd_sample_adec_unbind_ao(g_ao_dev,g_ao_chn,g_adec_hdl);
        kd_mpi_adec_destroy_chn(g_adec_hdl);
        kd_sample_ao_stop(g_ao_dev,g_ao_chn);
        return K_FAILED;
    }

    return K_SUCCESS;
}

void ao_set_ctrl_cb(ao_ctrl_fn cb)
{
    g_ao_ctrl_cb = cb;
}

static k_s32 send_audio_period(void)
{
    k_u64 start_sample = g_audio_samples - g_audio_bytes / g_audio_channels;
    g_audio_stream.seq++;
    g_audio_stream.time_stamp = start_sample * 1000 / g_audio_rate;
    g_audio_stream.len = g_audio_bytes;
    g_audio_bytes = 0;

    return kd_mpi_adec_send_stream(g_adec_hdl,&g_audio_stream,K_TRUE);
}

static k_s32 queue_audio(const k_u8 *data, k_u64 samples)
{
    while (samples) {
        if (g_ao_ctrl_cb) {
            ao_ctrl_state_e st;
            while ((st = g_ao_ctrl_cb()) == AO_CTRL_PAUSE)
                usleep(5000);
            if (st == AO_CTRL_ABORT)
                return AO_PLAY_ABORTED;
        }
        k_u32 count = (g_enc_frame_len - g_audio_bytes) / g_audio_channels;
        if (samples < count)
            count = samples;
        k_u32 bytes = count * g_audio_channels;
        if (data) {
            memcpy(g_audio_stream.stream + g_audio_bytes, data, bytes);
            data += bytes;
        } else {
            memset(g_audio_stream.stream + g_audio_bytes, g_audio_silence, bytes);
        }
        g_audio_bytes += bytes;
        g_audio_samples += count;
        samples -= count;
        if (g_audio_bytes == g_enc_frame_len && send_audio_period() != K_SUCCESS)
            return K_FAILED;
    }
    return K_SUCCESS;
}

k_s32 ao_play(const k_u8 *data, k_u32 len, k_u64 pts_us)
{
    if (len % g_audio_channels || pts_us > (UINT64_MAX - 500000) / g_audio_rate)
        return K_FAILED;
    k_u64 sample = (pts_us * g_audio_rate + 500000) / 1000000;
    k_u64 samples = len / g_audio_channels;

    if (sample > g_audio_samples) {
        k_u64 gap = sample - g_audio_samples;
        if (gap > 2ULL * g_audio_rate) {
            printf("audio PTS gap exceeds 2 seconds (%llu samples)\n",
                   (unsigned long long)gap);
            return K_FAILED;
        }
        k_s32 ret = queue_audio(NULL, gap);
        if (ret != K_SUCCESS)
            return ret;
    } else if (sample < g_audio_samples) {
        k_u64 overlap = g_audio_samples - sample;
        if (overlap >= samples)
            return K_SUCCESS;
        data += overlap * g_audio_channels;
        samples -= overlap;
    }
    return queue_audio(data, samples);
}

k_s32 ao_finish(k_u64 end_pts_us)
{
    if (end_pts_us > UINT64_MAX / g_audio_rate)
        return K_FAILED;
    k_u64 end = end_pts_us * g_audio_rate / 1000000;
    k_u32 period = g_enc_frame_len / g_audio_channels;
    if (end < g_audio_samples) {
        end = g_audio_samples;
    } else if (end - g_audio_samples > 2ULL * g_audio_rate) {
        /* A long video-only tail should run on the presentation wall clock. */
        end = g_audio_samples;
    }
    end += (period - end % period) % period;
    return queue_audio(NULL, end - g_audio_samples);
}

static k_s32 kd_sample_ao_stop(k_u32 dev,k_u32 chn)
{
    k_s32 ret;

    if (dev != 0)
    {
        printf("dev value not supported\n");
        return K_FAILED;
    }

    if (chn > 2)
    {
        printf("chn value not supported\n");
        return K_FAILED;
    }

    if (2 == chn)
    {
        for (int i =0;i < 2;i ++)
        {
            ret = kd_mpi_ao_disable_chn(dev,i);
            if(ret != K_SUCCESS) {
            printf("kd_mpi_ao_disable_chn(%d) failed:0x%x\n",i, ret);
            return K_FAILED;
            }
        }
    }
    else
    {
        ret = kd_mpi_ao_disable_chn(dev,chn);
        if(ret != K_SUCCESS) {
        printf("kd_mpi_ao_disable_chn failed:0x%x\n", ret);
        return K_FAILED;
        }
    }

    ret = kd_mpi_ao_disable(dev);
    if(ret != K_SUCCESS) {
        printf("kd_mpi_ai_disable failed:0x%x\n", ret);
        return K_FAILED;
    }

    return ret;
}

k_s32 ao_reset(k_u64 target_pts_us)
{
    if (K_SUCCESS != kd_mpi_ao_disable_chn(g_ao_dev, g_ao_chn)) {
        printf("ao_reset: disable chn failed\n");
        return K_FAILED;
    }
    (void)kd_mpi_adec_clr_chn_buf(g_adec_hdl);
    g_audio_bytes = 0;
    g_audio_samples = (g_audio_rate && target_pts_us <= (UINT64_MAX - 500000) / g_audio_rate)
                      ? (target_pts_us * g_audio_rate + 500000) / 1000000
                      : 0;
    if (K_SUCCESS != kd_mpi_ao_enable_chn(g_ao_dev, g_ao_chn)) {
        printf("ao_reset: enable chn failed\n");
        return K_FAILED;
    }
    return K_SUCCESS;
}

k_s32 ao_close()
{
    g_ao_ctrl_cb = NULL;
    if (K_SUCCESS !=kd_sample_ao_stop(g_ao_dev,g_ao_chn))
    {
        printf("kd_sample_ao_stop failed\n");
        return K_FAILED;
    }

    if(K_SUCCESS != kd_sample_adec_unbind_ao(g_ao_dev,g_ao_chn,g_adec_hdl)) {
        printf("kd_sample_adec_unbind_ao failed\n");
        return K_FAILED;
    }

    if (K_SUCCESS != kd_mpi_adec_destroy_chn(g_adec_hdl))
    {
        printf("kd_mpi_adec_destroy_chn failed\n");
        return K_FAILED;
    }

    kd_sample_sys_release_vb_block(g_audio_stream.phys_addr, g_enc_frame_len);
    _sys_munmap(g_audio_stream.phys_addr,g_audio_stream.stream,g_enc_frame_len);
    kd_mpi_vb_destory_pool(g_audio_pool_id);

    return K_SUCCESS;
}
