#include <iostream>
#include <atomic>
#include <chrono>
#include <unistd.h>
#include <string.h>
#include <signal.h>
#include <thread>
#include <sys/time.h>
#include "rtsp_pusher.h"
#include <string>
#include "rtsp_pusher.h"
#include "media.h"

using namespace std::chrono_literals;
static std::string g_rtsp_url;

std::atomic<bool> g_exit_flag{false};

static void sigHandler(int sig_no) {
    g_exit_flag.store(true);
    printf("exit_flag true\n");
}

static void Usage() {
    std::cout << "Usage: ./sample_rtsppusher.elf [-w <width>] [-h <height>] [-b <bitrate_kbps>] [-o <rtspurl>] [-a] [-L <2|4>]" << std::endl;
    std::cout << "-w: the video encoder width, default 1280" << std::endl;
    std::cout << "-h: the video encoder height, default 720" << std::endl;
    std::cout << "-b: the video encoder bitrate(kbps), default 2000" << std::endl;
    std::cout << "-o: the RTSP server URL to push stream (required), e.g. rtsp://ip:554/live/stream" << std::endl;
    std::cout << "-a: enable G.711u audio track on shared STC timeline" << std::endl;
    std::cout << "-L: MIPI lane preference (2/4), default ANY" << std::endl;
    exit(-1);
}

int parse_config(int argc, char *argv[], KdMediaInputConfig &config,
                 k_vicap_mipi_lane_pref &lane_pref, bool &with_audio) {
    int result;
    opterr = 0;
    while ((result = getopt(argc, argv, "Hw:h:b:o:aL:")) != -1) {
        switch(result) {
        case 'H' : {
            Usage(); break;
        }
        case 'a': {
            with_audio = true;
            break;
        }
        case 'w': {
            int n = atoi(optarg);
            if (n < 0) Usage();
            config.venc_width = n;
            break;
        }
        case 'h': {
            int n = atoi(optarg);
            if (n < 0) Usage();
            config.venc_height = n;
            break;
        }
        case 'b': {
            int n = atoi(optarg);
            if (n < 0) Usage();
            config.bitrate_kbps = n;
            break;
        }
        case 'o':{
            g_rtsp_url = optarg;
            break;
        }
        case 'L': {
            int lane = atoi(optarg);
            if (lane == 2)
                lane_pref = VICAP_MIPI_LANE_PREF_2LANE;
            else if (lane == 4)
                lane_pref = VICAP_MIPI_LANE_PREF_4LANE;
            else
                Usage();
            break;
        }
        default: Usage(); break;
        }
    }
    return 0;
}

class MyRtspServer : public IOnAEncData, public IOnVEncData {
  public:
    MyRtspServer() {}

    // IOnAEncData
    virtual void OnAEncData(k_u32 chn_id, k_u8*pdata,size_t size,k_u64 time_stamp) override {
        (void)chn_id;
        if (started_ && with_audio_ && pusher_opened_) {
            if (rtsp_pusher_.PushAudioData((const uint8_t*)pdata, size, time_stamp) == 0 &&
                !have_audio_pts_) {
                printf("rtsp_pusher first audio pts_us: %llu\n", (unsigned long long)time_stamp);
                have_audio_pts_ = true;
            }
        }
    }

    // IOnVEncData
    virtual void OnVEncData(k_u32 chn_id, void *data, size_t size, k_venc_pack_type type,uint64_t timestamp) override {
        (void)chn_id;
        if (started_) {
            // Pass SPS/PPS header from MPP hardware encoder to rtsp_pusher,
            // then open the pusher (if not already) so SPS/PPS is available for SDP.
            if (type == K_VENC_HEADER)
            {
                if (rtsp_pusher_.PushVideoHeader((const uint8_t*)data, size) == 0)
                    have_video_header_ = true;
                if (!pusher_opened_ && rtsp_pusher_.Open() == 0)
                    pusher_opened_ = true;
                return;
            }
            if (type == K_VENC_I_FRAME && size > 4)
            {
                char nalu_type = ((char*)data)[4];
                if ((nalu_type & 0x1f) == 5)
                {
                    type = K_VENC_I_FRAME;
                }
                else
                {
                    type = K_VENC_P_FRAME;
                }
            }
            if (!pusher_opened_) {
                if (type == K_VENC_I_FRAME && have_video_header_ && rtsp_pusher_.Open() == 0)
                    pusher_opened_ = true;
                else
                    return;
            }
            if (rtsp_pusher_.PushVideoData((uint8_t*)data, size, type == K_VENC_I_FRAME, timestamp) == 0 &&
                !have_video_pts_) {
                printf("rtsp_pusher first video pts_us: %llu\n", (unsigned long long)timestamp);
                have_video_pts_ = true;
            }
        }
    }

    int Init(KdMediaInputConfig &config, k_vicap_mipi_lane_pref lane_pref, bool with_audio) {
        with_audio_ = with_audio;
        if(SENSOR_TYPE_MAX == config.sensor_type) {
            if (0 != media_.DetectSensor(&config.sensor_type, lane_pref))
            {
                printf("kd_sample_sensor_auto_detect failed\n");
                return -1;
            }
            else{
                printf("kd_sample_sensor_auto_detect success, detected sensor type: %d\n", config.sensor_type);
            }
        }

        if (media_.Init(config, lane_pref) < 0) return -1;
        if (media_.CreateAiAEnc(this) < 0) return -1;
        if (media_.CreateVcapVEnc(this) < 0) return -1;

        RtspPusherInitParam pusher_param;
        strcpy(pusher_param.sRtspUrl,g_rtsp_url.c_str());
        pusher_param.video_width = config.venc_width;
        pusher_param.video_height = config.venc_height;

        int ret = with_audio_ ? rtsp_pusher_.InitWithAudio(pusher_param)
                              : rtsp_pusher_.Init(pusher_param);
        if (ret != 0) return -1;
        return 0;
    }
    int DeInit() {
        Stop();
        media_.DestroyVcapVEnc();
        media_.DestroyAiAEnc();
        media_.Deinit();

        rtsp_pusher_.DeInit();

        return 0;
    }

    int Start() {
        if(started_) return 0;
        // Start encoder first to get SPS/PPS header (K_VENC_HEADER).
        // The rtsp_pusher will be opened in OnVEncData when the first
        // K_VENC_HEADER arrives, ensuring SPS/PPS is available for SDP.
        media_.StartAiAEnc();
        media_.StartVcapVEnc();
        started_ = true;
        return 0;
    }
    int Stop() {
        if (!started_) return 0;
        started_ = false;
        pusher_opened_ = false;
        have_video_header_ = false;
        have_audio_pts_ = false;
        have_video_pts_ = false;
        media_.StopVcapVEnc();
        media_.StopAiAEnc();
        rtsp_pusher_.Close();
        return 0;
    }

  private:
    //KdRtspServer rtsp_server_;
    KdRtspPusher   rtsp_pusher_;
    KdMedia media_;
    std::string stream_url_;
    std::atomic<bool> started_{false};
    std::atomic<bool> pusher_opened_{false};
    std::atomic<bool> have_video_header_{false};
    bool with_audio_{false};
    std::atomic<bool> have_audio_pts_{false};
    std::atomic<bool> have_video_pts_{false};
    uint8_t g711_buffer_backchannel[320];
    size_t backchannel_data_size = 0;
    uint64_t timestamp_backchanel;
};

int main(int argc, char *argv[]) {
    std::cout << "./rtsp_server -H to show usage" << std::endl;
    signal(SIGINT, sigHandler);
    signal(SIGPIPE, SIG_IGN);
    g_exit_flag.store(false);

    KdMediaInputConfig config;
    k_vicap_mipi_lane_pref lane_pref = VICAP_MIPI_LANE_PREF_ANY;
    bool with_audio = false;
    config.video_type = KdMediaVideoType::kVideoTypeH264;
    parse_config(argc, argv, config, lane_pref, with_audio);
    if (g_rtsp_url.empty()){
        Usage();
        return 0;
    }

    MyRtspServer *server = new MyRtspServer();
    if (!server || server->Init(config, lane_pref, with_audio) < 0) {
        std::cout << "KdRtspServer Init failed." << std::endl;
        return -1;
    }

    server->Start();

    while (!g_exit_flag) {
        std::this_thread::sleep_for(100ms);
    }

    server->Stop();
    server->DeInit();
    delete server;
    return 0;
}
