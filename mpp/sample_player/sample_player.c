#include "kplayer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop_player = 0;

static void sig_handler(int sig)
{
    (void)sig;
    g_stop_player = 1;
}

static k_s32 player_event_cb(K_PLAYER_EVENT_E enEvent, void *pData)
{
    (void)pData;
    if (enEvent == K_PLAYER_EVENT_EOF)
    {
        g_stop_player = 1;
    }
    return 0;
}

static void print_usage(const char *prog)
{
    printf("Usage: %s <*.mp4> <connector_type> [--seek-ms <ms>] [--speed <1|2|4>]\n", prog);
    printf("  connector_type: run `list_connector` to see supported types\n");
    printf("  Interactive keys during playback:\n");
    printf("    f / ] : fast-forward +5s      F : fast-forward +30s\n");
    printf("    b / [ : rewind -5s            B : rewind -30s\n");
    printf("    1/2/4 : set playback speed (1x/2x/4x)\n");
    printf("    p     : pause / resume        g : show progress        q : quit\n");
}

int main(int argc, char *argv[])
{
#if 1
    k_bool paused = K_FALSE;
    k_u64 initial_seek_ms = 0;
    k_bool has_initial_seek = K_FALSE;
    k_u32 initial_speed = 1;

    signal(SIGINT, sig_handler);

    if (argc < 3) {
        print_usage(argv[0]);
        return 0;
    }

    printf("file pathname:%s\n",argv[1]);
    int connect_type = atoi(argv[2]);
    printf("connector type:%d\n",connect_type);

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--seek-ms") == 0 && i + 1 < argc) {
            initial_seek_ms = strtoull(argv[++i], NULL, 10);
            has_initial_seek = K_TRUE;
        } else if (strcmp(argv[i], "--speed") == 0 && i + 1 < argc) {
            initial_speed = (k_u32)atoi(argv[++i]);
            if (initial_speed != 1 && initial_speed != 2 && initial_speed != 4) {
                printf("Error: --speed must be 1, 2, or 4\n");
                return 1;
            }
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    kd_player_init(K_TRUE);

    kd_player_set_connector_type(connect_type);

    kd_player_regcallback(player_event_cb,NULL);

    if (kd_player_setdatasource(argv[1]) != K_SUCCESS || kd_player_start() != K_SUCCESS) {
        kd_player_deinit(K_TRUE);
        return 1;
    }
    if (has_initial_seek)
        kd_player_seek(initial_seek_ms);
    if (initial_speed != 1)
        kd_player_set_speed(initial_speed);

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

    printf("Controls: f(+5s) b(-5s) F(+30s) B(-30s) 1/2/4(speed) p(pause) g(progress) q(quit)\n");
    fflush(stdout);
    while (!g_stop_player) {
        fd_set rfds;
        struct timeval tv = { .tv_sec = 0, .tv_usec = 100000 };
        FD_ZERO(&rfds);
        FD_SET(STDIN_FILENO, &rfds);
        int ready = select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv);
        if (ready > 0 && FD_ISSET(STDIN_FILENO, &rfds)) {
            char ch = 0;
            ssize_t n = read(STDIN_FILENO, &ch, 1);
            if (n <= 0) {
                usleep(50000);
                continue;
            }
            switch (ch) {
            case 'f':
            case ']':
                if (kd_player_seek_relative(5000) != K_SUCCESS) {
                    printf("[player] seek rejected\n");
                    fflush(stdout);
                }
                break;
            case 'F':
                if (kd_player_seek_relative(30000) != K_SUCCESS) {
                    printf("[player] seek rejected\n");
                    fflush(stdout);
                }
                break;
            case 'b':
            case '[':
                if (kd_player_seek_relative(-5000) != K_SUCCESS) {
                    printf("[player] seek rejected\n");
                    fflush(stdout);
                }
                break;
            case 'B':
                if (kd_player_seek_relative(-30000) != K_SUCCESS) {
                    printf("[player] seek rejected\n");
                    fflush(stdout);
                }
                break;
            case '1':
                if (kd_player_set_speed(1) != K_SUCCESS) {
                    printf("[player] speed rejected\n");
                    fflush(stdout);
                }
                break;
            case '2':
                if (kd_player_set_speed(2) != K_SUCCESS) {
                    printf("[player] speed rejected\n");
                    fflush(stdout);
                }
                break;
            case '4':
                if (kd_player_set_speed(4) != K_SUCCESS) {
                    printf("[player] speed rejected\n");
                    fflush(stdout);
                }
                break;
            case 'p':
            case ' ':
                paused = !paused;
                if (paused) {
                    kd_player_pause();
                    printf("[player] paused\n");
                } else {
                    kd_player_resume();
                    printf("[player] resumed\n");
                }
                fflush(stdout);
                break;
            case 'g': {
                K_PLAYER_PROGRESS_INFO info = {0};
                if (kd_player_get_progress(&info) == K_SUCCESS) {
                    printf("[player] progress: %llu / %llu ms\n",
                           (unsigned long long)info.cur_time,
                           (unsigned long long)info.total_time);
                    fflush(stdout);
                }
                break;
            }
            case 'q':
            case 'Q':
                g_stop_player = 1;
                break;
            default:
                break;
            }
        }
    }
    if (tty_raw)
        tcsetattr(STDIN_FILENO, TCSANOW, &old_tty);
    kd_player_stop();
    kd_player_deinit(K_TRUE);
#else
    if (argc < 2) {
        printf("Usage: ./%s <*.mp4> \n",argv[0]);
        return 0;
    }

    #if 1
    kd_player_init(K_TRUE);
    kd_picture_init();

    printf("==========show next \n");
    kd_picture_show("/clip/snapshot/stay_0.jpg");
    sleep(5);
    printf("==========show next \n");
    kd_picture_show("/clip/snapshot/stay_1.jpg");
    sleep(5);
    printf("==========show next \n");
    kd_picture_show("/clip/snapshot/stay_2.jpg");
    sleep(5);
    //kd_picture_show("/clip/snapshot/1.jpg");
    sleep(1000);
    #else

    showpicture("/clip/snapshot/stay_0.jpg");
    showpicture("/clip/snapshot/stay_1.jpg");
    showpicture("/clip/snapshot/stay_2.jpg");
    #endif
#endif

    return 0;
}
