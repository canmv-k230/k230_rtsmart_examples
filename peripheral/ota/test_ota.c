/* Copyright (c) 2025-2026, Canaan Bright Sight Co., Ltd
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */
#include "k230_ota.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OTA_DEFAULT_IMAGE "/data/ota_test.kota"
#define READ_CHUNK_SIZE   (64 * 1024)

static void print_usage(const char *prog)
{
    printf("Usage:\n");
    printf("  %s info                                Show OTA v2 slot & boot status\n", prog);
    printf("  %s confirm                             Confirm current TRIAL boot as GOOD\n", prog);
    printf("  %s rollback                            Rollback to peer GOOD slot\n", prog);
    printf("  %s fs-recover                          Finish/revert interrupted FS overlay updates\n", prog);
    printf("  %s reboot                              Flush OTA storage and reboot SoC\n", prog);
    printf("  %s set-pubkey <ecdsa-p256|rsa2048-pss|sm2> <key.bin>  (once per boot)\n", prog);
    printf("  %s [flash] <pkg.kota|img.kdimg> [--no-wdt] [--allow-spl] [--require-sig] [--allow-partial] [--fs-low-space]\n", prog);
}

static int parse_sig_algo(const char *s, k230_ota_sig_algo_t *out)
{
    if (strcmp(s, "ecdsa-p256") == 0) {
        *out = K230_OTA_SIG_ECDSA_P256;
        return 0;
    }
    if (strcmp(s, "rsa2048-pss") == 0) {
        *out = K230_OTA_SIG_RSA2048_PSS;
        return 0;
    }
    if (strcmp(s, "sm2") == 0) {
        *out = K230_OTA_SIG_SM2;
        return 0;
    }
    return -1;
}

static int cmd_info(void)
{
    k230_ota_info_t info;
    k230_ota_err_t err = k230_ota_get_info(&info);

    if (err != K230_OTA_OK) {
        fprintf(stderr, "[ota] get_info failed: %s (%d)\n", k230_ota_err_str(err), err);
        return -1;
    }

    uint8_t booted = info.booted_slot & 1, preferred = info.preferred_slot & 1;
    /* Confirmed: GOOD slot and not an unsettled FS-only trial boot (as ota.info() in modota.c) */
    int confirmed = info.slots[booted].state == K230_OTA_SLOT_GOOD &&
                    (info.fs_flags & K230_OTA_INFO_FLAG_FS_TRIAL_BOOT) == 0;
    /* Legacy SPL has no TRIAL state: a committed update shows as a GOOD preferred slot */
    int pending = preferred != booted &&
                  (info.slots[preferred].state == K230_OTA_SLOT_TRIAL ||
                   (info.legacy_spl && info.slots[preferred].state == K230_OTA_SLOT_GOOD));
    printf("OTA v2 Status:\n");
    printf("  meta_seq      : %llu (min_rollback=%u)\n",
           (unsigned long long)info.meta_seq, info.min_rollback_index);
    printf("  booted_slot   : %c (atag=%u, reason=%u, %s)\n",
           booted ? 'B' : 'A', info.atag_valid, info.boot_reason,
           confirmed ? "confirmed" : "NOT confirmed");
    printf("  target_slot   : %c\n", info.target_slot ? 'B' : 'A');
    printf("  preferred_slot: %c%s\n", preferred ? 'B' : 'A',
           pending ? " (update pending reboot)" : "");
    printf("  wdt0_armed    : %u (timeout=%us)\n", info.wdt0_armed, info.wdt_timeout_sec);
    if (info.fs_flags)
        printf("  fs_flags      : 0x%x%s%s%s\n", info.fs_flags,
               (info.fs_flags & K230_OTA_INFO_FLAG_FS_TRIAL) ? " (FS_TRIAL)" : "",
               (info.fs_flags & K230_OTA_INFO_FLAG_FS_REVERT) ? " (FS_REVERT)" : "",
               (info.fs_flags & K230_OTA_INFO_FLAG_FS_TRIAL_BOOT) ? " (FS_TRIAL_BOOT)" : "");
    if (info.legacy_spl)
        printf("  legacy_spl    : yes (SPL predates OTA v2: no trial boot / rollback)\n");
    for (int i = 0; i < 2; i++) {
        const uint8_t *m = info.slots[i].manifest_sha256;
        printf("  Slot %c        : state=%-5s ver=%u rb=%u tries=%u str='%.32s' manifest=%02x%02x%02x%02x..\n",
               i ? 'B' : 'A',
               k230_ota_slot_state_str(info.slots[i].state),
               info.slots[i].fw_version,
               info.slots[i].rollback_index,
               info.slots[i].tries_left,
               info.slots[i].fw_ver_str,
               m[0], m[1], m[2], m[3]);
    }
    return 0;
}

static int on_progress(const k230_ota_progress_t *prog, void *user_data)
{
    int *last_pct = (int *)user_data;
    int pct = 0;

    if (prog->total_size > 0)
        pct = (int)((prog->bytes_received * 100ULL) / prog->total_size);

    if (pct != *last_pct && (pct % 20 == 0 || pct == 100)) {
        *last_pct = pct;
        printf("[ota] stage=%u progress=%d%% (%llu/%llu B)\n",
               prog->stage, pct,
               (unsigned long long)prog->bytes_received,
               (unsigned long long)prog->total_size);
    }
    return 0; /* nonzero would cancel the update */
}

/* Subcommands without arguments: reject anything extra instead of ignoring it */
static int no_extra_args(int argc, char *argv[])
{
    if (argc > 2) {
        fprintf(stderr, "[ota] '%s' takes no arguments (got '%s')\n", argv[1], argv[2]);
        print_usage(argv[0]);
        return 0;
    }
    return 1;
}

int main(int argc, char *argv[])
{
    const char *image_path = OTA_DEFAULT_IMAGE;
    k230_ota_opts_t opts;
    k230_ota_commit_result_t res;
    k230_ota_err_t err;
    int last_pct = -1;

    if (argc >= 2) {
        if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[1], "info") == 0)
            return no_extra_args(argc, argv) ? cmd_info() : -1;
        if (strcmp(argv[1], "confirm") == 0) {
            if (!no_extra_args(argc, argv))
                return -1;
            err = k230_ota_confirm_boot();
            printf("[ota] confirm_boot: %s (%d)\n", k230_ota_err_str(err), err);
            return (err == K230_OTA_OK) ? 0 : -1;
        }
        if (strcmp(argv[1], "rollback") == 0) {
            if (!no_extra_args(argc, argv))
                return -1;
            err = k230_ota_rollback();
            printf("[ota] rollback: %s (%d)\n", k230_ota_err_str(err), err);
            return (err == K230_OTA_OK) ? 0 : -1;
        }
        if (strcmp(argv[1], "fs-recover") == 0) {
            if (!no_extra_args(argc, argv))
                return -1;
            err = k230_ota_fs_recover();
            printf("[ota] fs_recover: %s (%d)\n", k230_ota_err_str(err), err);
            return (err == K230_OTA_OK) ? 0 : -1;
        }
        if (strcmp(argv[1], "reboot") == 0) {
            if (!no_extra_args(argc, argv))
                return -1;
            printf("[ota] rebooting...\n");
            err = k230_ota_reboot();
            if (err != K230_OTA_OK)
                fprintf(stderr, "[ota] reboot failed: %s (%d)\n", k230_ota_err_str(err), err);
            return err == K230_OTA_OK ? 0 : -1;
        }
        if (strcmp(argv[1], "set-pubkey") == 0) {
            k230_ota_sig_algo_t algo;
            if (argc != 4 || parse_sig_algo(argv[2], &algo) != 0) {
                print_usage(argv[0]);
                return -1;
            }
            err = k230_ota_set_pubkey_file(algo, argv[3]);
            printf("[ota] set_pubkey(%s): %s (%d)\n", argv[2], k230_ota_err_str(err), err);
            return (err == K230_OTA_OK) ? 0 : -1;
        }
    }

    memset(&opts, 0, sizeof(opts));
    int arg_idx = 1;
    if (argc >= 2 && strcmp(argv[1], "flash") == 0)
        arg_idx = 2;
    /* Package path (OTA_DEFAULT_IMAGE only when nothing follows), then flags */
    if (argc > arg_idx) {
        if (argv[arg_idx][0] == '-') {
            fprintf(stderr, "[ota] expected a package path before the options (got '%s')\n", argv[arg_idx]);
            print_usage(argv[0]);
            return -1;
        }
        image_path = argv[arg_idx++];
    }

    for (int i = arg_idx; i < argc; i++) {
        if (strcmp(argv[i], "--no-wdt") == 0)
            opts.flags |= K230_OTA_FLAG_DISABLE_WDT;
        else if (strcmp(argv[i], "--allow-spl") == 0)
            opts.flags |= K230_OTA_FLAG_ALLOW_SPL;
        else if (strcmp(argv[i], "--require-sig") == 0)
            opts.flags |= K230_OTA_FLAG_REQUIRE_SIG;
        else if (strcmp(argv[i], "--allow-partial") == 0)
            opts.flags |= K230_OTA_FLAG_ALLOW_PARTIAL;
        else if (strcmp(argv[i], "--fs-low-space") == 0)
            opts.flags |= K230_OTA_FLAG_FS_LOW_SPACE;
        else {
            /* A mistyped flag (e.g. --require-sig) must not flash with weaker checks */
            fprintf(stderr, "[ota] unknown option or extra argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return -1;
        }
    }

    printf("[ota] Starting OTA v2 flash: pkg=%s flags=0x%x\n", image_path, opts.flags);
    err = k230_ota_apply_file(image_path, READ_CHUNK_SIZE, &opts,
                              on_progress, &last_pct, &res);
    if (err != K230_OTA_OK) {
        fprintf(stderr, "[ota] OTA failed: %s (%d)\n", k230_ota_err_str(err), err);
        return -1;
    }

    if (res.flags & K230_OTA_RESULT_FLAG_FS_STAGED)
        printf("[ota] FS overlay staged for first boot of slot %c\n", res.target_slot ? 'B' : 'A');
    if (res.flags & K230_OTA_RESULT_FLAG_SPL_SKIPPED)
        printf("[ota] warning: package SPL differs from the installed one and was skipped (use --allow-spl)\n");
    if (res.flags & K230_OTA_RESULT_FLAG_LEGACY_META)
        printf("[ota] warning: legacy SPL: slot %c boots without trial/rollback protection\n",
               res.target_slot ? 'B' : 'A');
    printf("[ota] OTA committed to slot %c (new fw_version=%u). Reboot and call 'confirm' after boot.\n",
           res.target_slot ? 'B' : 'A', res.new_fw_version);
    return 0;
}
