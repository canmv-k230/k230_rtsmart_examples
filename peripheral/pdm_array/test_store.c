/* Host-side failure injection; no SDK or board required. */
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "pdm_store.h"

struct fake {
    uint32_t mem[1024];
    int writes, fail_at, corrupt, unreadable;
};

static int fetch(void *ctx, unsigned addr, uint32_t *w)
{
    struct fake *f = ctx;
    assert(addr < 1024);
    *w = f->mem[addr];
    return f->unreadable;
}

static int program(void *ctx, unsigned addr, uint32_t w)
{
    struct fake *f = ctx;
    assert(addr < 1024 && f->mem[addr] == 0);
    if (++f->writes == f->fail_at)
        return -1;
    f->mem[addr] = w ^ (f->corrupt == f->writes);
    return 0;
}

static int erase(void *ctx, unsigned slot)
{
    struct fake *f = ctx;
    assert(slot <= 1);
    if (++f->writes == f->fail_at)
        return -1;
    memset(f->mem + slot * 512, 0, 2048);
    return 0;
}

int main(void)
{
    struct fake f = {0};
    struct pdm_store s = {&f, fetch, program, erase};
    struct pdm_record r, before;
    char id[42];
    /* Deployed PDM2 metadata-only page: generation 4, "rev=C". */
    f.mem[0] = 0x324d4450;
    f.mem[1] = 4;
    f.mem[2] = 5 << 16;
    f.mem[3] = 0xd1f25100;
    memcpy(f.mem + 4, "rev=C", 5);
    f.mem[511] = 0xa55ac33c;
    assert(!pdm_store_load(&s, &r) && r.generation == 4 && !r.delay[3]);
    r.delay[3] = 50;
    assert(!pdm_store_save(&s, &r, 16) && f.mem[512] == 0x334d4450);
    assert(!pdm_store_load(&s, &r) && r.delay[3] == 50 && !strcmp(r.info, "rev=C"));
    memset(&f, 0, sizeof(f));
    assert(!pdm_store_load(&s, &r) && r.slot == -1);
    assert(pdm_store_save(&s, &r, 16) == -EINVAL);
    r.delay[16] = 1;
    assert(pdm_store_save(&s, &r, 16) == -EINVAL && !f.writes);
    r.delay[16] = 0;
    r.delay[15] = 64;
    assert(pdm_store_save(&s, &r, 16) == -EINVAL && !f.writes);
    r.delay[15] = 63;
    assert(!pdm_store_save(&s, &r, 16));
    assert(!pdm_store_load(&s, &r) && r.delay[15] == 63);
    r.delay[15] = 0;
    assert(!pdm_store_save(&s, &r, 16));
    assert(!pdm_store_load(&s, &r) && !r.delay[15]);
    memset(&f, 0, sizeof(f));
    assert(!pdm_store_load(&s, &r));
    strcpy(r.calibration, "V1:SN7:0000ffbf:00000002:4096,4096,4096,4096,4096,4096,0,"
                          "4096,4096,4096,4096,4096,4096,4096,4096,4096");
    assert(!pdm_calibration_id(r.calibration, 16, id) && !strcmp(id, "SN7-9370cb95"));
    assert(pdm_store_save(&s, &r, 32) == -EINVAL && !f.writes);
    f.mem[500] = 0x1234;
    assert(pdm_store_save(&s, &r, 16) == -ENOTSUP && !f.writes);
    f.mem[500] = 0;
    assert(!pdm_store_save(&s, &r, 16) && r.generation == 1 && !r.slot);
    int writes = f.writes;
    assert(!pdm_store_save(&s, &r, 16) && f.writes == writes);
    before = r;
    struct fake start = f;
    strcpy(r.info, "rev=C");
    assert(!pdm_store_save(&s, &r, 16) && r.slot == 1 && r.generation == 2);
    assert(pdm_store_save(&s, &before, 16) == -ESTALE);
    assert(!pdm_store_load(&s, &r) && !strcmp(r.info, "rev=C"));
    assert(!strcmp(r.calibration, before.calibration));
    int last = f.writes;
    f.mem[512] ^= 1;
    assert(!pdm_store_load(&s, &r) && !r.slot);
    strcpy(r.info, "foreign header");
    assert(pdm_store_save(&s, &r, 16) == -ENOTSUP && f.writes == last);
    f.mem[512] ^= 1;
    f.mem[512 + 4] ^= 1;
    assert(!pdm_store_load(&s, &r) && !r.slot && !r.info[0]);
    f.mem[4] ^= 1;
    assert(pdm_store_load(&s, &r) == -EBADMSG);

    for (int i = writes + 1; i <= last; i++) {
        f = start;
        f.fail_at = i;
        r = before;
        strcpy(r.info, "rev=C");
        assert(pdm_store_save(&s, &r, 16) == -EIO);
        assert(!pdm_store_load(&s, &r) && r.generation == 1 && !r.slot && !r.info[0]);
    }
    f = start;
    f.corrupt = writes + 2;
    strcpy(r.info, "rev=C");
    assert(pdm_store_save(&s, &r, 16) == -EIO && !f.mem[1023]);
    f = start;
    f.unreadable = 1;
    assert(pdm_store_save(&s, &r, 16) == -EIO && f.writes == writes);

    memset(&f, 0, sizeof(f));
    assert(!pdm_store_load(&s, &r));
    memset(r.info, 'x', sizeof(r.info) - 1);
    r.delay[31] = 63;
    assert(!pdm_store_save(&s, &r, 32));
    strcpy(r.calibration, "V1:SN8:ffffffff:80000000:4096");
    for (int i = 1; i < 32; i++)
        strcat(r.calibration, ",4096");
    assert(!pdm_store_save(&s, &r, 32));
    assert(!pdm_store_load(&s, &r) && strlen(r.info) == 1023 && r.slot == 1);
    assert(!pdm_calibration_id(r.calibration, 32, id));
    assert(!strcmp(r.factory, r.calibration));
    before = r;
    r.calibration[3] = 'X';
    assert(pdm_store_save(&s, &r, 32) == -EINVAL);
    r = before;
    for (int i = 0; i < 4; ++i) {
        r.calibration[strlen(r.calibration)-1] = '0' + i;
        strcpy(r.factory, "ignored");
        assert(!pdm_store_save(&s, &r, 32));
        assert(!pdm_store_load(&s, &r) && !strcmp(r.factory, before.calibration));
        assert(strcmp(r.calibration, r.factory));
    }
    strcpy(r.calibration, r.factory);
    assert(!pdm_store_save(&s, &r, 32));
    assert(!pdm_store_load(&s, &r) && !strcmp(r.calibration, before.calibration));
    assert(!strcmp(r.info, before.info));
    struct pdm_snapshot image, check;
    assert(!pdm_store_backup(&s, &image, 32));
    assert(pdm_store_backup(&s, &check, 16) == -EBADMSG);
    memset(&f, 0, sizeof(f));
    check = image;
    check.words[4] ^= 1;
    assert(pdm_store_recover(&s, &check, 32) == -EBADMSG && !f.writes);
    f.mem[1022] = 1;
    assert(pdm_store_recover(&s, &image, 32) == -EEXIST && !f.writes);
    f.mem[1022] = 0;
    f.fail_at = 9;
    assert(pdm_store_recover(&s, &image, 32) == -EIO && !f.mem[511] && !f.mem[1023]);
    assert(pdm_store_backup(&s, &check, 32) == -EBADMSG);
    assert(!pdm_store_recover(&s, &image, 32));
    assert(!pdm_store_load(&s, &r) && r.delay[31] == 63);
    assert(!pdm_store_backup(&s, &check, 32) && !memcmp(&image, &check, sizeof(image)));
    writes = f.writes;
    assert(!pdm_store_recover(&s, &image, 32) && f.writes == writes);
    r.calibration[strlen(r.calibration)-4] = '9';
    assert(pdm_store_save(&s, &r, 32) == -EINVAL);
    puts("PASS: 16/32 profiles, metadata, CRC, write interruptions, stale and readback failures");
    return 0;
}
