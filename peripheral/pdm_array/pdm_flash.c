/* Standalone factory tool. Stop other QSPI users and use the reset link. */
#include <inttypes.h>
#include <unistd.h>

#include "pdm_fixture.h"
#include "pdm_store.h"

enum { PAGE = 0xff, INDEX = 0x80, LO, HI, CMD, KEY = 0x5a3c, READ_WORD = 1,
       PROGRAM = 0xc302, ERASE = 0xc303 };

static int ready(drv_spi_inst_t bus)
{
    for (int i = 0; i < 300; i++) {
        int status = reg_read(bus, CMD);
        if (status != 1)
            return status == 0 ? 0 : -1;
        usleep(1000);
    }
    puts("User Flash timeout");
    return -1;
}

static int checked(drv_spi_inst_t bus, unsigned reg, unsigned value)
{
    return reg_write(bus, reg, value, 0) || reg_read(bus, reg) != (int)value;
}

static int flash_read(void *bus, unsigned index, uint32_t *value)
{
    if (checked(bus, INDEX, index) || reg_write(bus, CMD, READ_WORD, 0) || ready(bus))
        return -1;
    int lo = reg_read(bus, LO), hi = reg_read(bus, HI);
    if (lo < 0 || hi < 0)
        return -1;
    *value = ((uint32_t)hi << 16) | (unsigned)lo;
    return 0;
}

static int execute(drv_spi_inst_t bus, unsigned op)
{
    return reg_write(bus, CMD, KEY, 0) || reg_write(bus, CMD, op, 0) || ready(bus);
}

static int flash_program(void *bus, unsigned index, uint32_t value)
{
    return checked(bus, INDEX, index) || checked(bus, LO, value & 0xffff) ||
           checked(bus, HI, value >> 16) || execute(bus, PROGRAM);
}

static int flash_erase(void *bus, unsigned slot)
{
    return checked(bus, INDEX, slot * 512) || execute(bus, ERASE);
}

static int import_cal(const char *id, char *cal, unsigned mics)
{
    char path[80], actual[42];
    if (strlen(id) > 41 || id[strspn(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")])
        return -1;
    snprintf(path, sizeof(path), "/sdcard/pdm_%s.cal", id);
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    size_t n = fread(cal, 1, 256, f);
    int bad = ferror(f) || n == 256 || memchr(cal, 0, n);
    if (fclose(f) || bad)
        return -1;
    cal[n] = 0;
    return pdm_calibration_id(cal, mics, actual) || strcmp(actual, id);
}

static int export_cal(const char *id, const char *cal)
{
    char path[80];
    snprintf(path, sizeof(path), "/sdcard/pdm_%s.cal", id);
    FILE *f = fopen(path, "wbx"); /* never replace an existing profile */
    if (!f)
        return -1;
    int bad = fputs(cal, f) < 0;
    if (fclose(f) || bad) {
        remove(path);
        return -1;
    }
    return 0;
}

static int run(const struct pdm_store *store, unsigned mics, char **args)
{
    struct pdm_record r;
    char id[42] = "-";
    int rc = pdm_store_load(store, &r);
    if (rc)
        return rc;
    if (r.calibration[0] && pdm_calibration_id(r.calibration, mics, id)) {
        puts("Invalid profile or wrong FPGA slot count");
        return -1;
    }
    if (!strcmp(args[1], "save")) {
        if (import_cal(args[2], r.calibration, mics)) {
            puts("Missing or invalid SD calibration, ID or slot count");
            return -1;
        }
        strcpy(id, args[2]); /* import_cal validated the complete ID */
    } else if (!strcmp(args[1], "set-info")) {
        if (strlen(args[2]) >= sizeof(r.info))
            return -1;
        strcpy(r.info, args[2]);
    } else if (!strcmp(args[1], "export")) {
        if (!r.calibration[0] || export_cal(id, r.calibration)) {
            puts("No calibration, SD error or profile already exists");
            return -1;
        }
    }
    if (!strcmp(args[1], "save") || !strcmp(args[1], "set-info")) {
        rc = pdm_store_save(store, &r, mics);
        if (rc)
            return rc;
    }
    printf("slot=%d generation=%" PRIu32 " calibration=%s info=%s\n", r.slot, r.generation, id, r.info);
    return 0;
}

int main(int argc, char **argv)
{
    if (!((argc == 2 && (!strcmp(argv[1], "show") || !strcmp(argv[1], "export"))) ||
          (argc == 3 && (!strcmp(argv[1], "save") || !strcmp(argv[1], "set-info"))))) {
        puts("pdm_flash.elf show | export | save SN-CRC32 | set-info TEXT");
        return 1;
    }
    drv_spi_inst_t bus = NULL;
    if (drv_spi_inst_create(1, true, SPI_HAL_MODE_0, 10000000, 8, 14, 4, &bus))
        return 1;
    struct pdm_store store = {bus, flash_read, flash_program, flash_erase};
    int rc = -1;
    if (reg_read(bus, 0) != 0xd1 || reg_read(bus, 1) != 4 || reg_read(bus, 0x20) != 0)
        goto out;
    int caps = reg_read(bus, 9), mics = reg_read(bus, 2), page = reg_read(bus, PAGE);
    int pages = reg_read(bus, 0xfe);
    if (caps < 0 || (caps & 0x140) != 0x140 || (mics != 16 && mics != 32) || page < 0 || page > 15 ||
        reg_read(bus, 0xfd) != 0x1040 || pages < 0 || !(pages & 2))
        goto out;
    if (!checked(bus, PAGE, 1) && !ready(bus))
        rc = run(&store, mics, argv);
    if (checked(bus, PAGE, page))
        rc = -1;
out:
    drv_spi_inst_destroy(&bus);
    if (rc)
        printf("Flash command failed (%d); check stopped 9C image, default link and record integrity\n", rc);
    return rc != 0;
}
