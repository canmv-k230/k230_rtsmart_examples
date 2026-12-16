/* Two-slot User Flash journal. All offsets are 32-bit words, little endian. */
#include "pdm_store.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "PDM store requires a little-endian host"
#endif

enum { WORDS = 512, COMMIT = 511, HEADER = 4 };
#define LEGACY 0x314d4450u /* PDM1 */
#define PDM2  0x324d4450u  /* factory profile */
#define MAGIC 0x334d4450u  /* PDM3: append 32 physical delay bytes */
#define SEAL  0xa55ac33cu

static uint32_t crc32(const void *buffer, size_t len)
{
    const uint8_t *p = buffer;
    uint32_t c = UINT32_MAX;
    while (len--) {
        c ^= *p++;
        for (int b = 0; b < 8; b++)
            c = (c >> 1) ^ (c & 1 ? 0xedb88320u : 0);
    }
    return ~c;
}

int pdm_calibration_id(const char *profile, unsigned mics, char id[42])
{
    char sn[33], mask[9], inv[9];
    int pos = 0;
    if ((mics != 16 && mics != 32) ||
        sscanf(profile, "V1:%32[A-Za-z0-9_-]:%8[0-9a-f]:%8[0-9a-f]:%n", sn, mask, inv, &pos) != 3 ||
        !pos || strlen(mask) != 8 || strlen(inv) != 8)
        return -EINVAL;
    uint32_t population = strtoul(mask, NULL, 16), invert = strtoul(inv, NULL, 16);
    if (!population || (invert & ~population) || (mics == 16 && population >> 16))
        return -EINVAL;
    const char *p = profile + pos;
    for (unsigned i = 0; i < mics; i++) {
        size_t n = strspn(p, "0123456789");
        if (!n || n > 4 || (n > 1 && *p == '0') || p[n] != (i + 1 == mics ? 0 : ','))
            return -EINVAL;
        unsigned q = strtoul(p, NULL, 10);
        if ((population >> i & 1) ? (q < 2048 || q > 8192) : q != 0)
            return -EINVAL;
        p += n + 1;
    }
    snprintf(id, 42, "%s-%08" PRIx32, sn, crc32(profile, strlen(profile)));
    return 0;
}

/* [magic, generation, info_len:factory_len:cal_len, CRC with this word zero, payload...].
 * Neither an uncommitted page nor a failed read may become a write target
 * by being mistaken for the newest record. */
static int read_slot(const struct pdm_store *s, int slot, struct pdm_record *r)
{
    unsigned base = slot * WORDS;
    uint32_t w[WORDS], seal;
    if (s->read(s->ctx, base + COMMIT, &seal))
        return -EIO;
    if (seal != SEAL)
        return -ENOENT;
    for (unsigned i = 0; i < HEADER; i++)
        if (s->read(s->ctx, base + i, &w[i]))
            return -EIO;
    if (w[0] != MAGIC && w[0] != PDM2 && w[0] != LEGACY)
        return -EBADMSG;
    unsigned cal = w[2] & 255, factory = (w[2] >> 8) & 255, info = w[2] >> 16;
    unsigned text = cal + factory + info;
    unsigned len = text + (w[0] == MAGIC ? sizeof(r->delay) : 0);
    if (info >= sizeof(r->info) || !len || (w[0] == LEGACY ? factory != 0 : !!cal != !!factory))
        return -EBADMSG;
    for (unsigned i = HEADER; i < HEADER + (len + 3) / 4; i++)
        if (s->read(s->ctx, base + i, &w[i]))
            return -EIO;
    uint32_t expected = w[3];
    w[3] = 0;
    const char *payload = (const char *)(w + HEADER);
    if (crc32(w, HEADER * 4 + len) != expected || memchr(payload, 0, text))
        return -EBADMSG;
    memset(r->delay, 0, sizeof(r->delay));
    if (w[0] == MAGIC) {
        memcpy(r->delay, payload + text, sizeof(r->delay));
        for (unsigned i = 0; i < sizeof(r->delay); i++)
            if (r->delay[i] > 63)
                return -EBADMSG;
    }
    memcpy(r->calibration, payload, cal);
    r->calibration[cal] = 0;
    memcpy(r->factory, payload + cal, factory);
    r->factory[factory] = 0;
    if (w[0] == LEGACY)
        strcpy(r->factory, r->calibration);
    memcpy(r->info, payload + cal + factory, info);
    r->info[info] = 0;
    r->generation = w[1];
    r->slot = slot;
    return 0;
}

int pdm_store_load(const struct pdm_store *s, struct pdm_record *r)
{
    struct pdm_record b = {0};
    memset(r, 0, sizeof(*r));
    r->slot = -1;
    int a_status = read_slot(s, 0, r), b_status = read_slot(s, 1, &b);
    if (a_status && a_status != -ENOENT && a_status != -EBADMSG)
        return a_status;
    if (b_status && b_status != -ENOENT && b_status != -EBADMSG)
        return b_status;
    if (a_status && b_status)
        return a_status == -ENOENT && b_status == -ENOENT ? 0 : -EBADMSG;
    if (!b_status && (a_status || b.generation - r->generation < 0x80000000u))
        *r = b;
    return 0;
}

static int verify(const struct pdm_store *s, unsigned addr, uint32_t expected)
{
    uint32_t value;
    return s->read(s->ctx, addr, &value) || value != expected ? -EIO : 0;
}

int pdm_store_save(const struct pdm_store *s, struct pdm_record *r, unsigned mics)
{
    char id[42];
    size_t cal = strnlen(r->calibration, sizeof(r->calibration));
    size_t info = strnlen(r->info, sizeof(r->info));
    int delayed = 0;
    for (unsigned i = 0; i < sizeof(r->delay); i++) {
        if (r->delay[i] > 63 || (i >= mics && r->delay[i]))
            return -EINVAL;
        delayed |= r->delay[i];
    }
    if ((mics != 16 && mics != 32) || cal >= sizeof(r->calibration) || info >= sizeof(r->info) ||
        (!cal && !info && !delayed && r->slot < 0) ||
        (cal && pdm_calibration_id(r->calibration, mics, id)))
        return -EINVAL;

    struct pdm_record old;
    int ret = pdm_store_load(s, &old);
    if (ret)
        return ret;
    if (old.slot != r->slot || old.generation != r->generation)
        return -ESTALE;
    const char *baseline = old.factory[0] ? old.factory : r->calibration;
    size_t factory = strlen(baseline);
    if (factory) {
        char original[42];
        if (!cal || pdm_calibration_id(baseline, mics, original) ||
            strlen(id) != strlen(original) || memcmp(id, original, strlen(id) - 8))
            return -EINVAL;
    }
    strcpy(r->factory, baseline);
    if (!strcmp(old.calibration, r->calibration) && !strcmp(old.info, r->info) &&
        !memcmp(old.delay, r->delay, sizeof(r->delay)))
        return 0;

    unsigned slot = old.slot == 0 ? 1 : 0, base = slot * WORDS;
    uint32_t w[WORDS] = {MAGIC, old.generation + 1, (uint32_t)(cal | (factory << 8) | (info << 16)), 0};
    char *payload = (char *)(w + HEADER);
    memcpy(payload, r->calibration, cal);
    memcpy(payload + cal, baseline, factory);
    memcpy(payload + cal + factory, r->info, info);
    memcpy(payload + cal + factory + info, r->delay, sizeof(r->delay));
    unsigned len = cal + factory + info + sizeof(r->delay);
    w[3] = crc32(w, HEADER * 4 + len);
    unsigned count = HEADER + (len + 3) / 4;

    // A missing commit marker alone does not establish ownership. Accept
    // our interrupted records or a uniformly blank page, never foreign data.
    uint32_t tag;
    if (s->read(s->ctx, base, &tag))
        return -EIO;
    if (tag != MAGIC && tag != PDM2 && tag != LEGACY) {
        if (tag && tag != UINT32_MAX)
            return -ENOTSUP;
        for (unsigned i = 1; i < WORDS; i++) {
            uint32_t word;
            if (s->read(s->ctx, base + i, &word))
                return -EIO;
            if (word != tag)
                return -ENOTSUP;
        }
    }
    if (s->erase(s->ctx, slot))
        return -EIO;
    uint32_t blank;
    if (s->read(s->ctx, base + COMMIT, &blank) || (blank && blank != UINT32_MAX))
        return -EIO;
    for (unsigned i = 0; i < count; i++)
        if (verify(s, base + i, blank))
            return -EIO;
    for (unsigned i = 0; i < count; i++)
        if (w[i] != blank && s->program(s->ctx, base + i, w[i]))
            return -EIO;
    for (unsigned i = 0; i < count; i++)
        if (verify(s, base + i, w[i]))
            return -EIO;
    if (s->program(s->ctx, base + COMMIT, SEAL) || verify(s, base + COMMIT, SEAL))
        return -EIO;
    r->slot = slot;
    r->generation = w[1];
    return 0;
}

static int snapshot_read(void *ctx, unsigned index, uint32_t *word)
{
    *word = ((const struct pdm_snapshot *)ctx)->words[index];
    return 0;
}

/* Unlike normal boot, upgrades cannot silently discard an unrecognized,
 * incomplete or damaged second page. GW1NR-9C erases to zero. */
static int validate_snapshot(const struct pdm_snapshot *image, unsigned mics, int *newest)
{
    struct pdm_store mem = {.ctx = (void *)image, .read = snapshot_read};
    char serial[34] = {0};
    uint32_t generation = 0;
    *newest = -1;
    for (int slot = 0; slot < 2; slot++) {
        const uint32_t *w = image->words + slot * WORDS;
        unsigned end = 0;
        if (w[COMMIT] == SEAL) {
            struct pdm_record record;
            if (read_slot(&mem, slot, &record))
                return -EBADMSG;
            for (unsigned i = mics; i < sizeof(record.delay); i++)
                if (record.delay[i])
                    return -EBADMSG;
            if (record.calibration[0]) {
                char active[42], factory[42];
                if (pdm_calibration_id(record.calibration, mics, active) ||
                    pdm_calibration_id(record.factory, mics, factory))
                    return -EBADMSG;
                active[strlen(active) - 9] = factory[strlen(factory) - 9] = 0;
                if (strcmp(active, factory) || (*serial && strcmp(serial, active)))
                    return -EBADMSG;
                strcpy(serial, active);
            }
            if (*newest < 0 || record.generation - generation < 0x80000000u) {
                *newest = slot;
                generation = record.generation;
            }
            end = HEADER + ((w[2] & 255) + ((w[2] >> 8) & 255) + (w[2] >> 16) + 3) / 4;
            if (w[0] == MAGIC)
                end += sizeof(record.delay) / 4;
        } else if (w[COMMIT])
            return -EBADMSG;
        for (unsigned i = end; i < COMMIT; i++)
            if (w[i])
                return -EBADMSG;
    }
    return 0;
}

int pdm_store_backup(const struct pdm_store *s, struct pdm_snapshot *image, unsigned mics)
{
    int newest;
    for (unsigned i = 0; i < 2 * WORDS; i++)
        if (s->read(s->ctx, i, &image->words[i]))
            return -EIO;
    return validate_snapshot(image, mics, &newest);
}

int pdm_store_recover(const struct pdm_store *s, const struct pdm_snapshot *image, unsigned mics)
{
    int newest;
    int ret = validate_snapshot(image, mics, &newest);
    if (ret)
        return ret;
    /* Preflight BOTH slots before erasing either. A previous interrupted
     * restore can leave an exact prefix followed by erased words. */
    int needs_write[2] = {0};
    for (unsigned i = 0; i < 2 * WORDS; i++) {
        uint32_t word;
        if (s->read(s->ctx, i, &word))
            return -EIO;
        if (word && (needs_write[i / WORDS] || word != image->words[i]))
            return -EEXIST;
        if (word != image->words[i])
            needs_write[i / WORDS] = 1;
    }
    if (newest < 0)
        return 0;
    for (int pass = 0; pass < 2; pass++) {
        unsigned slot = newest ^ pass, base = slot * WORDS;
        if (!needs_write[slot])
            continue;
        if (s->erase(s->ctx, slot))
            return -EIO;
        for (unsigned i = base; i < base + WORDS; i++)
            if (verify(s, i, 0))
                return -EIO;
        for (unsigned i = base; i < base + WORDS; i++) {
            uint32_t value = image->words[i];
            if (value && (s->program(s->ctx, i, value) || verify(s, i, value)))
                return -EIO;
        }
    }
    return 0;
}
