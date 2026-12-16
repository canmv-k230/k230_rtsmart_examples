#ifndef PDM_STORE_H
#define PDM_STORE_H

#include <stdint.h>

/* Exclusive access to two reserved 512-word slots. Callbacks return zero
 * only after the operation completes. No retries of destructive commands. */
struct pdm_store {
    void *ctx;
    int (*read)(void *ctx, unsigned index, uint32_t *value);
    int (*program)(void *ctx, unsigned index, uint32_t value);
    int (*erase)(void *ctx, unsigned slot);
};

struct pdm_record {
    char calibration[256]; /* canonical V1 profile, or empty */
    char factory[256];     /* first calibration, preserved by save */
    char info[1024];      /* optional board/fixture metadata */
    uint8_t delay[32];    /* physical PDM ticks, zero for unused mics */
    uint32_t generation;
    int slot;             /* -1 for unprovisioned */
};

/* Derive the SD profile ID, validating physical population, polarity and trims. */
int pdm_calibration_id(const char *profile, unsigned mics, char id[42]);
int pdm_store_load(const struct pdm_store *store, struct pdm_record *record);
/* Update the loaded record; stale generations are rejected. */
int pdm_store_save(const struct pdm_store *store, struct pdm_record *record, unsigned mics);

/* Exact 9C page images, including generations, metadata and commit markers. */
struct pdm_snapshot {
    uint32_t words[1024];
};
int pdm_store_backup(const struct pdm_store *store, struct pdm_snapshot *image, unsigned mics);
int pdm_store_recover(const struct pdm_store *store, const struct pdm_snapshot *image, unsigned mics);

#endif
