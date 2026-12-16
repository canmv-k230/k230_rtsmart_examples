#ifndef PDM_ACCEPTANCE_H
#define PDM_ACCEPTANCE_H

#include "drv_pdm_array.h"

int pdm_check_vectors(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const char *path);
int pdm_check_gain(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const drv_pdm_array_cfg_t *cfg);
int pdm_check_live(drv_pdm_array_inst_t dev, const drv_pdm_array_info_t *info, const drv_pdm_array_cfg_t *cfg,
                   uint32_t frames, uint32_t population);

#endif
