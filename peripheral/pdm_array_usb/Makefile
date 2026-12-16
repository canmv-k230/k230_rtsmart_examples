include ../../mkenv.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/toolchain_riscv64_musl.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/librtsmart_hal.mk

BUILD := $(SDK_RTSMART_BUILD_DIR)/examples/peripheral/pdm_array_usb
BIN := $(RTT_PERIPHERAL_EXAMPLES_ELF_INSTALL_PATH)/pdm_array_usb.elf
OBJ := $(BUILD)/pdm_array_usb.o $(BUILD)/pdm_store.o

CFLAGS := -march=rv64imafdcv -mabi=lp64d -mcmodel=medany -Os -std=gnu99
CFLAGS += $(LIB_CFLAGS) -Wall -Wextra -Werror -ffunction-sections -fdata-sections
LDFLAGS := -T $(SDK_RTSMART_SRC_DIR)/libs/mk/link.lds --static -Wl,--gc-sections $(LIB_LDFLAGS)

.PHONY: all clean distclean

all: $(BIN)

.PHONY: test-flash test-agc
HOSTCC ?= cc
HOST_CFLAGS := -std=gnu99 -O2 -Wall -Wextra -Werror
HAL_DRIVERS := ../../../libs/rtsmart_hal/drivers
test-agc:
	@mkdir -p $(BUILD)
	$(HOSTCC) $(HOST_CFLAGS) tests/agc.c -o $(BUILD)/test_agc
	$(BUILD)/test_agc

test-flash:
	@mkdir -p $(BUILD)
	$(HOSTCC) $(HOST_CFLAGS) -ffunction-sections -Wl,--gc-sections \
		-I$(HAL_DRIVERS)/pdm_array -I$(HAL_DRIVERS)/uart tests/flash_service.c \
		../pdm_array/pdm_store.c -o $(BUILD)/test_flash
	$(BUILD)/test_flash

$(BIN): $(OBJ) $(lib_rtsmart_hal_lib_dir)/libpdm_array.a
	@mkdir -p $(@D)
	@echo "[LD] $@"
	$(Q)$(CC) $(CFLAGS) $(OBJ) $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@

$(BUILD)/pdm_array_usb.o: pdm_array_usb.c
$(BUILD)/pdm_store.o: ../pdm_array/pdm_store.c
$(OBJ):
	@mkdir -p $(@D)
	@echo "[CC] $@"
	$(Q)$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	@rm -f $(BIN) $(BUILD)/test_flash $(BUILD)/test_agc

distclean: clean
	@rm -rf $(BUILD)

-include $(OBJ:.o=.d)
