include ../../mkenv.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/toolchain_riscv64_musl.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/librtsmart_hal.mk

BUILD := $(SDK_RTSMART_BUILD_DIR)/examples/peripheral/pdm_array_usb
BIN := $(RTT_PERIPHERAL_EXAMPLES_ELF_INSTALL_PATH)/pdm_array_usb.elf
OBJ := $(BUILD)/pdm_array_usb.o

CFLAGS := -march=rv64imafdcv -mabi=lp64d -mcmodel=medany -Os -std=gnu99
CFLAGS += $(LIB_CFLAGS) -Wall -Wextra -Werror -ffunction-sections -fdata-sections
LDFLAGS := -T $(SDK_RTSMART_SRC_DIR)/libs/mk/link.lds --static -Wl,--gc-sections $(LIB_LDFLAGS)

.PHONY: all clean distclean

all: $(BIN)

$(BIN): $(OBJ)
	@mkdir -p $(@D)
	@echo "[LD] $@"
	$(Q)$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@

$(OBJ): pdm_array_usb.c
	@mkdir -p $(@D)
	@echo "[CC] $@"
	$(Q)$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	@rm -f $(BIN)

distclean: clean
	@rm -rf $(BUILD)

-include $(OBJ:.o=.d)
