include ../../mkenv.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/toolchain_riscv64_musl.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/librtsmart_hal.mk

BUILD := $(SDK_RTSMART_BUILD_DIR)/examples/peripheral/pdm_array
BIN := $(RTT_PERIPHERAL_EXAMPLES_ELF_INSTALL_PATH)/pdm_array.elf
OBJ := $(BUILD)/pdm_array.o $(BUILD)/acceptance.o

CFLAGS := -march=rv64imafdcv -mabi=lp64d -mcmodel=medany -Os -std=gnu99
CFLAGS += $(LIB_CFLAGS) -Wall -Wextra -Werror -ffunction-sections -fdata-sections
LDFLAGS := -T $(SDK_RTSMART_SRC_DIR)/libs/mk/link.lds --static -Wl,--gc-sections $(LIB_LDFLAGS)

.PHONY: all probe flash-tool test-store clean distclean

all: $(BIN)

# Explicit fixture target only: bypasses the capture driver on the 01Studio.
probe: $(BUILD)/pdm_probe.elf
flash-tool: $(BUILD)/pdm_flash.elf

test-store:
	@mkdir -p $(BUILD)
	$(HOSTCC) -std=gnu99 -O2 -Wall -Wextra -Werror pdm_store.c test_store.c -o $(BUILD)/test_store
	$(BUILD)/test_store

HOSTCC ?= cc

$(BUILD)/pdm_flash.elf: $(BUILD)/pdm_flash.o $(BUILD)/pdm_store.o
	$(Q)$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@

$(BUILD)/pdm_probe.elf: $(BUILD)/pdm_probe.o
	$(Q)$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@

$(BIN): $(OBJ) $(lib_rtsmart_hal_lib_dir)/libpdm_array.a
	@mkdir -p $(@D)
	@echo "[LD] $@"
	$(Q)$(CC) $(CFLAGS) $(OBJ) $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@

$(BUILD)/%.o: %.c
	@mkdir -p $(@D)
	@echo "[CC] $@"
	$(Q)$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	@rm -f $(BIN) $(BUILD)/pdm_probe.elf $(BUILD)/pdm_flash.elf $(BUILD)/test_store

distclean: clean
	@rm -rf $(BUILD)

-include $(OBJ:.o=.d) $(BUILD)/pdm_probe.d $(BUILD)/pdm_flash.d $(BUILD)/pdm_store.d
