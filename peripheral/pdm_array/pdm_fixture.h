/* 01Studio factory tools only. Default link; /dev/pdm_array0 closed. */
#ifndef PDM_FIXTURE_H
#define PDM_FIXTURE_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "drv_spi.h"

static int transfer(drv_spi_inst_t bus, uint8_t opcode, uint32_t arg, uint8_t expect, uint8_t *rx, int len)
{
    struct rt_qspi_message m = {0};
    memset(rx, 0, len);
    m.parent.recv_buf = rx;
    m.parent.length = len;
    m.parent.cs_take = m.parent.cs_release = 1;
    m.instruction.content = opcode;
    m.instruction.size = 8;
    m.instruction.qspi_lines = 1;
    m.address.content = arg;
    m.address.size = opcode == 0x20 ? 8 : opcode == 0x21 ? 24 : 16;
    m.address.qspi_lines = 1;
    m.dummy_cycles = 4;
    m.qspi_data_lines = 4;
    int n = drv_spi_transfer_message(bus, &m);
    if (n != len || rx[0] != expect) {
        printf("op=%02x arg=%06x bytes=%d response=%02x expected=%02x\n", opcode, arg, n, rx[0], expect);
        return -1;
    }
    return len == 1 ? 0 : rx[1] << 8 | rx[2];
}

static int request(drv_spi_inst_t bus, uint8_t opcode, uint32_t arg, uint8_t expect)
{
    uint8_t rx[3];
    return transfer(bus, opcode, arg, expect, rx, opcode == 0x21 ? 1 : 3);
}

static int reg_read(drv_spi_inst_t bus, unsigned reg)
{
    return request(bus, 0x20, reg, 0);
}

static int reg_write(drv_spi_inst_t bus, unsigned reg, unsigned value, uint8_t code)
{
    return request(bus, 0x21, reg << 16 | value, code);
}

#endif
