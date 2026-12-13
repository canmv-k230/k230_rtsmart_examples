# PDM microphone array capture test

Captures from the Tang Nano 9K PDM microphone array through the
`drv_pdm_array` HAL, prints each channel's mean and range and the driver's
loss counters, and can save a `.pdmcap` file for the desktop capture GUI.

## Kernel configuration

Enable **Board Configuration → PDM microphone array on a QSPI bus**
(`BSP_USING_PDM_ARRAY`). The bus, pins and maximum SCK are set there, and
the pins are routed to the array at boot. The defaults match the 01Studio
wiring below. The array then appears as `/dev/pdm_array0`.

## CanMV K230 01Studio wiring

Power both boards off before wiring. Do not connect the boards' power rails.
Keep SCK short and away from the microphone clock wire. GPIO14-19 are 3.3 V
on the 01Studio.

| Signal | Tang Nano 9K | K230 01Studio GPIO | K230 P1 header pin |
| --- | --- | --- | ---: |
| CS# | J5-15 | GPIO14 | 24 |
| SCK | J5-16 | GPIO15 | 23 |
| IO0 | J5-5 | GPIO16 | 19 |
| IO1 | J5-6 | GPIO17 | 21 |
| IO2 | J5-7 | GPIO18 | 22 |
| IO3 | J5-8 | GPIO19 | 27 |
| GND | J6-23 | GND | 25 |

`FIFO_IRQ` (J5-1, FPGA pin 38) is optional. Without it, leave
`BSP_PDM_ARRAY_IRQ_PIN` at -1 and the driver polls the FIFO. With it, wire it
to a free 3.3 V GPIO and set that GPIO number, for example
`BSP_PDM_ARRAY_IRQ_PIN=47` (bank IO38-49, 3.3 V on the 01Studio). The FPGA
then sends a 1 us pulse when its FIFO reaches the watermark (by default half
full), and the driver also drains it halfway between the watermark and a full
FIFO if no pulse comes. So a broken `FIFO_IRQ` wire loses no frames, but it
shows in the FIFO peak: run `pdm_array.elf -r 8000`. With the interrupt
arriving the peak stays at the watermark (256 of 512 frames with 16 mics, 128
of 256 with 32); near halfway to the depth (384 of 512, or 192 of 256), the
pulses are not arriving.

The FPGA's host reset (J5-2, FPGA pin 37, active low) is optional too. Wire
it to a free 3.3 V GPIO and set `BSP_PDM_ARRAY_RESET_PIN`, for example 46
(PWM2 on the 01Studio header). The driver holds it high and pulses it low
for 1 ms each time `/dev/pdm_array0` is opened, so every session starts from
a reset FPGA. The FPGA ignores pulses shorter than about 5 us, and keeps
running with the pin unwired.

## Build and run

Enable `CONFIG_RTSMART_PERIPHERAL_ENABLE_PDM_ARRAY` under peripheral
examples, or build the HAL and example directly:

```sh
make -C src/rtsmart/libs/rtsmart_hal/drivers/pdm_array
make -C src/rtsmart/examples/peripheral/pdm_array
```

From the RT-Smart shell:

```sh
./pdm_array.elf
./pdm_array.elf -r 48000 -f s32 -n 48000 -o /sdcard/snapshot.pdmcap
./pdm_array.elf -m 0xff
./pdm_array.elf -m 0xff -n 80000 -w /sdcard/take1_mic
```

`-w` splits the interleaved capture into one mono WAV file per enabled mic
(`/sdcard/take1_mic00.wav` ... `take1_mic07.wav` above). The HAL returns
interleaved frames, like ALSA's `snd_pcm_readi()` and ESP-IDF I2S reads;
`extract_channel()` and `save_wavs()` in `pdm_array.c` show how to split
them, the way the MATRIX HAL's recording example writes one file per
channel. `s16` gives 16-bit WAV files, `s24` 24-bit and `s32` 32-bit.

`-n` counts the frames delivered. A read ends where frames were lost, and
the frame index it reports places the next frames after the gap: the
`.pdmcap` holds one run of frames per stretch without loss, and the WAV
files run from START with lost frames as silence.

The test passes when no frame was lost. Open a `.pdmcap` with the host tools
in [`../pdm_array_usb`](../pdm_array_usb/README.md) (`pdm_capture_gui.py`, or
`pdm_capture.py export` for WAV).

If the kernel logs `corrupted reply` and the read fails with a protocol
error, the host samples the FPGA's reply too early. Set the bus RX sample
delay, `RT_SPI1_RXSD` (1 on the wiring above), as described under Link
timing in the driver's README.
