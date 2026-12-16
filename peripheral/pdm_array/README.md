# PDM microphone array capture test

Captures from the Tang Nano 9K PDM microphone array through the
`drv_pdm_array` HAL, prints each channel's mean and range and the driver's
loss counters, and can save a `.pdmcap` file for the desktop capture GUI.

## Kernel configuration

Both PDM examples need the V4 HAL and kernel driver. Merge
`k230_rtsmart_lib!106` and `rtsmart!265` before the examples. The
`mpp_source.xml` CI manifest uses `main` for both dependencies and
overrides only the triggering project. For an earlier integration test,
pin all three revisions in the test manifest. Build both applications
with the matching kernel and deploy the V4 FPGA image.

Enable **Board Configuration → PDM microphone array on a QSPI bus**
(`BSP_USING_PDM_ARRAY`). The bus, pins and maximum SCK are set there, and
the pins are routed to the array at boot. The defaults match the 01Studio
wiring below. The array then appears as `/dev/pdm_array0`.

## CanMV K230 01Studio wiring

Power both boards off before wiring. Do not connect the boards' power rails.
Route SCK separately with a short ground return, away from the microphone
clock and data wires. Leave J5-12 through J5-15 and J5-17 unwired.
GPIO14-19 are 3.3 V on the 01Studio.

| Signal | Tang Nano 9K | K230 01Studio GPIO | K230 P1 header pin |
| --- | --- | --- | ---: |
| IO0 | J5-5 | GPIO16 | 19 |
| IO1 | J5-6 | GPIO17 | 21 |
| IO2 | J5-7 | GPIO18 | 22 |
| IO3 | J5-8 | GPIO19 | 27 |
| CS# | J5-9 | GPIO14 | 24 |
| FIFO_IRQ (optional) | J5-10 | GPIO47 | |
| RESET# (optional) | J5-11 | GPIO46 | |
| SCK | J5-16 | GPIO15 | 23 |
| GND | J6-23 | GND | 25 |

`FIFO_IRQ` (J5-10, FPGA pin 30) is optional. Without it, leave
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

The FPGA's host reset (J5-11, FPGA pin 33, active low) is optional too. Wire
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
in [`../pdm_array_usb/host`](../pdm_array_usb/host/README.md) (`pdm_capture_gui.py`, or
`pdm_capture.py export` for WAV).

## Native acceptance

Stop the USB capture server before testing. The following modes check the
FPGA-to-K230 path without streaming PCM to a host:

```sh
./pdm_array.elf -T /tmp/pdm16.bin
./pdm_array.elf -P 0xffbf -m 0xffff -r 48000 -f s24 -n 28800000
```

`-T` requires a 9C diagnostic SRAM image and matching vectors. In the FPGA
project run `make gowin-diag TARGET=gw1nr_9c_16mic` and
`python3 tools/pdm_board_vectors.py --mics 16 build/pdm16.bin`. Select
32 for both options on a 32-slot build. This checks 50 configurations
against the generated HAL bytes, including gain readback and repeated
start/stop. Restore the production bitstream before the live test.

`-P` specifies the expected physical population (here mic 6 is absent).
The density scan flags suspect inputs, not definitive electrical faults.
By default the expected microphones are enabled; `-m` optionally overrides
the stream mask. The example checks all slots for ten minutes, across
the FPGA frame index wrap. No recording is saved. The test reports
clipping separately from CRC, order, missing-frame and overflow failures.

For normal RAM recordings, `-D 0/1/2/3` selects bypass/10/20/80 Hz.
For example, `./pdm_array.elf -m 0xffbf -r 48000 -f s24 -D 1 -n 96000`.
The printed mean and AC RMS exclude the first 250 ms on recordings of
at least one second. AC here is full-band after mean removal, relative
to 8,000,000 on the V3 24-bit scale. Saved PCM includes the settling interval.

### 01Studio fixture only

`make flash-tool` builds the separate `pdm_flash.elf` in the example build
directory. It uses the same raw 10 MHz link as the probe, not the kernel
capture driver. Use a fresh Gowin 9C image with DIAG_CAPS bit 8, the USB
server stopped and the device closed. Reserve User Flash pages 36/37
exclusively before writing. Do not run it before a first-command test.

| Command | Effect |
|---|---|
| `pdm_flash.elf show` | Read slot (-1 if unprovisioned), generation, profile ID and board info. |
| `pdm_flash.elf save SN-CRC32` | Import a checked V1 profile from `/sdcard/pdm_SN-CRC32.cal` using its actual ID; keep board info. |
| `pdm_flash.elf set-info rev=C` | Write board metadata (up to 1023 bytes); keep any calibration. |
| `pdm_flash.elf export` | Recover the current profile to SD; refuses to overwrite an existing file. |

Only save and set-info change User Flash. They write the inactive slot,
verify before committing and skip unchanged contents. The erase target
must be uniformly blank or have a PDM1/PDM2/PDM3 header. PDM3 adds a
32-byte physical delay table, preserved across profile updates. Keep a separate
backup before FPGA programming. The first calibration becomes the factory
baseline. The fixture does not change live gains; the USB capture server
defaults to automatic board calibration. `make test-store` runs host
fault-injection tests without hardware.

`make probe` builds `pdm_probe.elf` in the example build directory.
`--delay` requires a diagnostic image with physical delay and remapping.
It checks all 64 taps using a 1 kHz digital source, CRC and frame indices. Use
only with the 01Studio wiring above, a freshly reloaded 9C image and
`/dev/pdm_array0` closed. Run it **before any driver open**.

`pdm_probe.elf --gain` requires the 16-slot 9C diagnostic image with
gain ramp, mask, PCM16 and drop counter enabled. At 48 kHz it compares
every PCM word with the internal digital ramp after a synchronized gain
step or 64/256/1024-frame transition. It checks both wire widths, all
16 slots and the sparse CH1/CH15 mask. No microphone signal is used.
The probe accesses QSPI directly; it does not test the kernel gain ioctl.

For the HAL and kernel path, stop the server, load the same diagnostic
image and run `/sdcard/app/examples/peripheral/pdm_array.elf -G -r 48000 -f s24`.
Repeat at 8000, 16000, 24000, 32000 and 48000 Hz with s16, s24 and s32.
Each run swaps physical mics 1 and 15, checks one continuous 16-slot
stream through a step and 64/256/1024-frame ramps, and requires exact
samples, committed target readback and busy rejection. The 256-frame
case uses the default setter. Expect `PASS: HAL gain`. Rebuild and deploy
the kernel and both PDM applications together when the ioctl layout changes.

For a cold-start check, record the actual FPGA power cycle externally.
With the capture server stopped, run `/sdcard/app/pdm_probe.elf --first-only`
as the first QSPI access. The read-only mode prints three raw DEVICE_ID
replies (each must be `00 00 d1`) and checks geometry and reset defaults.
A later success cannot excuse a missed first edge. A reload or a host reset
alone is not a cold power cycle. Keep the transcript and power-event reference
for [`pdm_production.py`](../pdm_array_usb/host/README.md#production-record).

Run the default probe separately after a fresh reload. It accesses
QSPI directly at 10 MHz, checks the first command, error responses and
page isolation, then deliberately fills the FIFO at 8 kHz, two channels.
It aborts a two-frame burst one CRC byte early, checks replay and the
CRC of every queued frame, compares the index jump to DROP_COUNT and
checks that STOP clears the overrun and FIFO. With DIAG_CAPS bit 10
it checks that two STOPs preserve the drop count and FIFO peak until
START; otherwise both counters must clear at STOP. Reload after failure.

If the kernel logs `corrupted reply` and the read fails with a protocol
error, the host samples the FPGA's reply too early. Set the bus RX sample
delay, `RT_SPI1_RXSD` (1 on the wiring above), as described under Link
timing in the driver's README.
