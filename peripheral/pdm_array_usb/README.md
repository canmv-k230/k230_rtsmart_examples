# PDM microphone array USB capture server

Serves the Tang Nano 9K PDM microphone array to a desktop over the K230's
USB serial port (`/dev/ttyGS0`). The desktop tools that record from it are
in [`host/`](host/README.md); they find the K230 by its USB ID (1209:ABD1).

| Path | Runs on | Purpose |
| --- | --- | --- |
| `pdm_array_usb.c` | K230 | The capture server, `pdm_array_usb.elf` |
| `pdm_agc.h` | K230 | Linked peak control, shared with `../pdm_array/pdm_probe.c` |
| `tests/` | build host | C regression tests of the server code (`make test-agc test-flash`) |
| [`host/`](host/README.md) | desktop | Recorder, GUI, analysis, calibration, production and hardware tests |

The K230's high-speed USB link carries every mic at full rate, so `stream`
records all 32 mics at 48 kHz in 32-bit (6.1 MB/s) without gaps.
`snapshot` records into K230 RAM, 16 MB by default (2.7 s of all 32 mics
at 48 kHz in 32-bit), more with `--ram-mb`, then uploads it.

## Requirements

- A kernel with `BSP_USING_PDM_ARRAY` and the array wired as described in
  [`../pdm_array/README.md`](../pdm_array/README.md); check it with
  `pdm_array.elf` first.
- A USB device configuration with CDC, which provides `/dev/ttyGS0`.
  The RT-Smart-only images (`k230_rtos_*_defconfig`) leave it free. On a
  CanMV MicroPython image the IDE owns that port.
- Enable `CONFIG_RTSMART_PERIPHERAL_ENABLE_PDM_ARRAY_USB` under peripheral
  examples, or build it directly:

```sh
make -C src/rtsmart/libs/rtsmart_hal/drivers/pdm_array
make -C src/rtsmart/examples/peripheral/pdm_array_usb
```

- On the desktop, Python 3 and the tools in [`host/`](host/README.md#requirements).

## Run the server

On the K230 shell:

```sh
/sdcard/app/examples/peripheral/pdm_array_usb.elf &
/sdcard/app/examples/peripheral/pdm_array_usb.elf --ram-mb 64 &   # longer snapshots
```

`--ram-mb N` sets the snapshot RAM limit (default 16 MB, which fits a K230D
with 128 MB in all); a snapshot takes less if the heap has less, and `info`
reports what it can get. A stream needs far less: its history ring for
`resend` holds about 1 s, at most 4 MB.

It serves until killed. One server per port: two would split the host's
bytes between them, so a stop request could reach the wrong one. A second
copy says `another pdm_array_usb.elf is already serving /dev/ttyGS0 (see
list_process)` and exits; the lock (`/tmp/pdm_array_usb.lock`) goes with the
process.

## Bandwidth and memory

The host tools plan for 24 MB/s of `D` data (75% of the 32 MB/s measured
to a Windows host) and 16 MB of snapshot RAM, then take both from the
capturer's `info` (`link_bytes_per_s`, `ram_bytes`). Every configuration
fits live: the largest, 32 mics at 48 kHz in 32-bit, needs 6.1 MB/s.

- `stream` forwards the selected mics as they arrive. The driver's capture
  buffer (`BSP_PDM_ARRAY_BUFFER_MS`, default 200 ms) and the FPGA FIFO
  absorb USB stalls; longer stalls lose frames, counted as `fpga_dropped`
  or `buffer_dropped`.
- `snapshot` records into K230 RAM, then uploads at the link's full rate.
  The K230 keeps the snapshot until the next capture, so the tools can ask
  again for frames that USB lost on the way.

## Gain

The FPGA applies each mic's unsigned Q4.12 gain before rounding and
saturating to the selected signed PCM range.
4096 is 0 dB, 0 mutes, 8192 is +6.02 dB and 65535
(x15.99976) is +24.08 dB, the most; dB = 20 log10(G / 4096). A gain above
0 dB lifts quiet signals clear of the 16-bit format's rounding, and a few
tenths of a dB match mic sensitivities.

- The capture command sets the initial user gains (default 0 dB), before
  calibration. The capture header advertises `live_gain`: absent for
  static builds, 1 for atomic steps only, 2 for steps and ramps.
- `gain=` takes values from 0 to 65535, decimal or `0x` hex, separated by
  commas. One value sets every mic; several set mics 0, 1, 2, ... in order,
  and the rest get 4096. More values than the FPGA has mics is an error.
- `pdm_capture.capture_command(ram, rate, format, mics, frames, gains)`
  takes one value per FPGA mic and sends the shortest token: none when all
  are 4096, one value when all are equal, else the list up to the last mic
  not at 4096, at least two long (mic 5 alone at -6.02 dB is
  `gain=4096,4096,4096,4096,4096,2048`).
- dB values in the tools count to 0.01 dB, so a value within 0.005 dB of a
  power of two or of the maximum is that value exactly (+6.02 dB is 8192).
  Below one LSB (-72.25 dB) the gain is 1, the quietest short of mute.
- A capture's `H` reports `gain`, one value per FPGA mic, read back from the
  FPGA's registers once the capture runs; a `.pdmcap` file keeps it, and
  the summary lists the mics not at 0 dB.

## Protocol

The host sends one ASCII command line ending in `\n`; the reply is a series
of packets, `'P' 'D'`, a type byte, a little-endian u32 payload length,
the payload. JSON payloads are UTF-8 objects.

| Command | Reply |
| --- | --- |
| `info` | `H` with the device, then `E` |
| `capture mode=stream\|ram rate=0..4 format=0x02\|0x04\|0x05 mask=SLOTS frames=N watermark=W gain=G[,G...] dc=0..3 map=M[,M...] exclude=0\|1 invert=MASK cal=ID` | `H`, `S` and `D` packets, then `E` |
| `cal-save ID V1:SERIAL:POPULATION:POLARITY:Q0,Q1,...` | `E` with stop `saved` or `error`; masks are eight hex digits, gains decimal in physical order. ID includes CRC32 of the ASCII record without newline. |
| `cal-write ID GENERATION` | Store the SD profile; the first also establishes the factory baseline. |
| `delay-save GENERATION T0,T1,...` | Replace all physical taps using the generation from info.flash. Returns saved or error. |
| `cal-restore FACTORY_ID GENERATION` | Restore the onboard baseline. Both Flash commands require the generation from `info.flash` and return `E` with `saved` or `error`. |
| `flash-backup` | `H` with mode flash, mics, crc32 and both pages as hex, then `E` with stop `backup`. |
| `flash-recover CRC32 PAGES` | Eight lowercase hex CRC digits and 8192 lowercase hex digits. Returns `E` with stop `recovered` or `error`. |
| `resend first=N frames=M` during a capture | `D` packets for the frames of [N, N+M) still held, then `R`, between the live packets |
| `gain ID RAMP G0,G1,...` during capture | `G` with matching numeric `id` and either `error` or `ramp`, `next`, and verified physical `gain` values |
| `mute ID MASK` during capture | `G` with `id`, either `error` or verified physical `mute`, `ramp` (256) and `next` |
| `resend first=N frames=M` after a capture | `D` packets for the frames of [N, N+M) that the last capture holds, then `E` with `stop` `"resent"` |

`info.flash` reports state, slot, generation, active and factory IDs, physical
population, polarity and Q4.12 gains when supported. Capture accepts
`cal=off` or `cal=ID`; omitting the token selects automatic board calibration.

`capture` settings, all optional:

- `mode`: `stream` sends frames as they arrive; `ram` keeps them in memory
  and sends them after the capture. Default `stream`.
- `rate`: 0 to 4 for 8, 16, 24, 32 and 48 kHz. Default 4.
- `format`: the samples in `D` packets. `0x02` 16-bit (2 bytes), `0x04`
  24-bit (3 bytes), `0x05` S32_LE (4 bytes). USB protocol 5 keeps this
  code while the FPGA uses `PCM_FORMAT=0x08`. The info and capture headers
  include `map_version`, `format_mask` (bit 8: native S32) and `link_config`.
  Default `0x04`; anything else is refused.
- `mask`: bit n selects output slot n. Default every slot the FPGA has.
- `exclude`: 1 omits slots with disconnected sources. Default 0.
- `delay`: physical delays in PDM ticks, separated by commas. See `info.flash.delay` for stored values.
- `map`: physical mic IDs in slot order, a permutation of 0 through N-1.
  Later slots keep their own IDs. Default 1:1.
- `dc`: DC blocker code, 0 (off, default), 1 (10 Hz), 2 (20 Hz) or 3 (80 Hz).
- `frames`: frames to capture; 0 (default) runs until the host stops it,
  until RAM is full, or until the 32-bit frame index runs out (24.8 hours
  at 48 kHz).
- `watermark`: the FPGA FIFO level, in frames, at which the driver drains
  it; 0 or absent is the driver's default, half the FIFO.
- `gain`: see Gain.

The QSPI clock is the kernel's (`BSP_PDM_ARRAY_MAX_HZ`), so `sck=` is
refused, and so is `raw`: the driver checks every frame's CRC itself and
counts failures in `crc_errors`.

Live gain requests use a positive 32-bit ID, a ramp length in frames
(0, 64, 256 or 1024) and one decimal Q4.12 user value per physical mic.
The server applies the same calibration as at START. A rejected request
does not stop recording. The file keeps the initial `H` and all `G`
packets; `next` is the server's read cursor before commit, **not** the
sample-accurate transition index. Queued PCM does not change.
With timestamp support, `G.apply_frame` is the first frame using the new
gain or mute ramp when available. The end packet holds the last valid
`apply_frame` and frame zero's `epoch_ticks` at 48 MHz since FPGA reset.
Neither is a wall clock. Missing timestamps are unknown, not zero.

During a capture, a byte `r`, `g` or `m` starts a line; a valid control line is
answered at once. Any other byte, any other line, or a line that is not
complete within 200 ms or 224 bytes stops the capture, and whatever else
the host has sent by then is dropped. The host tools stop with a newline:
one that arrives after the capture ended is an empty command, which the
server ignores. A `resend` line that arrives as the capture ends is
answered after its `E`, as a command. Frames the FPGA dropped were never
held, so a request for them answers `frames` 0.

The last capture's frames stay in memory for `resend` until the next
`capture`, which frees them first: a snapshot's RAM, or a stream's history
ring (1 s of frames, each its samples and a 4-byte index, within 64 KB to
4 MB, or half that again and again down to 64 KB if the heap has less;
none if not even that). Without them, `resend` answers `E` with an error.

| Packet | Payload |
| --- | --- |
| `H` | JSON: `capturer` (`"K230"`), `firmware`, `protocol` (5), `link` (`"usb-hs-cdc"`), `link_bytes_per_s` (sustained `D` bytes the host may plan for), `mode`, `device` (209), `sck_hz` (the QSPI clock limit), `mics`, `depth` (FPGA FIFO frames), `ram_bytes` (snapshot memory; for `info`, what the heap can give up to the `--ram-mb` limit, or the kept frames' size if larger). `info` adds `rates` (Hz) and `running`. A capture adds `watermark` (effective; 0 when the driver polls), `rate`, `format`, `sample_bytes`, `mask`, `frames`, `gain`, and for a stream `history_frames` (frames its history ring holds; 0 without one). |
| `D` | first frame index (u32), frame count (u32), header CRC32, little-endian PCM in ascending output slot order, packet CRC32. A stream sends one about every 20 ms, of at most 1024 frames. Indices in one packet are consecutive; a jump between live packets is frames lost. Resent frames come in packets of their own, below the live index. |
| `S` | JSON twice a second while capturing: `elapsed_us`, `frames`, `next`, `dropped`, `crc_errors`, `max_level`, `fpga_dropped`, `buffer_dropped`, `tx_bytes`, `tx_bytes_per_s`, `frames_per_s`, `usb_busy` (share of time spent writing to USB), `ram_used` |
| `R` | JSON answer to a `resend` line during a capture, after the `D` packets it resent: `first`, `asked` (M), `frames` (sent), `newest` (index after the newest frame delivered, to show how far behind the request came) |
| `E` | JSON: `stop` (`done`, `host` (stopped by the host), `full` (snapshot RAM), `index` (a stream without a frame count reached the last 32-bit frame index, after 24.8 hours at 48 kHz), `error` with `error`, `info`, `resent`). A capture adds `frames`, `next`, `dropped`, `crc_errors`, `order_errors`, `max_level` (FIFO peak), `overrun`, `elapsed_us`, `ram_peak`, `fpga_dropped` and `buffer_dropped` (frames lost to FPGA FIFO overrun and to the driver's buffer), `tx_bytes`, `tx_bytes_per_s` and `usb_busy` (a stream's load over the capture; a snapshot's rate over its upload), and for a snapshot `upload_us`, `upload_bytes`. A `resend` reply has `first`, `asked`, `frames`, `upload_us`, `upload_bytes`. |

The live client and GUI require protocol **5**. Only the separate offline
analyzer also accepts old length-framed archives. Update
the K230 kernel, USB server and host together. The capture header is
mandatory; earlier versions are rejected. All three data paths (stream,
RAM and resend) use the same packet format:

```text
PDD | length | first | count | header_crc | PCM | packet_crc
```

Integers are little-endian u32. Length is 16 + PCM bytes. CRC32 is the
IEEE variant used by `zlib.crc32`. Let H be the first 15 bytes (through
count). The checks are `crc32(H)` and `crc32(H + PCM)`; neither includes
the stored CRC fields. This binds samples to the correct frame numbers.
Control packets still carry JSON. A damaged header cannot supply a trusted
index: the next verified packet or the final frame count reveals the gap.
When only PCM is damaged the verified header identifies the exact range.
During a stream, `pdm_capture.py` asks at once for
each damaged live `D` packet and each jump in the live frame index (at most
64 lines in flight), waits for their answers after the `E`, then asks for
whatever is still missing (up to three rounds).

Driver startup reads back the capture settings before allowing PCM.
The driver discards duplicates and backward frame indices without moving
the expected index. `order_errors` includes these discards. A second
without forward progress stops the read with an error, even if QSPI
transactions still complete. A valid frame dropped at a full software
ring counts as `buffer_dropped`, not a stalled device. When supported,
`hw_drops` is the FPGA's saturating drop counter before STOP; it can
detect a final overrun not yet visible as an index gap. Do not sum it
with the inferred `fpga_dropped`. Either makes `overrun` true.

A `.pdmcap` file is the exact byte stream of one `capture` reply,
including any `R` packets within it, followed by the replies to the
`resend` commands that completed it: the first `E` ends the capture, later
ones answer `resend`. A file whose recording died still loads with what it
holds, and the summary says it ends early.

## Tests

The server's C code has host-built regression tests; they need only a C
compiler:

```sh
make test-agc test-flash
```

The hardware test of a running server, the digital loopback test and the
desktop tools' unit tests are described in [`host/README.md`](host/README.md#tests).

## If the host disappears

A write to `/dev/ttyGS0` blocks until the host reads it. If the host
program dies in the middle of a capture, the server waits in that write.
The next host session's first byte (the tools send a newline when they
open the port) then stops the old capture, and the tools discard its
leftover output. The `.pdmcap` file the dead program left behind still
opens, with what it holds.
