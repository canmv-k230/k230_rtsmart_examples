# PDM microphone array USB capture server

Serves the Tang Nano 9K PDM microphone array to a desktop over the K230's
USB serial port (`/dev/ttyGS0`), and the host tools that record from it.
The host tools find the K230 by its USB ID (1209:ABD1).

| File | Runs on | Purpose |
| --- | --- | --- |
| `pdm_array_usb.c` | K230 | The capture server, `pdm_array_usb.elf` |
| `pdm_capture.py` | host | Record (`stream`, `snapshot`), `info`, export WAV from `.pdmcap`; the protocol client the other host scripts use |
| `pdm_capture_gui.py` | host | Record, view, play and export, one track per mic |
| `pdm_array_usb_test.py` | host | Tests a running server on the hardware |
| `tests/` | host | Unit tests of `pdm_capture.py` and `pdm_capture_gui.py` against fake servers |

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

- On the host, Python 3 with the packages in `requirements.txt`: pyserial
  for recording, and numpy, PyQt6 and pyqtgraph for the GUI. `export` needs
  only the standard library.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt    # Windows: .venv\Scripts\pip
```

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

## Record from the command line

```sh
python pdm_capture.py info
python pdm_capture.py stream --mics 0-7 --rate 48 --format 16 --seconds 10 --wav
python pdm_capture.py stream --mics all --rate 48 --format 32 --seconds 10
python pdm_capture.py snapshot --mics all --rate 48 --format 24 --seconds 2
python pdm_capture.py export build/capture/NAME.pdmcap --per-mic --start 1 --seconds 2
```

- `--mics`: `0-7`, `0,2,5` or `all` (every mic the FPGA has, 16 or 32).
  `--rate`: 8, 16, 24, 32 or 48 kHz. `--format`: `16`, `24` or `32`
  (default 16 for `stream`, 24 for `snapshot`). `--seconds` or `--frames`
  (0: until Ctrl-C, or until capturer RAM is full).
- Recordings go to `build/capture/pdm_MODE_DATE_TIME.pdmcap` under the
  current directory (`-o PATH` without extension to choose); `--wav` also
  writes a multichannel WAV. `export` writes one WAV, or one per mic with
  `--per-mic`, optionally from `--start` for `--seconds`; frames that never
  arrived are silence.
- With more than one K230 attached, pass `--port` (for example `COM148` or
  `/dev/ttyACM0`).

Each recording ends with a summary: the frames delivered and lost, the FIFO
peak, what the USB link carried, and anything USB lost and `resend`
recovered. The K230 drops every frame that fails its CRC-32 and counts it
(`CRC errors`), which points at the QSPI wiring. The command line has no
gain option; its captures run at 0 dB.

## Record and view in the GUI

```sh
python pdm_capture_gui.py                 # record and inspect
python pdm_capture_gui.py FILE.pdmcap     # open a saved capture
python pdm_capture_gui.py --demo          # tones and synthetic gaps
```

The toolbar picks the capturer, mode, rate, format, mics, gain and length,
and shows the USB load. One row per mic on a shared time axis shows its
lane, L/R side, gain when not 0 dB and peak level; a Link row marks missing
frames and counts the errors the capturer reports; the Measure panel shows
the A and B cursors and each mic's peak, AC RMS and DC offset. Recordings
save themselves to `build/capture` under the current directory, or to the
folder *File > Recordings Folder* chose (kept between runs). On Windows,
run from `\\wsl.localhost`, pick a folder on the Windows disk: closing a
file written onto the WSL share takes about 85 ms per MB. Click a
channel's name to choose what plays (Cmd/Ctrl-click toggles, Shift-click
selects a range); *Export* writes WAV at the capture's width, with missing
frames as silence. *Save As* and *Export* write in the background.

*Gain* opens one dB box per mic of the capturer's FPGA (from its last
`info`; 32 before one), from -60 dB to +24.08 dB, or `Mute`; *All mics*
with *Set All* sets them together. Gains apply to the next capture and are
kept for the session; they cannot change while a capture runs.

| Input | Action |
| --- | --- |
| Click / drag / Shift-click | Place cursor A / select A-B / move the nearer cursor |
| Drag a cursor's flag on the ruler | Move that cursor |
| Double-click | Select everything |
| Wheel or pinch / Shift-wheel, sideways swipe, ruler drag | Zoom around the pointer / pan |
| Right or middle drag | Grab the channels: pan sideways, scroll up and down |
| Wheel over the channel names | Scroll them |
| `R` / `Space` | Start or stop recording / play or stop |
| Cmd/Ctrl `1` or `=` / `3` or `-` / `F` / `E` | Zoom in / out / fit / to A-B |
| Left / Right | Pan by 1/8 of the view |
| Cmd/Ctrl `A` / Cmd/Ctrl Shift `A` | Select all time / all channels |
| `Esc` / `Home` / `End` | Clear the selection / cursor A to start or end |
| Cmd/Ctrl Shift `M` | Show or hide the Measure panel |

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

## Windows hosts

Windows' `usbser.sys` silently loses a few USB packets (1.5 or 3 KB) each
time it has to hold the K230 back because the program stopped reading for a
moment. Measured with a byte counter at 32 MB/s: 9 losses in 256 MB with
pyserial's default 4 KB driver buffer, none in 512 MB with a 16 MB buffer.
A buffer alone is not enough when the same thread also parses: full-array
snapshots still failed 3 times in 11 until reading moved to a thread that
does nothing else. The tools do both (`set_buffer_size(rx_size=16 << 20)`
and a reader thread); do the same in your own host programs. That makes the
loss rare, not impossible: 3 of 41 later 15 MB snapshots still lost data,
and one of six full-array 48 kHz 32-bit streams lost 1536 bytes inside a
`D` packet. How often varies with the Windows host: two full-array streams
recorded a minute apart lost 1536 bytes 4 times a second (16-bit, 15 s)
and 0.8 times a second (32-bit, 83 s).

Recordings survive it. The tools read every capture tolerantly (see
Protocol), and ask the K230 again with `resend` for each `D` packet that
arrived damaged or not at all: a stream at once while it runs, a snapshot
after its upload, and anything still missing once more after the capture.
A stream's resent copy can arrive damaged too, so the tools ask again at
once, up to three times in all; after the capture the K230's history ring
holds only the last second.
The summary says so: `host USB lost data: 1 damaged 'D' packet; 512 frames
resent, 0 still lost`. No USB loss aborts a recording; at worst frames stay
missing, shown as gaps and exported as silence.

## Gain

The FPGA scales each mic's 24-bit sample by its own gain before it clips
to +-4,194,304 and rounds 16-bit samples: unsigned Q4.12,
`(s * G + 2048) >> 12`. 4096 is 0 dB, 0 mutes, 8192 is +6.02 dB and 65535
(x15.99976) is +24.08 dB, the most; dB = 20 log10(G / 4096). A gain above
0 dB lifts quiet signals clear of the 16-bit format's rounding, and a few
tenths of a dB match mic sensitivities.

- The FPGA takes gains only while stopped, so the capture command sets
  them, for that capture only: a capture without `gain=` runs at 0 dB.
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
| `capture mode=stream\|ram rate=0..4 format=0x02\|0x04\|0x05 mask=MICS frames=N watermark=W gain=G[,G...]` | `H`, `S` and `D` packets, then `E` |
| `resend first=N frames=M` during a capture | `D` packets for the frames of [N, N+M) still held, then `R`, between the live packets |
| `resend first=N frames=M` after a capture | `D` packets for the frames of [N, N+M) that the last capture holds, then `E` with `stop` `"resent"` |

`capture` settings, all optional:

- `mode`: `stream` sends frames as they arrive; `ram` keeps them in memory
  and sends them after the capture. Default `stream`.
- `rate`: 0 to 4 for 8, 16, 24, 32 and 48 kHz. Default 4.
- `format`: the samples in `D` packets. `0x02` 16-bit (2 bytes), `0x04`
  24-bit (3 bytes), `0x05` 32-bit (4 bytes, the 24-bit sample << 8).
  Default `0x04`; anything else is refused.
- `mask`: bit n selects mic n. Default every mic the FPGA has.
- `frames`: frames to capture; 0 (default) runs until the host stops it,
  until RAM is full, or until the 32-bit frame index runs out (24.8 hours
  at 48 kHz).
- `watermark`: the FPGA FIFO level, in frames, at which the driver drains
  it; 0 or absent is the driver's default, half the FIFO.
- `gain`: see Gain.

The QSPI clock is the kernel's (`BSP_PDM_ARRAY_MAX_HZ`), so `sck=` is
refused, and so is `raw`: the driver checks every frame's CRC itself and
counts failures in `crc_errors`.

During a capture, a byte `r` starts a line; a valid `resend` line is
answered at once. Any other byte, any other line, or a line that is not
complete within 200 ms or 64 bytes stops the capture, and whatever else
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
| `H` | JSON: `capturer` (`"K230"`), `firmware`, `protocol` (4), `link` (`"usb-hs-cdc"`), `link_bytes_per_s` (sustained `D` bytes the host may plan for), `mode`, `device` (209), `sck_hz` (the QSPI clock limit), `mics`, `depth` (FPGA FIFO frames), `ram_bytes` (snapshot memory; for `info`, what the heap can give up to the `--ram-mb` limit, or the kept frames' size if larger). `info` adds `rates` (Hz) and `running`. A capture adds `watermark` (effective; 0 when the driver polls), `rate`, `format`, `sample_bytes`, `mask`, `frames`, `gain`, and for a stream `history_frames` (frames its history ring holds; 0 without one). |
| `D` | first frame index (u32), frame count (u32), then each frame's selected mics in ascending order, little-endian samples of `sample_bytes`. A stream sends one about every 20 ms, of at most 1024 frames. Indices in one packet are consecutive; a jump between live packets is frames lost. Resent frames come in packets of their own, below the live index. |
| `S` | JSON twice a second while capturing: `elapsed_us`, `frames`, `next`, `dropped`, `crc_errors`, `max_level`, `fpga_dropped`, `buffer_dropped`, `tx_bytes`, `tx_bytes_per_s`, `frames_per_s`, `usb_busy` (share of time spent writing to USB), `ram_used` |
| `R` | JSON answer to a `resend` line during a capture, after the `D` packets it resent: `first`, `asked` (M), `frames` (sent), `newest` (index after the newest frame delivered, to show how far behind the request came) |
| `E` | JSON: `stop` (`done`, `host` (stopped by the host), `full` (snapshot RAM), `index` (a stream without a frame count reached the last 32-bit frame index, after 24.8 hours at 48 kHz), `error` with `error`, `info`, `resent`). A capture adds `frames`, `next`, `dropped`, `crc_errors`, `order_errors`, `max_level` (FIFO peak), `overrun`, `elapsed_us`, `ram_peak`, `fpga_dropped` and `buffer_dropped` (frames lost to FPGA FIFO overrun and to the driver's buffer), `tx_bytes`, `tx_bytes_per_s` and `usb_busy` (a stream's load over the capture; a snapshot's rate over its upload), and for a snapshot `upload_us`, `upload_bytes`. A `resend` reply has `first`, `asked`, `frames`, `upload_us`, `upload_bytes`. |

Protocol 2 added `S` and the link fields, protocol 3 `resend` after a
snapshot, protocol 4 the stream history ring, `R` and `resend` during a
capture; the tools check `protocol` before relying on them.

The tools parse every capture tolerantly after its `H`: a `D` packet counts
only once the bytes after it start another packet. One that does not is
recorded as damaged, and parsing resumes at the next `'P' 'D'` that starts
a plausible packet. When the link goes quiet with a `D` packet still short
of its length and another packet starting inside it, that packet is
damaged too. During a protocol-4 stream, `pdm_capture.py` asks at once for
each damaged live `D` packet and each jump in the live frame index (at most
64 lines in flight), waits for their answers after the `E`, then asks for
whatever is still missing (up to three rounds).

A `.pdmcap` file is the exact byte stream of one `capture` reply,
including any `R` packets within it, followed by the replies to the
`resend` commands that completed it: the first `E` ends the capture, later
ones answer `resend`. A file whose recording died still loads with what it
holds, and the summary says it ends early.

## Tests

`pdm_array_usb_test.py` tests a running server on the hardware. It talks
through `pdm_capture.py`'s protocol client, so the server and that client
are tested together:

```sh
python pdm_array_usb_test.py                   # finds the K230 by its USB ID
python pdm_array_usb_test.py --port COM148 --seconds 10
python pdm_array_usb_test.py --only stream snapshot
python pdm_array_usb_test.py --only snapshot --snapshots 10
python pdm_array_usb_test.py --inject-loss      # lose 1536 bytes in every capture
python pdm_array_usb_test.py --only stream --watermark 16
python pdm_array_usb_test.py --only gain        # per-mic gain, exact values
```

It runs `info` (which must say protocol 4), refuses nine bad commands,
checks that a capture without `mask=` takes every mic and that `resend`
afterwards returns its first frame from the stream's history, streams four
rate, format and mic-mask combinations, takes a full-array snapshot
(`--snapshots N` repeats it), checks the per-mic gain, stops a capture from
the host, and reopens the port. The gain test sets a different gain on each
slot of an unwired lane, which reads a constant -4,000,000 at 0 dB, and
checks every sample against the FPGA's arithmetic in 24-bit, 16-bit and
32-bit, the last with one value for all mics; then a capture without
`gain=` must be back at 0 dB. Every capture must deliver each frame index,
with the server's loss counters at zero; 32-bit samples are also checked
for misplaced bytes. Each line reports the USB rate and the FPGA FIFO peak.
The peak above the FIFO_IRQ watermark is the frames that arrived between
the interrupt and the driver's first burst, its worst drain latency;
`--watermark N` passes `watermark=N` to every capture, for choosing one. A
failure names the server's loss counters first, so frames lost on the K230
(`crc_errors` for a bad QSPI link, `fpga_dropped`, `buffer_dropped`) are
told apart from bytes lost on the host; then the test stops the server so
the next test starts clean. The exit status is 0 only if every test passes.

Bytes lost on the host are asked for again as the capture tools do, and
the line says how many packets arrived damaged and how many frames came
again. `--inject-loss` makes the test drop 1536 bytes once in each capture,
at a random offset in the middle of its data, so the recovery runs on every
capture; the line says where.

```text
PASS  stream 48 kHz 32-bit mask 0xffffffff   240000 frames, 6.06 MB/s, USB writing 21%, FIFO peak 32
PASS  snapshot 48 kHz 32-bit mask 0xffffffff #2 240000 frames, 30.7 MB uploaded at 31.42 MB/s, FIFO peak 35; 1 damaged 'D' packet, 512 frames resent (512 after in 1 round)
PASS  stream 48 kHz 32-bit mask 0xffffffff   240000 frames, 6.06 MB/s, USB writing 21%, FIFO peak 32; 1 damaged 'D' packet, 53 frames resent (53 while streaming); injected 1536-byte loss at byte 19428406
```

The unit tests need no hardware; the GUI tests run offscreen and are
skipped without PyQt6 and numpy:

```sh
python -m unittest discover -s tests
```

## If the host disappears

A write to `/dev/ttyGS0` blocks until the host reads it. If the host
program dies in the middle of a capture, the server waits in that write.
The next host session's first byte (the tools send a newline when they
open the port) then stops the old capture, and the tools discard its
leftover output. The `.pdmcap` file the dead program left behind still
opens, with what it holds.
