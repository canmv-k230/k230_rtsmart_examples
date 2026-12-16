# PDM microphone array host tools

Desktop tools for the K230 capture server in the folder above
([`../README.md`](../README.md)), which describes the server, its
[protocol](../README.md#protocol), [gain](../README.md#gain) and
[bandwidth](../README.md#bandwidth-and-memory). Run the commands below from
this folder; recordings go to `build/capture` under the current directory.

| File | Purpose |
| --- | --- |
| `pdm_capture.py` | Record (`stream`, `snapshot`), `info`, export WAV from `.pdmcap`; the protocol client the other tools use |
| `pdm_capture_gui.py` | Record, view, play and export, one track per mic |
| `pdm_spectrum.py`, `pdm_spectrum_gui.py` | Live and recorded spectrum, waterfall, phase and coherence |
| `pdm_voice.py` | Stereo-linked Voice Enhance monitoring for the GUI |
| `pdm_analyze.py`, `pdm_acoustics.py` | Offline array measurements and fixed-scale fixture metrics |
| `pdm_dc_compare.py` | Repeated silence and 1 kHz captures at each hardware DC setting |
| `pdm_calibrate.py` | V1 relative sensitivity from a uniform 1 kHz fixture tone |
| `pdm_compensate.py` | Fit, verify and apply offline V2 delay and frequency correction |
| `pdm_production.py` | Production record from K230 transcripts, a fixture report and V1 trim readback |
| `pdm_upgrade.py` | Back up the 9C User Flash pages before a Gowin configuration update |
| `pdm_array_usb_test.py` | Tests a running server on the hardware |
| `tests/` | Unit tests of the tools against fake servers and synthetic captures |

## Requirements

  for recording, numpy, PyQt6 and pyqtgraph for the GUI, and SciPy for
  Monitor and Voice Enhance playback. `export` needs
  only the standard library.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt    # Windows: .venv\Scripts\pip
```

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

### FIR, spike monitoring and linked AGC

Use **DC / Map** or add these optional arguments to stream or snapshot:

- `--fir flat` (default): compensated FIR. `plain` keeps anti-alias
  filtering without CIC correction. `narrow` and `wide` use the compensated
  8 or 16 kHz kernel without changing the selected rate. Effective
  passbands are capped at 2.8 or 6.5 kHz and the normal rate limit.
- `--spike 1024`: count opposite consecutive steps that both meet the
  threshold in S16 units. Zero disables. **Levels > Spikes** shows the
  whole running capture, including when A and B select only a portion.
  The FPGA counts enabled output slots before AGC, saturates at 65535
  and clears on STOP. Strong high-frequency audio can trigger this too.
- `--agc 12`: linked K230 peak control, 12 dB below PDM full scale
  (8000000 S24 codes). Choices 6, 12, 18 or 0 (default off). A common
  gain preserves relative microphone levels. Instant attenuation, 10 ms
  peak windows, 500 ms recovery, maximum gain 8. Below -60 dBFS the
  gain returns towards unity. Gaps reset the state. AGC applies once,
  before snapshot storage or resend history. It cannot undo FPGA clipping.
  Leave it off for measurement. Digital tests reject nonzero AGC.

FIR and counters require the new GW1NR-9C FPGA image. Rebuild the kernel,
HAL and server together (START_EXT and METERS sizes changed).
The command uses numeric `fir=0..3`, `spike=0..32768`, `agc=0|6|12|18`.
Status and end packets report `spikes` by slot and `agc_gain_q24` when
available. Run `make -C .. test-agc test-flash` on the host for regression tests.

### Physical mic delay

On a 9C image with AUDIO_CAPS bit 9, use **DC / Map > Mic delays** or
`--delay 0,2,1` with stream or snapshot. Each value delays one physical
mic by 0..63 ticks at 2.4 MHz (0..26.25 us) before remapping. The rest
are zero. `--delay 0` bypasses delay without disabling gains or polarity.
Use matching kernel, HAL and server: START_EXT has a larger options struct.

The default uses the board table with automatic calibration. SD IDs and
`--calibration off` bypass the table, as do digital tests. Manual values
override these defaults. Saving a full table to User Flash is an immediate
operation independent of factory gain/polarity restore. Capture headers
include the applied `delay` array in physical order when selected.

### Channel mapping and DC blocking

```sh
python pdm_capture.py stream --mics 0-5,7-15 --rate 48 --format 24 --map 2,1,0 --dc-block 20 --seconds 10
```

`--map` lists the board microphone for each output slot starting at slot
0, permuting the first N IDs; remaining IDs are unchanged. The example
swaps 0/2 and skips output 6. Gains stay with the physical mic. `--dc-block`
takes 0 (bypass), 10, 20 or 80 Hz. Both stream and snapshot support these
options. USB `map=` and `dc=0..3` use the extended START ioctl; the header
records the full map and nonzero DC code when requested. The driver checks
the FPGA capabilities and register readback, restoring defaults after use.
Use matching FPGA and kernel builds for diagnostics: TEST_MODE is at
`0xE0` when `DIAG_CAPS[5]` is set. `0x17` is DC_MODE and the former
test address `0x1C` is unmapped.

### Disconnected microphones

Open *DC / Map* to scan the physical inputs. A `!` marks suspect mics.
*Exclude disconnected mics* is opt-in, as is `--exclude-disconnected`
on the CLI. The server scans again before a live stream or snapshot, converts
the physical mask through the requested map, and removes affected slots
before START. It never changes the frame layout during a capture. With
Mic 6 and 8-15 disconnected, all slots requested, and 6/7 exchanged,
the effective slot mask is `0x007F`, carrying physical mics 0-5 and 7.

`info` and live capture headers include the optional physical bit mask
`disconnected`. Missing metadata means unknown, not a successful scan.
The K230 scan uses the FPGA's raw PDM detector during a short warmup.
It cannot distinguish missing mics from stuck inputs or loss of power.
Synthetic diagnostic captures skip detection. `exclude=1` fails if the
scan is unavailable or no requested input remains.

## Record and view in the GUI

```sh
python pdm_capture_gui.py                 # record and inspect
python pdm_capture_gui.py FILE.pdmcap     # open a saved capture
python pdm_capture_gui.py --demo          # tones and synthetic gaps
```

The toolbar picks the capturer, mode, rate, format, slots, DC / Map, gain and length,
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

### Spectrum panel

Open *View > Spectrum* or the Spectrum toolbar button. The dock refreshes
at 8 Hz while visible. It reads captured PCM before playback mixing,
not the output of Voice Enhance. Physical **Mic** (blue) and **Ref**
(green) follow slot remaps; disconnected inputs are omitted. Click a
table row to change Mic. Click a plot, enter **Probe** in Hz, or press
**Peak** to inspect the selected mic's strongest non-DC bin. The table
compares all connected mics at the nearest bin, shown below the plot.

The endpoint is the playhead, the end of A-B, the cursor, or the latest
frame, in that order. A-B bounds the analysis; **Hold** pins the interval
without pausing recording. The waterfall shows up to four seconds ending
there, newest at the top. Gaps are blank. Spectrum and table use the most
recent 16 windows or one second, whichever is shorter, skipping windows
that cross missing samples. The counter shows valid / total windows.

* 20/50/100/200 ms periodic Hann windows, 50% overlap, mean removed.
  Power-averaged peak dBFS is referenced to a bin-centered sine, not RMS
  or noise per Hz. Default 50 ms gives 20 Hz spacing.
* Phase is the angle of the averaged cross-spectrum (mic times conjugate
  reference), in degrees. A delayed mic lags. No geometric correction.
  Magnitude-squared coherence requires four valid windows and both inputs
  above -140 dBFS in that bin. Phase is hidden below 0.8 coherence.

### Playback

Choose a mode in *Measure > Playback* or *Capture > Playback Mode*:

* **Raw** (default): fixed playback gain, initially 0 dB. For noise
  comparisons keep the same gain and physical mics across recordings.
* **Monitor**: fixed playback gain (initially +23 dB relative to PDM full
  scale), 80 Hz high-pass unless the FPGA already used 80 Hz, and a linked
  stereo sample limiter at -1 dBFS. No peak normalization or AGC. Excludes
  disconnected physical inputs. Start lower for boosted or AGC recordings.
* **Normalize**: set the selection's peak to 90% of full scale. This also
  raises the background in quiet recordings.
* **Voice Enhance**: 80 Hz high-pass, adaptive background estimation,
  up to 15 dB of expansion in pauses and linked stereo AGC targeting
  -20 dBFS active RMS with at most +30 dB gain. A linked limiter caps
  sample peaks at -1 dBFS. This is level-based monitoring, not speech
  separation: loud interference can still open the expander.

All modes mix the selected tracks by physical L/R side, remove DC and
keep gaps silent. Changing mode stops playback. Raw and Monitor remember
separate gain settings during a session. *File > Export Playback Mix as WAV*
writes the selected mix and processing as stereo 16-bit PCM over A-B or
the whole recording. The two original WAV exports, capture samples, level
measurements and K230 capture AGC are unaffected.

*DC / Map* sets the FPGA DC blocker (Off, 10, 20 or 80 Hz) and the physical
mic for each output slot. Choosing a mic swaps its slot with the edited one.
*Reset map* restores 1:1 routing without changing the blocker. *Slots*
selects outputs **after** mapping. For example, with 0 and 2 swapped,
slot 0 records Mic 2. To omit an unpopulated Mic 6, exclude the slot it
is mapped to. Settings apply to the next stream or snapshot and are locked
while recording.

The track badge shows the slot; the name, lane, L/R, gain and individual
WAV filenames follow the physical mic. Interleaved samples stay in slot
order. The Measure panel shows the recorded settings; opening a file does
not change the next capture. Older files default to Off and 1:1.

*Gain* opens one dB box per mic of the capturer's FPGA (from its last
`info`; 32 before one), from -60 dB to +24.08 dB, or `Mute`; *All mics*
updates all boxes when edited; *Set All* reapplies the displayed value.
Before recording, gains apply to the next capture. During recording,
supported images also offer **Gain > Transition > Apply**. Each click
commits all physical mics together. Choose a step or 64, 256 (default),
or 1024 frames. The display confirms target readback, not the end of
the ramp. Only confirmed settings carry over to the next capture.
The live labels include calibration; after recording, changed channels
show **Varies**. Use fixed gains for acoustic or calibration tests.

*View > Vertical Scale* defaults to *Shared Auto*. Connected mics use a
common scale within a capture, centered separately to allow for DC offsets.
*Fit Each Channel* scales each waveform independently. Use *PDM Full Scale*
or compare AC RMS in dBFS to check gain changes across recordings.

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

## FPGA capture controls

Build the RT-Smart kernel, HAL and server together; the extended start
ioctl changed size. The 16-slot 9C image exposes these optional controls:

- **Gain**: physical mic mute checkboxes preserve gain targets, routing
  and frame size. During capture use **Apply mute** for a 256-frame ramp
  independent of **Apply gain**. Change only one 16-input bank per ramp.
- **DC / Map**: set the linked pre-clip ceiling in S16 units (1..32767,
  0 off) and PDM sampling offsets (5..9 ticks, default 8). These settings
  apply at START. The ceiling does not constrain subsequent host AGC.
- CLI equivalent: `python pdm_capture.py stream --mics 1,15 --rate 48 --format 24 --seconds 2 --mute 0x2 --limit 8192 --phase 0x88`.
  The high nibble selects R/odd, the low nibble L/even.

## Offline measurements

Install NumPy and SciPy from requirements.txt. No serial port is opened.

```sh
python pdm_analyze.py --population 0xffbf --out analysis recording.pdmcap another.wav
python pdm_analyze.py --stimulus fixture.wav
python pdm_analyze.py --fixture --population 0xffbf --reference 0 --board-sn ARRAY001 --fixture-id JIG01 --bitstream BBDC take.pdmcap
python pdm_analyze.py --driven 0 isolated_mic0.pdmcap
python pdm_analyze.py --alias 32000 -9.03 injected_32k.pdmcap
```

Each input creates `analysis/<stem>/{channels.csv,events.csv,report.json}`.
Multiple inputs also produce a combined `analysis/summary.csv`.
Use a new output directory for each run. Missing, duplicate or truncated
frames abort analysis. The offline reader also accepts archived v4 and
native unversioned files; neither has the v5 USB CRC. WAV channels are
assumed to be ordered physical mics starting at zero. Use `--pdm-wav` for
unscaled FPGA exports; otherwise WAV uses PCM container full scale.
V3 DC full scale is 31,250 / 8,000,000 / 2,048,000,000 in S16/S24/S32.
Older recordings without `map_version` retain half that scale. Bare
`--pdm-wav` inputs assume V3. Use `--settle 0.25` for DC comparisons.

- RMS includes DC. AC RMS is 20 Hz to min(20 kHz, Nyquist). HF events
  group 1 ms windows above the largest of -75 dBFS, median + 12 dB
  and median + 6 MAD (8-20 kHz at 48 kHz). `isolated_ms` also requires
  12 dB excess over the simultaneous channel median. Use identical gains
  and quiet recordings. These are candidates, not verified electrical faults.
- Play the 17 s file at 48 kHz with pre/post-roll, fixed gain, no AGC and
  synchronized clocks. It contains 3 s silence, 3 s 1 kHz, 5 s log sweep,
  4 s white noise and 2 s -60 dBFS peak 1 kHz. The sweep locates the start.
  THD and THD+N assume coherent 1 kHz. DR is the full-scale sine RMS
  relative to the low-tone residual, omitted if the expected level step
  is absent. Clock mismatch can inflate residuals. Silence includes room
  noise; only supply `--spl` for independently calibrated 1 kHz SPL.
- Response is relative to 1 kHz and includes source and room. Specify
  `--geometry delays.json` as a physical-mic to propagation-delay map
  in samples. Positive residual delay means later than the reference.
  Weak tone or coherence invalidates matching; no trims are applied.
- Isolate the driven mic for crosstalk. For alias rejection specify
  actual injected frequency and known RMS dBFS; a 48 kHz player cannot
  generate ultrasound. Both tests use the center second. A weak victim
  bin can be noise-limited, not proof of isolation.

### Repeated DC comparison

For live debugging install `sounddevice` in addition to the analysis
dependencies. Check the device ID with `python -m sounddevice` first.
Explicit `--play-device` plays eight 2 s, -20 dBFS peak 1 kHz tones with
60 ms fades. Use a speaker at a comfortable level. OS volume is unchanged.

```sh
python pdm_dc_compare.py run01 --mics 1,3,5,7-15 --port COM148 --play-device 13
python pdm_dc_compare.py run01 --mics 1,3,5,7-15
```

The first command creates a new folder with seven-second RAM snapshots
at bypass, 10, 20, 80 Hz and then in reverse. The second analyzes them
without opening the serial port or audio device. Keep identity routing,
unity gain and the same speaker settings. Quiet windows are 0.5..2.5 s,
tone windows 3.75..4.75 s. Check `usable_tones` in `dc_summary.csv`
before comparing the medians. A usable tone requires at least 12 dB
above ambient, at most 0.5 dB swing and 23% THD+N. These are debugging
gates, not calibration or production acceptance. `dc_channels.csv`
and `dc_report.json` include individual runs and spectral bands.

### Production record

Keep one fresh console log per native command. Before any driver access
after an externally confirmed FPGA power cycle, run
`/sdcard/app/pdm_probe.elf --first-only` and keep its output in `cold.log`.
Use the external power log or trace ID for `--power-event`; the report
records the operator's reference and does not verify the rail itself.
Run vectors on diagnostic SRAM, the default probe first after production
reload and then the 10-minute live test.

```sh
python pdm_production.py --board-sn ARRAY001 --fixture-id JIG01 --bitstream 50D6 --population 0xffbf --vectors vectors.log --probe probe.log --cold-boot cold.log --power-event JIG01-CYCLE-37 --live live.log --acoustic analysis/take/report.json --calibration ARRAY001.json --out result.json
```

An absent check is UNMEASURED, explicit `--skip probe` is SKIPPED, and
bad evidence is FAIL. A passing first access without a power reference is
UNMEASURED for cold boot. Only six PASS checks return zero. The example
fixture limits are 1.5 dB gain spread, 5 degrees residual phase at four
frequencies, 0.5% THD and V1 installed profile readback. This is a
screening record, not certification of every electrical/acoustic limit.
The operator binds native logs to the board and image; the files do not
prove board identity. Keep raw files with the SHA-256 references.

## Offline array calibration V2

V2 fits **residual** errors on the host. It is a separate JSON profile,
not a hardware gain record. It never opens the serial port, writes to the
board or changes the original recording. Use a uniform, repeatable field.
Known propagation times remove geometric delay, not room reflections or
amplitude differences from unequal distances.

Record the 17 s fixture above three times with pre/post-roll and identical
settings. Provide a geometry JSON object mapping each populated physical
mic number to its expected arrival time in samples at 48 kHz. Only use
`--equidistant` instead of `--geometry delays.json` for equal paths.

```sh
python pdm_compensate.py fit a.pdmcap b.pdmcap --verify c.pdmcap --geometry delays.json --population 0xffbf --reference 0 --board-sn ARRAY001 --bitstream BBDC --fixture-id JIG01 --out v2.json
python pdm_compensate.py apply v2.json recording.pdmcap --board-sn ARRAY001 --bitstream BBDC --out corrected.wav
```

- Use protocol 5 live captures with detection and gain readback. Reordering
  slots is fine; physical gain, polarity, sample format, DC mode and any
  active hardware trim ID must match. Alternatively use physical-order
  WAV throughout. WAV lacks processing metadata; the operator is responsible
  for consistent scaling and identity. Never apply the correction twice.
- Keep the assembly mask separate from suspect mics. On the current bench
  record with `--mics 1,3-5,7-15` (identity routing, mask `0xffba`), and fit
  with `--population 0xffbf --exclude 0x5 --reference 1`. CH6 is absent;
  CH0 and CH2 are installed but omitted. The profile retains this exclusion
  during apply. Omitted output columns are silent. The default reference
  is the first included physical mic.
- Fitting needs at least two distinct takes. It estimates fractional delay
  and 37 relative gains in sixth-octave steps from 125 Hz to 8 kHz. It
  rejects inverted, clipped or incoherent inputs, duplicate aligned noise
  sections, drift above 0.05 samples or 0.25 dB, and corrections over
  2 samples or 3 dB. Small errors below the measured spread are left alone.
- The held-out take is not fitted. Output requires residual delay within
  0.05 samples, gain error within 0.5 dB and phase within 5 degrees at
  all measured bands. The profile records before/after values, training
  errors (delay followed by gains in band order), and an integrity checksum.
  The checksum detects damage, not authenticity.
- Filtering is centered and noncausal. Allow 1056 samples at each boundary
  for zero padding. Output is 48 kHz float32 WAV, one column per physical
  mic, absent inputs silent, with unchanged frame count and no normalization.
  V3 PDM inputs are scaled by 8,000,000. Insufficient headroom is an error.
  Existing profiles and recordings are never overwritten.

## Production calibration V1

Use a **uniform, continuous 1 kHz** tone normal to the array in a
repeatable, low-reflection fixture. Keep the level and geometry fixed for
all snapshots. The result matches relative sensitivity at 1 kHz, not SPL,
frequency response or delay. A nonuniform field gets baked into the gains.
Requires NumPy, pyserial and the metering/detection firmware. With only
physical mic 6 absent on a 16-input board:

```sh
python pdm_calibrate.py --port COM148 --population 0xffbf --check
python pdm_calibrate.py --port COM148 --population 0xffbf --exclude 0x5 --check
python pdm_calibrate.py --port COM148 --population 0xffbf --board-sn ARRAY001 --fixture JIG01 --output ARRAY001.json --install
python pdm_capture.py --port COM148 snapshot --seconds 1 --mics all --exclude-disconnected --calibration ARRAY001-01234567
```

Replace the example ID with the one printed on PASS. Use the assembly
specification for the population mask, never learn it from the scan.
The serial is operator-supplied, not read from the mic PCB. Confirm it when
changing boards: the population scan cannot distinguish boards with the
same population. Installing to SD does not write FPGA User Flash.

### Board calibration in User Flash

Use the matching RT-Smart kernel, HAL and USB server with a 9C image
advertising DIAG_CAPS bit 8. Stop capture and open **DC / Map > User Flash**.
Enter an installed SD profile ID. **Set factory** provisions the first
profile; confirm the serial and fixture before doing this. **Write to Flash**
updates only the active profile for that serial. **Restore factory** copies
the baseline back without SD access. Both actions are immediate, require
confirmation and verify the saved record; cancelling the routing dialog
does not revert a write. The first PDM1 calibration is the baseline when
migrating to PDM3. PDM1/PDM2 have zero delay. Factory protection is software policy, not an OTP lock.

**Upgrade warning:** on the tested Tang Nano 9K, Gowin Programmer
1.9.11.02 `--run 5` erased both User Flash pages even with an identical
FPGA image. Reload alone retained both. Keep the factory and active
profiles and board metadata off the device; the fixture export saves
only the active profile.

### Protected FPGA upgrade

Run `pdm_upgrade.py` beside `pdm_capture.py` with the current USB server
running. Stop recording, close the GUI and other serial clients, and
connect only the intended JTAG target. Confirm that the K230 is wired to
that board: USB serial identifies the controller, not the removable array.
Use a trusted Gowin 9C QN88P image with the same slot count and User Flash
support. Only pages 36/37 are protected. Use a **new** file name per run.

```powershell
python pdm_upgrade.py --port COM148 upgrade board-before.json --programmer D:/Gowin/programmer1.9.11.02/Programmer/bin/programmer_cli.exe --image D:/Gowin/Projects/pdm_mic_array/targets/gw1nr_9c_16mic/impl/pnr/gw1nr_9c_16mic.fs
```

The tool backs up and rereads both pages before loading the candidate
into SRAM. It checks the device, User Code, slot count and unchanged pages
before programming, then reloads, restores and compares all 4096 bytes.
It does not retry a failed program. Keep the verified backup. If interrupted,
bring up a compatible image on the original array and run restore. For
separate backup and recovery:

```powershell
python pdm_upgrade.py --port COM148 backup board.json
python pdm_upgrade.py --port COM148 restore board.json
```

Backup rejects foreign or damaged records. Recovery accepts only blank,
matching or interrupted matching-prefix pages; it is not a rollback
command for overwriting a newer calibration. SHA-256 and CRC detect
accidental corruption; only restore trusted files.

**Auto (User Flash)** is the default. The server reads the board at info
and live capture initialization, after the driver's open/reset. Empty or
unsupported Flash leaves gains untrimmed. A read error, invalid profile or
population mismatch blocks automatic calibrated capture. **Off** (CLI
`--calibration off`) bypasses calibration. **SD profile** (CLI
`--calibration ID`) replaces Flash for that recording. User gain multiplies
the chosen physical trim once; inversion masks combine by XOR. Digital
tests and raw calibration measurements bypass the stored trims.

Run `make -C .. test-flash` for host-side server integration and
`make -C ../../pdm_array test-store` for journal failure injection.

* `--check` measures one snapshot without writing a profile. With
  `--exclude 0x5`, verify the assembly mask but omit CH0 and CH2 from
  the actual capture and analysis. Exclusions cannot produce a V1 profile.
  Use the worst
  100 ms signal-to-residual ratio (at least 12.8 dB, preferably 20 dB or
  better) and block-to-block swing (at most 0.5 dB) to adjust the fixture.
  Noise, harmonics, modulation and frequency error all count as residual.
* Each 1 s snapshot is 48 kHz PCM24. The tool retries lost USB packets,
  reassembles them by frame index and rejects remaining gaps, duplicates,
  clipping, hardware drops, link errors or incorrect configuration. After
  discarding 100 ms at both ends it removes each block's DC and projects
  onto the 1 kHz sine and cosine. Every block must measure -50 to -6 dBFS
  RMS (8,000,000 V3 reference), with at least 95% of AC power in the tone.
  Gross phase errors (>60 degrees from the array mean) fail; specify
  `--invert MASK` only for confirmed polarity errors.
* Raw deviation from the median must be within 3 dB. A second snapshot
  with physical Q4.12 trims must be within 0.5 dB of its median and the
  median must change by at most 0.5 dB. A new JSON report records results
  or a failure. Without `--install` nothing persists on the device.
* After verification, `--install` writes a versioned record to
  `/sdcard/pdm_<serial>-<crc32>.cal` and retests using that ID. A failed
  final test can leave the file on the card; use **only** a PASS report.
  CRC32 detects corruption, not authenticity. Profiles are never loaded
  by default. The effective gain is rounded user gain times trim; overflow
  fails, absent inputs are muted. User polarity XORs with profile polarity.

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
[Protocol](../README.md#protocol)), and ask the K230 again with `resend` for each `D` packet that
arrived damaged or not at all: a stream at once while it runs, a snapshot
after its upload, and anything still missing once more after the capture.
A stream's resent copy can arrive damaged too, so the tools ask again at
once, up to three times in all; after the capture the K230's history ring
holds only the last second.
The summary says so: `host USB lost data: 1 damaged 'D' packet; 512 frames
resent, 0 still lost`. No USB loss aborts a recording; at worst frames stay
missing, shown as gaps and exported as silence.

## Tests

Digital loopback uses the optional capture setting `test=T` (nonzero
FPGA TEST_MODE value). The server echoes `test` in H only after the
kernel verifies the source. Rebuild the kernel, HAL and server together;
the normal START ioctl is unchanged. On a GW1NR-9C with diagnostic RTL,
run the FPGA repo's `tools/pdm_digital_test.py --host-tools . --source all`
from this directory with Python 3.12+, numpy and pyserial. This is a
strict bit-exact test, independent of the acoustic input. Older FPGA
images or kernels reject diagnostic START.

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

It runs `info` (which must say protocol 5), refuses nine bad commands,
checks that a capture without `mask=` takes every mic and that `resend`
afterwards returns its first frame from the stream's history, streams four
rate, format and mic-mask combinations, takes a full-array snapshot
(`--snapshots N` repeats it), checks the per-mic gain, stops a capture from
the host, and reopens the port. The gain test sets a different gain on each
slot of an unwired lane, which ideally reads -8,000,000 at 0 dB, and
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
