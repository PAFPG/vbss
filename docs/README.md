# VBS Salvager

A Python decoder for **Video Backup System** (VBS) recordings — an Amiga backup tool that stored floppy disk contents on VHS tape by encoding raw MFM track data as a visual bitplane signal.

Given a video capture of such a tape, the decoder recovers the original floppy image (ADF) or file-backup contents.

## Supported backup types

| Type                           | Description                                              |
| ------------------------------ | -------------------------------------------------------- |
| **Floppy Backup**              | AmigaDOS (ADF output)                                    |
| **FileSystem**                 | Amiga file-tree backup without Reed-Solomon              |
| **FileSystem FAST**            | Chunked file-tree backup with Reed-Solomon (VBS 2.0+)    |
| **FileSystem FAST Compressed** | Same as FAST but with DCG payload compression (VBS 2.0+) |

## Requirements

- Python 3.10+
- `numpy`, `Pillow`, `opencv-python`
- `ffmpeg` in `PATH` (optional — only needed for `--split-video`)

```
pip install -r requirements.txt
```

## Platform Support

Prebuilt VBSS packages are available for Windows. On Linux (including WSL), [install from source](../INSTALLATION.md#debian-and-wsl). Running from source requires Python 3.10 or newer.

- `ffmpeg` is optional and required only for `--split-video`.

Split video exports copy the video stream without audio or re-encoding. FFmpeg starts reading before the requested start and applies the actual clip boundaries on the source timeline. For codecs with inter-frame dependencies, the first usable keyframe can still limit where a clip starts.

CLI `--split`, Restore Browser **Export backup video**, and inspector **Save video** all add one second on both sides, limited by the source video. For a backup with a regular header, the clip starts about five seconds before the detected header sync or other earliest backup frame: four seconds for the visual header and one second of padding. The backup index includes the visual header but does not store the extra padding.
- The native MFM decoder uses the platform compiler selected by `setuptools` when installed from source. See the [installation guide](../INSTALLATION.md) for compiler requirements and native decoder checks.
- The optional `--inspect` inspector requires the Tcl/Tk component of the Python installation.

## Bundled TOSEC database

`databases/tosec.cache` is a generated lookup cache for exact disk identification. Install the optional database archive or provide your own TOSEC source files; the cache is not tracked or included in the executable bundle.

## Usage

```
python vbss.py [options] <video-file|dump.vbss> [...]
```

The decoder auto-detects the backup type and writes one output file per backup found in the recording.
Every run with at least one indexed backup writes `index.html` and `index.json` in the output directory, including single-backup restores and direct `.vbss` processing. The HTML tape log includes the type, backup name, status, identification, start/end tape time, frame numbers, and an aggregate recovery summary. Its PAFPG logo and CSS are embedded, so the file is self-contained and works offline; browser printing uses an A4 landscape layout. The JSON index stores the structured backup metadata for repeat decoding and the wizard's backup selector; VBSS never reads HTML. Markdown indexes are no longer generated or supported.

If the index contains multiple detected VBS version families, the HTML backup table shows `VBS Version` per backup (`1.x`, `2.x`, `3.x`, or `unknown`) instead of reporting one detected version in the summary.
Both video and VBSS reports display Type, Start, End, and Restore Time. Start/End show video time with frame numbers on hover, rather than separate frame columns. Restore Time sums Sampling time and Assembling time; its tooltip shows both. New floppy dumps persist this metadata at creation. A single-dump restore reuses the recorded sampling duration and measures assembly again. Missing historical values in old dumps, and ambiguous source positions or sampling durations in multi-dump merges, remain unknown; the known current assembly duration is still shown on hover.
For video input, the `Video:` header preserves the full source description: filename, file size, resolution and aspect ratio, detected video system, frame rate, codec, bitrate, frame count, and duration, where available. Screen styling uses the PAFPG palette; the print layout keeps a white background and dark text.
For floppy backups, output names are normalized centrally: invalid or blank labels are shown as `Unknown`, data-only recoveries may promote the AmigaDOS rootblock disk name when available, and interrupted backups are marked with `[interrupted]` in both the generated filename and the `.index` entry. When no backup header was decoded (data-only start or interrupted header), the index type is `💾` once checksum-valid Amiga MFM sectors were decoded, and `Unknown` otherwise.
If ERRORSYNC interrupts a floppy backup before any data frames are detected, the decoder writes `NNN - <label> [interrupted].txt` instead of an ADF. Its content is `Backup <label> has been interrupted before any data was stored on tape`; `--dry-run` skips the write.
The `[b ...]` filename tag lists bad or missing sectors that are used or whose allocation is unknown. Sectors confirmed free by the AmigaDOS bitmap (BAM) use `[bu ...]`, for example `[bu 1666,1685]`; mixed results carry both tags, such as `[b 1,5,8][bu 1450-1759]`. Both tags use actual absolute sector numbers and up to 15 disjoint ranges; more fragmented results use `[b N sectors]` or `[bu N sectors]`. Classification requires valid rootblock and BAM checksums, with neither block bad or missing. The directory's `id` count includes partial ADF-W matches as well as exact TOSEC and ADF-W matches.
When all bad or missing sectors are confirmed unused and the backup is not interrupted, the console and HTML index show `(✅)`. Bad and missing totals remain separate, with unused subsets in parentheses: `8 bad (2 unused), 253 missing (117 unused)`. A missing sector remains counted as missing even when BAM marks it free. Hover over the HTML status for exact Bad, Bad unused, Missing, and Missing unused sector ranges. The `[bu ...]` filename tag combines the two unused subsets. Recovery scores and original bad/missing totals remain unchanged, and unconfirmed-sector warnings remain visible. Unused damaged sectors are not recovered data.
Bad sectors are listed as `[b …]` at the end of the ADF name (`❌ N` in the index, `❌ N + M missing` when tracks are absent from the recording). Checksum-valid sectors without independent evidence (a synthetic desperate-repair block, a `known` fill-pattern payload, a sector number taken from the slot position because the header was corrupted, or with `--id` an unresolved checksum-valid alternative) and without confirmation by TOSEC or the ADF-W track CRC16 remain recorded in `.vbss`, are reported as `Unconfirmed sectors:` in the summary, and appear as `⚠️ N` in the index. ADF filenames do not include an `[nc …]` tag.
For FileSystem, FAST, and FASTCOMPR backups the index status cell shows restored/total directories and files (for example `✅ 2/2 dirs, 7/7 files`; the backed-up root, such as `Ram Disk:`, is the output directory itself and is not counted), the console summary prints the same counts, and an interrupted restore is written to a `<NNN> - <label> [interrupted]` directory.
For video input, the decoder writes a main log and one `.log` per recovered backup (floppy and file backups) in the output `logs` directory, including when output is redirected or decoding fails. Auto-created video output directories are tagged with decode parameters and the final recovery summary; an explicit `--output-dir` is used unchanged. The summary tag (for example `[97.38%,t=1,ok=0,bs=24,time=24s]`, appended without a space after a name ending in `]`) lists the average score of all recovered backups including interrupted ones, the recovered backup count `t`, clean backups `ok` (not interrupted, no bad or missing sectors, independent of identification), identified backups `id` (TOSEC or ADF-W, only with `--id`), bad sectors excluding missing sectors `bs`, and the total time `time`.

If a file backup cannot be decoded before its file tree is available, it still gets an interrupted entry in the backup index, a numbered directory containing `decode-error.txt`, and a per-backup log. Its file counts and quality remain unknown.
For file backups, the index shows the measured restore time and a separate `File errors` column with RS corrections
or Standard block/header repairs and the number of uncorrected errors. Unavailable values are shown as unknown.
For FileSystem Standard, the log's `Backup Quality` is the percentage of recognized VBS slot reads with a valid
checksum, rounded down as for floppy backups. This includes repeat reads and is separate from the final recovery
score. FAST and FASTCOMPR report quality based on Reed-Solomon corrections instead.

In `--wizard`, the `--restore-index` field offers separate `Folder...` and `Index...` buttons to select an output directory containing `index.json` or a JSON index file. The selected path can also be edited directly.
On the `Restore` tab, select this location first, then use the backup-selection button below it. The button stays disabled without an index location. The native list supports multiple row selection with Ctrl/Shift, plus `All`, `None`, and `Incomplete only`; backups without a frame range cannot be selected.

Log files record progress-bar operations once by name (for example, `Scanning checksum-valid alternatives...`), without percentage updates, counter suffixes, per-frame scan prefixes, or line-clearing output. Console progress bars remain unchanged.
During interactive console runs, press `Esc` or `Ctrl+C` to stop scanning/decoding gracefully. The decoder treats that like an early end-of-video: it prints the usual summary and still writes any recovered outputs, sidecar logs, and backup index entries that are available at that point. `Ctrl+D` is also recognized on consoles that deliver it as a raw keypress. Unexpected decode exceptions now also fall back to the same end-of-run summary/index write for everything recovered before the failure, then exit with an error.
When stdout/stderr cannot encode the Unicode progress bar characters, progress output falls back to plain ASCII automatically.

Without `--video-standard`, floppy geometry is auto-selected from the opened video dimensions. Ratios close to `1.25` / `2.5` are treated as PAL, while ratios close to `1.5` / `3.0` are treated as NTSC.

Use `--video-standard ntsc-in-pal` when the tape was recorded with the NTSC VBS program but later digitized through a PAL Amiga/VHS path. This keeps the source video untouched while forcing the logical floppy layout to NTSC (`221` rows, `13` blocks/frame, `8` frames/track).

For video input, scan mode is chosen once at startup. If `--scan` is omitted, the decoder samples the source to detect progressive vs interlaced decoding; ambiguous or weak evidence falls back to interlaced (`i`), which matches typical VHS grabber captures.

For interlaced captures at 50 or approximately 60 fps, startup detection also checks whether each video frame repeats one field from the preceding frame. When detected, the decoder reports this and samples only the newly updated field. The detected field mapping is saved in the `.vbss` dump for the viewer.
The detection message includes the first analyzed source frame and its video time and is also included in each per-backup log.

For `.vbss` input, multiple explicit paths and wildcard matches such as `vbss\*.vbss` are processed as separate recovered disks and produce one cumulative batch summary. Add `--merge` to combine all matched dumps into one recovered disk.

FileSystem, FAST, and FASTCOMPR restores also write a `.vbss` dump to the same `vbss` directory. It records the decoded chunks and, per video frame, the sampled geometry, the VBS blocks (Standard) or RS block numbers (FAST/FASTCOMPR), and the restore's verdict per slot, so `--inspect` can show these backups. These dumps are viewer-only: `.vbss` merge, wildcard batches, `--use-vbss`, and `--merge-dir` skip them with a note.

For Standard chunks, **Assembled** counts the blocks selected for the final payload. **Slot reads** counts bad and unrecognized reads across the recorded frames, including repeat passes. A clean assembled chunk can therefore still contain red slots in individual frames. Older dumps do not store the chunk-level slot read counts.

FAST and FASTCOMPR logs number payload chunks from 1 after the file tree has been decoded. Each completed chunk reports its Reed-Solomon corrections and the percentage of expected payload bytes recovered so far.

### Common options

| Flag                                      | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--verbose`                               | Show detailed analysis events and phase timing                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `--wall`                                  | Add wall-clock elapsed time to frame-prefixed logs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `--dry-run`                               | Analyse without writing any output files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `--scan p\|i`                             | Force progressive or interlaced scan mode for video input; skip startup autodetect                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `--video-standard pal\|ntsc\|ntsc-in-pal` | Force the floppy geometry instead of autodetecting it: PAL, NTSC, or the NTSC VBS layout inside a PAL capture                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `--scan-from FRAME\|TIME`                 | Start scanning at a 0-based physical video frame (integer, e.g. `1200`) or a video time with a colon (`[HH:]MM:SS[.sss]`, e.g. `1:30`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `--scan-to FRAME\|TIME`                   | Stop scanning at a video frame or time; same format as `--scan-from`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `--restore-backup N[,N]\|N-M\|incomplete` | Read an existing backup index and reuse the saved frame range for one or more selected backups, or for every incomplete backup with `incomplete`; only the selected backups' frame windows are scanned, so gaps between non-contiguous selections are skipped, and the restored ADFs, directories, `.vbss` dumps, logs, and index rows keep the backup numbers of the index (e.g. `005 - ...`)                                                                                                                                                                                                                                                                            |
| `--restore-index DIR\|FILE`               | Backup index for `--restore-backup`: the output directory holding it, or the index file itself (default: the video-named output directory)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--use-vbss`                              | Reuse cached per-backup `.vbss` dump(s) from the sibling `vbss` directory instead of decoding the video                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `--max-backups N`                         | Stop after restoring the first `N` backups found in the input video                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--inspect dump.vbss`                     | Open an interactive decode inspector before decoding, using the specified cached `.vbss` dump (Floppy or FileSystem backup). Without `dump.vbss` (`vbss video.avi --inspect`), it uses the dump from the video's output directory when exactly one such directory exists and holds exactly one `.vbss` dump; otherwise it lists the candidates. Frame navigation is limited to that backup's part of the video (visual header to last frame); **Save video…** writes the same range to a separate file like `--split-video` (disabled with a hint when ffmpeg is not found on `PATH` or via `VBS_FFMPEG`)                                                                 |
| `--wizard`                                | Open the run-options wizard prefilled with the other supplied arguments; options are grouped into tabs with readable labels (CLI flag and description in tooltips), and a live, copyable command line is shown. Exclusive values are radio buttons and bounded numbers (`--id-threshold`, `--sector`) are sliders. With `--restore-index` set, backups are picked from a checkbox list read from the backup index. Options that cannot work on this machine are disabled with a hint (`--split-video` without ffmpeg on `PATH` or `VBS_FFMPEG`). **Test Run** starts the same command with `--dry-run`; **Run** starts it for real. The wizard is never opened implicitly |

### FileSystem Standard options

Standard accepts `--repair-blocks sync,number,bit-vote,mix`. The `mix` alias expands
to `column-mix`, `line-mix`, `sparse-line-mix` and `sparse-row-mix`; methods can also
be selected individually. The default method list is empty.

- `sync,number` repair headers before assembling the chunk, preserving the recorded checksum.
- `bit-vote` and mix methods repair payload blocks within the same chunk; ambiguous candidates are rejected.
- `--no-repair` disables payload repairs but keeps explicitly selected `sync,number` active.
- `--repair-max-candidates-per-block` and `--repair-max-combinations` apply to Standard.
- `ghost`, `missing-sector`, `known`, `adf-w` and track/AmigaDOS pass limits are floppy-only.
- `--tbc`, `--probing`, `--sample-effort` and `--vbs` also apply to Standard.
- `--slot-phase-jitter`, `--y0-jitter` and `--col-jitter` retry bad/missing Standard slots; defaults are 0 and `--no-repair` does not disable sampling jitter.

```text
python vbss.py capture.avi --verbose --repair-blocks sync,number,bit-vote,mix
```

FAST/FASTCOMPR keep their separate Reed-Solomon decoding and ignore block-repair
selection and sampling jitter. A FAST field can be sampled with a damaged header or trailer; if both trailers are
damaged, both headers must be valid and sequential. Rejected fields are also retried one source line above and below,
requiring two valid sequential headers. The resulting chunk must pass Reed-Solomon correction. In `--wizard` and the restore browser's settings, the Repair tab and
method tooltips distinguish Standard support from floppy-only controls. See
[the parameter matrix](PARAMS-MATRIX.md).

FAST block headers use the original VBS majority rule. If ordinary RS correction fails, missing blocks can be marked
as erasures for another attempt. If that is insufficient, the decoder ranks ambiguous image samples and retries with
up to 12 erasures per codeword, including any missing bytes. Corrected codewords are checked again before acceptance;
as with any error correction near its capacity, this does not replace an independent checksum of the restored files.
The restore summary reports the highest RS codeword usage and how many codewords used at least 12 of their 16 parity
symbols, including the number at the limit. An unknown error consumes two symbols and a supplied erasure consumes one;
the average correction percentage describes the whole backup and does not represent the worst codeword's margin.

### Floppy Backup options

| Flag                                      | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--output-format adf\|eadf:std\|eadf:ext` | Output image format (default: `adf`)                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `--output-dir DIR`                        | Write generated files under the given target directory                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `--very-verbose`                          | Floppy backup only: dump per-frame slot selection and per-track MFM details; with `--verify-amiga-dos`, also print per-track AmigaDOS checksum details once a valid DOS rootblock is recovered                                                                                                                                                                                                                                                                                    |
| `--verify-amiga-dos`                      | Verify AmigaDOS block checksums after decode and use them during candidate repair when MFM passes but DOS CRC still fails; enabled only after a valid DOS rootblock is recovered, and bootblock placeholders with `00000000` or `444f5300` in the checksum field are skipped. When the root bitmap is also valid, the final bad-sector list marks each bad block as `used!` or `unused`.                                                                                          |
| `--block-selection vbss\|vbs`             | Choose how duplicate VBS block reads are selected: `vbss` keeps the current best-score heuristic, while `vbs` accepts the first checksum-valid read like the original Amiga VBS. The selected mode and per-block selection metrics are stored in `.vbss` and shown in the GUI inspector.                                                                                                                                                                                          |
| `--repair-blocks LIST`                    | Enable selected repair classes explicitly. `LIST` is a comma-separated subset of `sync`, `number`, `mix`, `ghost`, `missing-sector`, `column-mix`, `line-mix`, `sparse-line-mix`, `sparse-row-mix`, `known`, `bit-vote`, `adf-w`. Default: disabled. `known` repairs checksum-bad sectors containing recognized fill patterns. `all` enables every category (without `--id` all but `adf-w`), `none` disables all. `mix` enables all four mixing methods; `adf-w` requires `--id` |
| `--no-repair`                             | Disable all Phase 2 repair passes entirely, including AmigaDOS CRC repair when `--verify-amiga-dos` is enabled. This does not enable or disable `--repair-blocks`; it stops the sector-level repair search itself.                                                                                                                                                                                                                                                                |
| `--repair-max-candidates-per-block N`     | Advanced, hidden from `--help`, editable in `--wizard`: cap distinct alternative VBS block readings per overlapping block during Phase 2 repair search (default: `3`). |
| `--repair-max-combinations N`             | Advanced, hidden from `--help`, editable in `--wizard`: cap Phase 2 repair permutations per failing sector slot before skipping that search branch (default: `512`). |
| `--repair-max-passes N`                   | Advanced, hidden from `--help`, editable in `--wizard`: cap normal/desperate Phase 2 repair passes per track; `0` disables those passes after initial assembly (default: `4`). |
| `--dos-crc-repair-max-passes N`           | Advanced, hidden from `--help`, editable in `--wizard`: cap additional AmigaDOS CRC repair passes per track when `--verify-amiga-dos` is enabled and repairs are allowed (default: `4`). |
| `--slot-phase-jitter N`                   | Per-frame slot-phase jitter tolerance; tries `row_offset ± N` while decoding each frame                                                                                                                                                                                                                                                                                                                                                                                           |
| `--y0-jitter N`                           | Vertical bbox jitter tolerance; for frames with damaged slots, re-decodes those slots at `y0 ± N` pixels (use 1–2 for unstable VHS)                                                                                                                                                                                                                                                                                                                                               |
| `--col-jitter N`                          | Horizontal jitter tolerance; for frames with damaged slots, re-decodes those slots at `x ± N` pixels (use 2–4 for sync jitter)                                                                                                                                                                                                                                                                                                                                                    |
| `--tbc` | Floppy and FileSystem Standard video decode: apply per-row horizontal time-base correction while sampling frames with detected x anchors. |
| `--probing {binary,raw}`                  | Carrier cell probing for video input: `binary` (default) samples the Otsu-binarized frame; `raw` decides each bit at the same Otsu threshold but keeps the cell's distance from it as a soft level, which picks better block reads on noisy VHS captures and records bits with an unclear cell in the `.vbss` dump (`uncertain_bits`); `--repair-blocks adf-w` then flips only those bits. Costs roughly 10-30% more sampling time                                                |

### `--repair-blocks` categories

`--repair-blocks` controls opt-in VBS block mutation/synthesis and known-pattern sector repair. `--no-repair` disables Phase 2 repair classes. Each selected mix method enables itself; `mix` enables all four methods.

Available categories:

The sector-specific descriptions below apply to floppy; the supported Standard
subset and its behavior are listed in [FileSystem Standard options](#filesystem-standard-options).

- `sync`: force the expected VBS header sync marker on a block that otherwise looks plausible
- `number`: replace the decoded VBS block number with the expected slot/block number; also enables out-of-range remap candidates
- `mix`: enable all four synthetic mixing methods listed below
- `column-mix`: build a synthetic block by mixing the four VBS byte columns from multiple reads
- `line-mix`: build a synthetic block by mixing differing VBS rows from multiple reads
- `sparse-line-mix`: bounded line-mix variant used when only a few rows are likely wrong
- `sparse-row-mix`: sparse two-source row mixing used as a desperate fallback
- `known`: repair up to 64 differing bytes in a checksum-bad or checksum-collision 512-byte sector when its payload matches a three-byte prefix plus an incrementing final byte, or the same sequence repeated four times before advancing by four. XCopy payloads containing `(W)XCOPY` repeated 64 times allow up to 384 differing bytes. Constant repeated four-byte payloads allow up to 15 differing bytes, but checksum-valid constant matches are retained as candidate-selection signals rather than rewritten. Exact DOSx payloads also provide a general-format candidate-selection signal. The inferred payload is accepted only when its checksum matches the stored MFM data checksum.
- `bit-vote`: for a bad sector, replace its blocks by a bit-by-bit majority of at least three independent reads (source frames of the same track pass). A voted block must pass its VBS checksum, and the change is kept only when the sector becomes valid and no valid sector changes.
- `adf-w`: requires `--id`. When every clean track of the disk matches one ADF-W entry (at least 32 non-constant tracks, no mismatch), the entry's track CRC16 is used to resolve the remaining bad tracks. First, combinations of observed block reads of the bad sectors are tried. Then the bits of the blocks without a VBS-checksum-valid read are solved for: bits on which the reads disagree are free, and up to three other bits of such a block may be flipped (with `--probing raw`, only the bits recorded as uncertain in the dump). A bad sector whose blocks all have VBS-checksum-valid reads (a silent VBS error) is tried the same way with each of its blocks as the suspect. The sector checksums and VBS checksums must leave at most 16 candidate contents (they are much weaker than their width suggests: for single bits both repeat every 16 bits); only then does the entry's CRC16 decide, and a track is changed only when exactly one candidate matches it. Otherwise the track is reported as `not isolated`. The log reports each track as confirmed (`repaired [adf-w]` or `repaired [adf-w bit]`) or not resolved with a reason, and the `.vbss` identification payload records the result under `adfw_track_oracle`.

Notes:

- Default CLI behavior is `--repair-blocks none`.
- `--repair-blocks sync,number` repairs headers and block numbers while preserving the checksum read from the recording.
- Synthetic mix categories (`column-mix`, `line-mix`, `sparse-line-mix`, `sparse-row-mix`) can be selected individually or together through `mix`.
- `--repair-blocks known` and `--repair-blocks bit-vote` are disabled by `--no-repair`.
- `--repair-blocks adf-w` requires `--id` and is disabled by `--no-repair`. It applies to video decodes and to direct `.vbss` merges, including multi-file merges.

### Problematic tapes

For unstable VHS captures, start with the safest configuration and only widen the search when the previous step still misses real data.

1. Start with no block repairs and no desperate repair. This gives the cleanest picture of what the raw decode is actually seeing.

```text
python vbss.py capture.mkv --verbose
```

2. If the geometry is close but unstable, try the jitter knobs first. This increases runtime moderately and often helps more than synthetic repairs when `y0` or horizontal sync is drifting.

```text
python vbss.py capture.mkv --verbose --y0-jitter 1 --col-jitter 2
```

3. If the slot boundaries look correct in the GUI/logs but VBS headers are slightly damaged, enable only header/number repair, preserving the recorded checksum.

```text
python vbss.py capture.mkv --verbose --repair-blocks sync,number
```

4. Only as a last resort, enable desperate repair plus synthetic mix categories. This can be much slower and may produce convincing-looking but wrong floppy tracks if geometry is still off.

```text
python vbss.py capture.mkv --verbose --repair-blocks all
```

5. If the desperate path still seems promising but runs out of search budget, increase the Phase 2 limits last.

```text
python vbss.py capture.mkv --verbose --repair-blocks all --repair-max-combinations 4096 --repair-max-passes 8
```

6. If you REALLY want to try all possible ways to recover from really bad recording try this (it will try millions of combinations and takes a looong time to complete)

```text
vbss ^
    video.avi ^
	--restore-index video ^
	--restore-backup 004 ^
	--id ^
	--repair-blocks all ^
	--y0-jitter 2 ^
	--col-jitter 4 ^
	--verify-amiga-dos ^
	--tbc ^
	--scan-track-neighbors ^
	--verbose ^
	--probing raw ^
	--sample-effort 5 ^
	--slot-phase-jitter 2 ^
	--repair-max-candidates-per-block 8 ^
	--repair-max-combinations 1000000 ^
	--repair-max-passes 32 ^
	--dos-crc-repair-max-passes 32
```

### Encoder

```text
python vbse.py input.adf [-o output.mkv] [--name NAME] [--date YYYY-MM-DD]
```

The encoder writes a PAL FFV1 MKV in the VBS floppy-backup layout. It emits a compatible header frame, the physical floppy track order `1,0,3,2,...`, and 18 data frames per track so the generated video round-trips through `vbss.py`.
It writes at `50 fps`, starts with a `4 s` visual header card, then uses `TRACKSYNC -> header -> TRACKSYNC` before the track data.

### Decoder Examples

`--restore-backup bad` retries backups whose index reports bad or missing sectors,
including unused sectors (`b` and `bu`), or incomplete file recovery. It ignores
identification similarity: an ADF-W 99.4% backup with no bad/missing sectors is not
selected. `--restore-backup incomplete` retains its broader identification-based
selection. Both filters support `--use-vbss` and automatic index discovery.

Every `--restore-backup` run also prints a final comparison against the selected
index, matched by the original backup numbers. The previous entries are read
before decoding, so writing a new index in the same directory does not change
the comparison baseline. The report also works with `--brief`, `--dry-run`, and
`--use-vbss`.

Each position is marked `Improved`, `Worsened`, `Mixed`, `Unchanged`, or
`Not compared`, with old and new values. Fewer bad/missing sectors, fewer used
bad/missing sectors, fewer unconfirmed sectors, and higher identification
similarity count as improvements. File backups compare missing file/directory
counts. Opposing changes produce `Mixed`; `Unchanged` means equal comparable
metrics, not necessarily byte-identical output. Missing metrics or results are
reported explicitly, not treated as zero errors. This compares saved index
metadata; it does not re-identify old ADF files or read identification tags from
their names.

```
python vbss.py capture.mkv
python vbss.py capture.mkv --verbose --verify-amiga-dos
python vbss.py capture.mkv --verbose --wall
python vbss.py capture.mkv --max-backups 1
python vbss.py capture.mkv --output-dir restored
python vbss.py capture.mkv --restore-backup incomplete
python vbss.py capture.mkv --restore-backup bad
python vbss.py capture.mkv --restore-backup 6 --restore-index "capture (2)/index.json"
python vbss.py capture.mkv --output-format eadf:ext
python vbss.py capture.mkv --repair-blocks all
python vbss.py capture.mkv --repair-blocks mix
python vbss.py dump-a.vbss dump-b.vbss
python vbss.py "vbss\*.vbss"
python vbss.py dump-a.vbss dump-b.vbss --merge --output-dir merged
python vbse.py workbench.adf
python vbse.py workbench.adf -o workbench-vbs.mkv --name Workbench13 --date 2026-05-11
```

### Encoder Examples

```
python vbse.py workbench.adf
python vbse.py workbench.adf -o workbench-vbs.mkv --name Workbench13 --date 2026-05-11
```

#### Recommended settings by source

Start with the default decode and change one option at a time. Compare recovered sectors and output checksums, not just runtime or the number of detected blocks.

| Source                              | Suggested starting point                                                                 | Notes                                                                                                                 |
| ----------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Clean or lossless capture           | `python vbss.py capture.avi`                                                             | Add `--id` for disk identification; enable repairs only when needed.                                                  |
| Noisy VHS capture                   | Add `--verify-amiga-dos` for DOS-formatted disks, then try `--repair-blocks sync,number` | Compare against the default run before enabling broader repairs.                                                      |
| Unstable geometry                   | Add `--y0-jitter 1 --col-jitter 2`                                                       | Extra sampling costs time and can change candidate selection.                                                         |
| Lossy or heavily compressed capture | Keep `--probing binary` initially                                                        | Compare a separate `--probing raw` run; it is not always better. Prefer the original lossless capture when available. |
| Re-run damaged backups              | Add `--restore-backup 002,003 --restore-index "capture-output"`                          | Reuses saved frame windows. Keep earlier outputs for comparison.                                                      |

Notes:

- `adf-w` (in `--repair-blocks`) needs `--id` and acts only when an ADF-W entry matches every clean track of the disk; a track is changed only when one content is confirmed by the entry's CRC16.
- Jitter probes and `--probing raw` increase sampling work. Check both recovery quality and runtime on a representative part of the recording.

## Testing

```
unit-tests.cmd          # full unit + integration suite
e2e-tests.cmd           # end-to-end fixture suite
```

Install development dependencies before running tests. See [CONTRIBUTING.md](../CONTRIBUTING.md) for test options and timing regression checks.

## Output formats

| Format     | Description                                                                 |
| ---------- | --------------------------------------------------------------------------- |
| `adf`      | Plain 901 120-byte AmigaDOS disk image                                      |
| `eadf:std` | WinUAE Extended ADF — standard AmigaDOS tracks from decoded sector payloads |
| `eadf:ext` | WinUAE Extended ADF — raw MFM tracks reconstructed from VBS block data      |

Both Extended ADF formats use 166 stored tracks to match the WinUAE / vAmiga saveimage layout. Decoded VBS data still fills only the real 160 track slots recovered from the capture.

## Documentation

- [VBS-STRUCTURE.md](VBS-STRUCTURE.md) — format description, frame/slot/block hierarchy, sector layout
- [../unit-tests/fixtures/README.md](../unit-tests/fixtures/README.md) — public fixtures and local maintainer cases
- [../CONTRIBUTING.md](../CONTRIBUTING.md) — contribution and validation expectations
- [../CHANGELOG.md](../CHANGELOG.md) — public release history
- [../AUTHORS.md](../AUTHORS.md) — authorship and upstream attribution
- [../CODE-OF-CONDUCT.md](../CODE-OF-CONDUCT.md) — community standards and conduct reporting

## Source layout

```
vbse.py                 encoder entry point
vbss.py                 entry point
src/vbsdecode/          decoder package
unit-tests/             pytest suite
e2e-tests/              end-to-end fixtures and baselines
```

## License

The original Amiga VBS sources and reference implementation are published by Hugo Lyppens in the [VideoBackupSystem repository](https://github.com/hugo-lyppens/VideoBackupSystem). They are not bundled with this repository. Rights and credits for the original VBS format and Amiga implementation belong to Hugo Lyppens.

Python sources of this decoder are licensed under the MIT License. See [../LICENSE](../LICENSE).
