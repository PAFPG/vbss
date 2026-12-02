# CLI Parameter Matrix

This matrix shows which CLI parameters affect each main workflow.

- `floppy video`: decode floppy backup from video input.
- `filesystem video`: restore FileSystem/FAST/FASTCOMPR backup from video input.
- `floppy vbss`: assemble floppy backup from `.vbss` dump input, either passed directly as positional `.vbss` files or selected from cached dumps through `--use-vbss`.
- `yes`: flag is used by that workflow.
- `yes (Standard)`: applies to FileSystem Standard, not FAST/FASTCOMPR.
- `no`: flag is ignored or rejected for that workflow.
- Explicit video/Phase 1 options marked `no` for `floppy vbss` are rejected before merge.
- Explicit floppy-only options marked `no` for `filesystem video` emit one warning after sequence classification; restore continues.
- Hidden options (the repair budgets and `--use-python-mfm`) are not listed by `--help`, but are editable and preserved by `--wizard` and named profiles. Repair budgets appear under Advanced search budgets; Python MFM appears under Diagnostics.

## Common and input options

| Parameter                      | floppy video | filesystem video | floppy vbss | Notes                                                                                                                                           |
| ------------------------------ | ------------ | ---------------- | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `video-file` / `dump.vbss`     | yes          | yes              | yes         | Positional input is video for video workflows, `.vbss` for direct dump merge.                                                                   |
| `-h`, `--help`                 | yes          | yes              | yes         | Help only.                                                                                                                                      |
| `--scan-from FRAME|TIME` | yes | yes | no | Video-only scan window start: an integer is a 0-based physical frame, a value with `:` a video time. |
| `--scan-to FRAME|TIME` | yes | yes | no | Video-only scan window end; same format as `--scan-from`. |
| `--restore-backup N[,N]|N-M|incomplete|bad` | yes | yes | yes | `incomplete` includes incomplete identification; `bad` selects bad/missing sectors (including unused ones) or incomplete file recovery, regardless of identification similarity. In `floppy vbss`, only through `--use-vbss`; rejected with direct positional `.vbss` input. |
| `--restore-index DIR|FILE` | yes | yes | yes | Backup index for `--restore-backup`: a directory holding it or the index file. Same `.vbss` caveat as above. |
| `--restore-browser DIR` | no | no | no | Separate GUI for an existing `index.json`: filter backups, edit saved per-backup options, inspect dumps and compare isolated Test Run/Run results. No positional input. |
| `--use-vbss` | no | no | yes | Requires exactly one video input plus `--restore-backup`. Switches from video decode to cached `.vbss` merge. |
| `--brief`                      | yes          | yes              | yes         | Reduces console output.                                                                                                                         |
| `--verbose`                    | yes          | yes              | yes         | Enables detailed logging.                                                                                                                       |
| `--wall`                       | yes          | yes              | yes         | Adds wall-clock timing to log lines.                                                                                                            |
| `--dry-run`                    | yes          | yes              | yes         | Runs analysis/assembly without writing outputs.                                                                                                 |
| `--inspect [dump.vbss]`            | no           | no               | no          | Separate GUI-only path. Requires video file plus `.vbss` dump (Floppy or FileSystem backup), cannot be combined with `--use-vbss`. Without `dump.vbss`, uses the only dump of the video's only output directory. |
| `--wizard`                 | yes          | yes              | yes         | Opens the run-options wizard before parsing; the run continues with the argv selected there. Accepts at most one input; cancel exits with 0.   |
| `--video-standard {pal,ntsc,ntsc-in-pal}` | yes | yes | no | Video geometry override; `ntsc-in-pal` is the NTSC VBS layout in a PAL capture. |
| `--max-backups N` | yes | yes | no | Stops after restoring the first `N` backups found while scanning video. |
| `--split-video`                | yes          | yes              | no          | Video-only per-backup clip export.                                                                                                              |
| `--log-errors`                 | yes          | yes              | yes         | Extra diagnostics only for failing tracks or file chunks.                                                                                       |
| `--track {N,C.S}`              | no           | no               | no          | GUI-only initial target; requires `--inspect`.                                                                                                      |
| `--sector N`                   | no           | no               | no          | GUI-only initial sector target in range `0..1759`; requires `--inspect`.                                                                            |
| `--frame FRAME`                | no           | no               | no          | GUI-only initial frame target; requires `--inspect`.                                                                                                |
| `--slot FRAME.SLOT`            | no           | no               | no          | GUI-only initial slot target; requires `--inspect`.                                                                                                 |
| `--edit`                       | no           | no               | no          | Enables sector editing for a GUI `--sector` target.                                                                                             |

## Floppy restore and merge options

| Parameter                                 | floppy video | filesystem video | floppy vbss | Notes                                                                                                      |
| ----------------------------------------- | ------------ | ---------------- | ----------- | ---------------------------------------------------------------------------------------------------------- |
| `--merge`                                 | no           | no               | yes         | Merge multiple positional `.vbss` inputs into one floppy backup.                                           |
| `--merge-dir dir [dir ...]`               | no           | no               | yes         | Finds matching `.vbss` dumps across directories and merges by numeric prefix.                              |
| `--very-verbose`                          | yes          | no               | yes         | In `floppy vbss`, affects merge/assembly logging.                                                          |
| `--use-python-mfm`                        | yes          | no               | no          | Hidden flag. Forces Python MFM path for floppy video decode only.                                          |
| `--verify-amiga-dos`                      | yes          | no               | yes         | AmigaDOS checksum validation after MFM decode/assembly.                                                    |
| `--block-selection {vbss,vbs}`            | yes          | no               | yes         | Selects VBS block-selection behavior.                                                                      |
| `--no-repair`                             | yes          | yes (Standard)   | yes         | Disables payload repair passes; explicitly selected `sync,number` remain enabled. FAST/FASTCOMPR RS decoding is unchanged. |
| `--repair-blocks LIST` | yes | yes (Standard) | yes | Standard supports `sync`, `number`, `bit-vote` and the four `mix` methods. Floppy also supports the other categories; `adf-w` requires `--id`. The default CLI method list is empty. |
| `--scan-track-neighbors`                           | yes          | no               | no          | Uses the slower Phase 1 track-window scan to recover missing interlaced track windows.                     |
| `--skip-redundant-repeats`                | yes          | no               | no          | Stops later repeat-window decode once all 94 VBS block numbers were seen. Video floppy decode only.        |
| `--slot-phase-jitter N` | yes | yes (Standard) | no | Per-frame slot-phase jitter; Standard retries bad/missing slots within row offsets 0..16. Default 0. |
| `--y0-jitter N` | yes | yes (Standard) | no | Vertical bbox jitter for damaged slots, bounded by the source frame. Default 0. |
| `--col-jitter N` | yes | yes (Standard) | no | Horizontal sampling jitter for damaged slots; Standard shifts both bbox and sampling anchors. Default 0. |
| `--tbc` | yes | yes (Standard) | no | Per-row horizontal time-base correction during floppy and FileSystem Standard video decode; not applied to FAST/FASTCOMPR payloads. |
| `--repair-max-candidates-per-block N` | yes | yes (Standard) | yes | Hidden repair budget knob (advanced). |
| `--repair-max-combinations N` | yes | yes (Standard) | yes | Hidden repair budget knob (advanced). |
| `--repair-max-passes N` | yes | no | yes | Hidden repair budget knob (advanced). |
| `--dos-crc-repair-max-passes N` | yes | no | yes | Hidden AmigaDOS CRC repair budget (advanced); requires `--verify-amiga-dos`. |
| `--output-dir DIR`                        | yes          | yes              | yes         | Writes generated files under the given target directory for video decode, `.vbss` merge, or `--merge-dir`. |
| `--output-format {adf,eadf:std,eadf:ext}` | yes          | no               | yes         | Output image container/format.                                                                             |
| `--id`                                    | yes          | no               | yes         | TOSEC/ADF-W identification on restored floppy image; also resolves checksum-valid alternatives via ADF-W.  |
| `--id-threshold PCT`                      | yes          | no               | yes         | Minimum ADF-W similarity (0-100, default 85) to replace the backup label; requires `--id`.                 |

## Shared video-source analysis options

FileSystem Standard applies `--sample-effort`, `--probing`, and `--tbc` through
the shared frame sampler for both chunk alignment and payload decoding.
Standard also supports slot-phase, y0 and column jitter for bad or missing slots.
These sampling options are independent of `--no-repair` and remain disabled at their
default value of 0. TBC remains opt-in and does not guarantee recovery of a damaged block.

| Parameter                 | floppy video | filesystem video | floppy vbss | Notes                                                                                |
| ------------------------- | ------------ | ---------------- | ----------- | ------------------------------------------------------------------------------------ |
| `--sample-effort N`       | yes          | yes              | no          | Source-space probes per logical pixel. Video input only.                             |
| `--probing {binary,raw}`  | yes          | yes              | no          | Cell probing: Otsu binary (default) or raw brightness levels. Video input only.      |
| `--scan {p,i}`            | yes          | yes              | no          | Forces progressive/interlaced scan mode for video input.                             |
| `--field-order {tff,bff}` | yes          | yes              | no          | Interlaced field order for video input.                                              |
| `--vbs {1,2,3}`           | yes          | yes              | yes         | Forces VBS checksum mode. For FileSystem FAST/FASTCOMPR, checksum choice is ignored. |
