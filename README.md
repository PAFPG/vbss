# VBS Salvager

![VBS Salvager Logo](logo.jpg)

VBS Salvager (VBSS) recovers Amiga floppy-disk images and file backups from Video Backup System (VBS) recordings captured from VHS. It decodes the visual MFM signal and writes recovered ADF images.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![Cython](https://img.shields.io/badge/Cython-555555?style=flat-square) [![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32?style=flat-square)](LICENSE)

## Features

VBSS can recover multiple backups from one video and save `.vbss` data for
inspection or later merging.

### Supported backup types

- **Floppy Backup** - AmigaDOS disk images in ADF format.
- **FileSystem** - VBS file-tree backups without Reed-Solomon coding.
- **FileSystem FAST** - chunked file-tree backups with Reed-Solomon coding (VBS 2.0+).
- **FileSystem FAST Compressed** - FAST backups with DCG payload compression (VBS 2.0+).

### Supported video files

VBSS accepts `.avi`, `.mkv`, `.mp4`, `.mpeg`, `.mpg`, `.mov`, and `.wmv` files that can be decoded by OpenCV/FFmpeg. For preservation, use a lossless, interlaced capture whenever possible:

- PAL: 720x576; NTSC: 720x480
- PAL: 25 fps interlaced (50 fields/s); NTSC: 29.97 fps interlaced (59.94 fields/s)
- prefer YUV 4:2:2 or grayscale
- prefer lossless codecs such as Ut Video, Lagarith, HuffYUV, or FFV1 in AVI/MKV containers; other lossless codecs available through OpenCV/FFmpeg may also work

Use a reliable VCR and capture device. The grabber must record both fields of every video frame. Avoid cheap generic USB grabbers that silently capture only one field or damage the original timing.

> [!WARNING]
> Preserve both fields of each frame. Do not deinterlace during or after capture:
> VBSS handles the interlaced signal itself, and an external deinterlacer can
> damage data needed for recovery.

> [!IMPORTANT]
> *Capture devices tested **positively**:* StarTech.com SVID2USB232, I-O Data GV-USB2
>
> *Capture devices tested **negatively**:* EasyCap (UTV007)



## Usage

### Installation

The normal distribution is a PyInstaller `.exe` available from [Releases](https://github.com/PAFPG/vbss/releases). It does not require Python or `pip install`.

The following applies only when checking out the repository from GitHub and running VBSS from source:

```powershell
pip install .
```

For Debian/WSL, see the [Linux source installation and native decoder check](INSTALLATION.md#debian-and-wsl). There is no Linux release bundle.

### Quick start

For a good-quality capture, this is enough:

```powershell
vbss capture.avi
```

Useful recovery options:

```powershell
# Add AmigaDOS checksum verification for DOS-formatted floppy disks.
vbss capture.avi --verify-amiga-dos

# Scan neighboring track windows for extra blocks or missing tracks.
vbss capture.avi --scan-track-neighbors

# Try block repair candidates. Start with the focused mode; use all for difficult captures.
vbss capture.avi --repair-blocks sync,number
vbss capture.avi --repair-blocks all

# Compensate for unstable VHS timing (floppy and FileSystem Standard).
vbss capture.avi --y0-jitter 1 --col-jitter 2

# Identify recovered disks with TOSEC and ADF-W.
# You get nicer name like `Trolls (1992)(Flair)(Disk 1 of 2)[cr FLT].adf` instead of disk label or NDOS/Unknown
vbss capture.avi --id

# Use database checksums as an additional confirmation layer for damaged blocks/tracks.
# A matching ADF-W entry is required for this repair path.
vbss capture.avi --id --repair-blocks adf-w
```

`--verify-amiga-dos` applies only to AmigaDOS/DOS-formatted floppy disks. It is skipped for non-DOS disks.

For **FileSystem Standard**, use `--repair-blocks sync,number,bit-vote,mix` to enable
the supported header, bit-vote and mixing repairs. `--no-repair` disables payload
repairs but leaves explicitly selected `sync,number` enabled. `ghost`,
`missing-sector`, `known` and `adf-w` are floppy-only; FAST/FASTCOMPR use their
separate Reed-Solomon decoder. Standard also supports `--tbc`, `--probing` and
`--sample-effort` and the three jitter options (`--slot-phase-jitter`, `--y0-jitter`,
`--col-jitter`). Jitter defaults to 0 and is independent of `--no-repair`. The wizard's Repair tab
shows each method's supported backup types in its tooltip.

`--id` identifies exact ADF images with TOSEC and uses ADF-W matching when available. The `adf-w` repair path uses per-track checksums to confirm a unique reconstruction, which can improve recovery when recorded blocks or tracks contain errors and the disk is present in the database. It is slower than the default decode.

For full option reference and capture guidance, see [VHS capture tips](docs/VHS-CAPTURE-TIPS.md), [decoder options and repair categories](docs/README.md), and [identification databases](docs/DATABASES.md).

### Outputs

For a video such as `capture.avi`, VBSS creates an output directory next to the input video. After the run, an automatically created directory is renamed with a summary tag:

```text
capture [97.38%,t=2,ok=1,id=1,bs=12,time=36s]/
|-- index.html
|-- index.json
|-- 001 - Workbench.adf
|-- 002 - Unknown [b 12 sectors].adf
|-- vbss/
|   |-- 001 - Workbench.vbss
|   `-- 002 - Unknown.vbss
`-- logs/
	|-- 001 - Workbench.log
	`-- 002 - Unknown.log
```

- `*.adf` files are recovered floppy images. FileSystem backups use `NNN - <label>/` directories instead.
- `vbss/` contains the per-backup `.vbss` dumps used for inspection, merging, and repeat recovery.
- `logs/` contains one log per recovered backup.
- `index.html` is a self-contained tape log with embedded PAFPG logo and styles, backup status, identification, and recovery summary. It can be opened offline or printed from a browser.
- `index.json` stores the structured backup metadata and frame ranges used for repeat decoding. Both index files are written even for a single recovered backup, including direct `.vbss` restores. Markdown indexes are no longer generated or read.
- `[b ...]` marks bad or missing sectors that are used or whose allocation is unknown. `[bu ...]` marks bad or missing sectors confirmed unused by a valid AmigaDOS bitmap (BAM). Both use absolute sector numbers and ranges, for example `[bu 1666,1685]` or `[b 1,5,8][bu 1450-1759]`. More than 15 separate ranges use the count form `[b N sectors]` or `[bu N sectors]`. `[interrupted]` marks a backup that was stopped or ended before completion.
- A floppy backup interrupted before any data was stored produces `NNN - <label> [interrupted].txt` instead of an ADF, with the message `Backup <label> has been interrupted before any data was stored on tape`.

The directory summary tag uses the following fields: `score%` is the average recovery score, `t` is the number of recovered backups, `ok` is the number of clean backups, `id` is the number identified by TOSEC or ADF-W (including partial ADF-W matches) when `--id` is enabled, `bs` is the total number of bad sectors excluding missing sectors, and `time` is the total decode time. Explicit `--output-dir` paths are not renamed.

#### Repeating one backup

If a video was decoded before and its output directory contains `index.json` and `.vbss` dumps, choose the backup number shown in `index.html`:

```powershell
vbss capture.avi --restore-index "capture [97.38%,t=2,ok=1,id=1,bs=12,time=36s]" --restore-backup 002 --id --verify-amiga-dos
```

This reads the saved frame range for backup `002` and decodes it again with the options you provide. To use the existing `.vbss` dump instead of rescanning those video frames, add `--use-vbss`:

```powershell
vbss capture.avi --restore-index "capture [97.38%,t=2,ok=1,id=1,bs=12,time=36s]" --restore-backup 002 --use-vbss --id --repair-blocks all
```

You can select several backups with `002,004`, a range with `002-004`, or all incomplete backups with `incomplete`.

#### Restore Browser

Open the output directory from a previous recovery run. Pass the directory containing `index.json`, not
the video or `index.json` itself. Quote the directory path if it contains spaces:

```powershell
vbss --restore-browser "capture [97.38%,t=2,ok=1,id=1,bs=12,time=36s]"
```

The **Default run** tab lists all original backups, their quality, bad/missing/unused sectors and identification.
Search by backup number or name, or filter by **Attention**, **<100%**, **MFM bads** or **DOS bads**.
The percentage filter uses recorded quality scores; MFM/DOS filters use the recorded sector categories.
Unknown values are not guessed. **Select matching** selects the matching visible rows; **Select all** selects all
visible eligible rows. **Select none** clears the selection. Ctrl/Shift selection supports arbitrary batches.
Click any backup-table column heading to toggle ascending/descending sorting; numeric columns sort numerically,
and missing values stay last in either direction. Each table retains its sort when results refresh.
Select a row to view its dump,
source video and current metrics, including separate bad/missing/unused sector ranges. Hover over a table row
to see its sector status. Errors are red; checksum-valid but unconfirmed sectors are normally amber, with their own
Unconfirmed column. Unknown identification alone is not an error, and Score 100% does not imply independent confirmation.
Selected backup and the parameter list directly below Profile use alphabetically sorted label/value tables.
The parameter list omits decoder defaults; hover over a clipped row to read its full parameter value.
Exact 100% TOSEC/ADF-W matches are highlighted in green. Decoded, uninterrupted restores without identification
are also green when their recorded score is 100% and bad/missing counts are both zero; unconfirmed counts remain
visible and do not prevent this green status. Decoder output uses One Half Dark colors and Consolas, with vertical
and horizontal scrollbars. **Detach** opens it in a separate resizable window; **Attach** or closing that window
returns it to the browser, preserving content, selection and scroll position. Logs continue updating in either view.
Automatic scrolling follows the newest line only while the view is already at the bottom.
The context menu offers the same actions as the right panel.

- **Extract backup video** in the context menu saves a clip for each selected backup. For one backup, choose
	the output filename. For multiple backups, choose one destination folder; an existing filename gets a numbered
	suffix on the new clip. The export copies the indexed frame range plus one second on either side without audio
	or re-encoding. It requires FFmpeg and the original source video. **Stop decoding** also stops the export;
	already saved clips remain. Stream copying has the same keyframe constraints as CLI `--split`.
- **Decode from video** reruns the selected backups' stored frame windows; **Decode from VBSS** retries the existing
	floppy dumps without sampling the video again. FileSystem backups can be rerun from video. There is no separate mode selector.
- Choose **Custom settings** in Profile to open the existing parameter dialog. Applying without saving a named
	profile selects **Current Settings (unsaved)**; these settings are kept only for this browser session and do not
	overwrite saved backup settings. Saving a profile and applying selects that named profile automatically.
	If its controls are changed again after saving, Apply selects Current Settings (unsaved) instead.
- **Save profile as...** in the parameter dialog stores named decoder settings in `%APPDATA%/vbss/profiles.json`
	(or `~/.config/vbss/profiles.json` without APPDATA). Profiles are shared by the wizard and restore browser.
	They store differences from decoder defaults and exclude input/output paths, backup selection and workflow flags.
	The browser's **Profile** selector chooses
	a profile for the entire batch; **Saved backup settings** instead uses each backup's own configuration.
	Video-only options are omitted when using a profile for VBSS assembly. Replacing an existing profile requires confirmation.
- Both decode buttons process the selected backups into a new comparison tab under
	`restore-runs/`. Neither replaces the default metrics. Settings are snapshotted when
	the batch starts. Each tab initially retains every original row in the same order; unselected rows are grey and disabled.
	Rows without a completed result show only their number and name, with `-` in every other column, including
	pending and failed rows. Column sorting can be changed independently in each tab.
	Results appear after each backup finishes, and a failed backup does not prevent processing the remaining selection.
- Run tables show **better** or **worse** relative to the original index; hover for the metric-by-metric comparison.
	Unchanged, mixed and non-comparable results leave this cell blank and explain the status in the tooltip.
- **Dry run (backup is not saved to disk)** performs the same full decode using temporary working files, reads
	the resulting metrics and removes the temporary directory after each backup, including on error or cancellation.
	Only settings, metrics and errors remain in the run manifest; no recovered image, dump or log is retained.
	This is not CLI `--dry-run`: the temporary index is required for structured comparison results.
- **Copy result to catalog** on a completed, saved result copies its image/files, dump and logs into the catalog as
	a separate variant, for example `005_1 - Disk.adf`, with matching names under `vbss/` and `logs/`.
	Subsequent copies increment the variant number. The baseline index and original artifacts are never replaced.
	Copying is disabled for dry-run results and whenever the saved output no longer exists.
- **Inspect** in the Selected backup header or backup context menu opens the selected dump in a separate process.
	There are no Locate buttons or per-backup Settings menu actions. If the saved video path is missing or no longer exists,
	the browser also checks the exact `source` filename from `index.json` next to the restore directory.
	Existing saved paths take precedence; unavailable videos and ambiguous/missing dumps produce an error before decoding.
- **Stop decoding** stops the decoder process tree and skips the rest of the batch; completed results remain available.
- Batch progress is the completed-backup fraction, including failed attempts, with elapsed time and, after the first
	completion, estimated remaining time and finish time. It does not estimate progress within an individual backup.

Per-backup settings are stored in `restore-browser.json` beside the original index; run selections, settings,
results and errors live in each `restore-runs/<run>/run.json`. Run tabs are restored when the catalog reopens;
the **x** on a run tab permanently deletes that run's directory, artifacts and JSON manifest and closes the tab.
The Default run tab cannot be closed. Stop an active batch before closing its tab; already exported catalog
copies and source backups are not deleted. A closed run does not reappear when the catalog is reopened.
An unfinished saved run is marked interrupted. New
indexes supply the initial settings through `invocation.options`, including defaults and hidden repair limits.
Older indexes without saved options show an explicit notice that decoder defaults are being used. Parameters
from an index are never executed as a saved shell command. Direct VBSS assembly stores a copy of its source dump
with a saved run; it does not create a new merged `.vbss` dump. Inspector therefore shows that source dump's recorded
decode state, while the run table shows the new assembly's index metrics.

The wizard also exposes the four hidden repair-budget options in **Repair / Advanced search budgets**, and
`--use-python-mfm` in **Floppy decode / Diagnostics**. These options remain hidden from CLI `--help` but are
preserved through the wizard and profiles. Higher search budgets can be slower; Python MFM is diagnostic.

New identification metadata stores at most five ranked ADF-W `similar_matches`; `similar_match_count` retains
the total candidate count. Best/exact matches and label selection are unchanged. Existing indexes are not rewritten.

## Bonus!

**Surprise! It works the other way, too.** The [VBSE encoder](docs/ENCODER.md) turns a standard 880 KiB Amiga ADF into a VBS 3.2-compatible backup video. No VCR required.

```powershell
.\vbse.exe disk.adf
```

This creates a lossless `disk.mkv` that you can decode back into an ADF with VBSS.

## Screenshots

![VBSS decoder command-line help](docs/screenshots/vbss.webp)

*&#128247; VBSS decoder command-line help*

![VBSE encoder command-line help](docs/screenshots/vbse.webp)

*&#128247; VBSE encoder command-line help*

## Notes

### Recovery quality

VBS protects each block with an 8-bit checksum (CRC-8 in VBS 1.x and additive SUM-8 in VBS 2.0+). AmigaDOS checksums for MFM sector headers and data are 16-bit, and their blind spots overlap. VHS interference can therefore cause many checksum failures (often loosely called CRC errors) and, more dangerously, false-positive blocks whose corrupted data still passes a checksum. The original Amiga restore aborts at the first track that remains incomplete after its three repeats; VBSS keeps processing and tries to recover as much as the recording allows.

Depending on the capture and selected options, VBSS combines these selection, recovery, and validation procedures:

- Collects repeated block reads and ranks them by checksum validity, agreement across independent reads, header and data distance, and plausibility; reads from a confirmed different track pass are excluded.
- Can compensate for unstable capture timing and geometry by re-sampling nearby slot phases and x/y positions, applying per-row time-base correction when x anchors are detected, and scanning neighboring track windows for missed data (`--slot-phase-jitter`, `--y0-jitter`, `--col-jitter`, `--tbc`, `--scan-track-neighbors`).
- Reassembles MFM tracks and validates sector data checksums; `--repair-blocks sync,number` can repair damaged VBS sync markers and block numbers from the expected layout.
- Searches alternative observed block reads and bounded combinations, keeping a repair only when it improves damaged sectors without breaking or changing valid ones.
- With the corresponding `--repair-blocks` options, applies specialized recovery for missing or ghost sector slots and can bit-vote blocks from at least three independent reads.
- For difficult sectors, `--repair-blocks` can synthesize block candidates by mixing byte columns, lines, sparse lines, or rows, and recognize known payload patterns such as fill data or XCopy. Candidate repairs are constrained by block and sector checks.
- With `--verify-amiga-dos`, adds AmigaDOS checksum validation and can use it to repair sectors after MFM reconstruction.
- With `--id --repair-blocks adf-w`, uses matching ADF-W per-track CRC16 signatures to resolve a track only when a unique reconstruction is confirmed. `--probing raw` can preserve uncertain carrier bits for this repair. A successful TOSEC whole-image match provides an additional independent confirmation.

VBSS reports remaining bad or missing sectors and marks checksum-valid sectors without independent support as unconfirmed. Passing checksums alone cannot guarantee a perfect ADF. The cause of an error may be impossible to determine: it could have been present when the disk was backed up to VHS, introduced by interference or tape age, or caused while capturing VHS to a PC (for example, dropped frames or an unreliable grabber).

### Advanced

- `vbss` or `vbss --help` displays the complete list of command-line parameters with descriptions.
- `vbss --wizard` opens a small helper for selecting and reviewing decoder parameters before starting a run.
- `vbss capture.avi --inspect` opens the inspector for browsing and debugging the `.vbss` dump associated with the video. Use `vbss capture.avi --inspect path\to\dump.vbss` to select a specific dump.
- `vbss --restore-browser "path\to\restore-dir"` opens the [Restore Browser](#restore-browser) for a previous recovery output directory containing `index.json`.

## References

- [Original Amiga Video Backup System sources and reference implementation](https://github.com/hugo-lyppens/VideoBackupSystem) by Hugo Lyppens.
- [Decoder guide](docs/README.md), [encoder guide](docs/ENCODER.md), and [release build guide](docs/DIST.md).
- [Polish Amiga Floppy Preservation Group tools](https://www.pafpg.pl/tools) and [GitHub repositories](https://github.com/PAFPG).

## Credits & AI Disclosure

[![Polish Amiga Floppy Preservation Group](docs/userbar-blue.png)](https://www.pafpg.pl)

Developed by the [Polish Amiga Floppy Preservation Group](https://www.pafpg.pl).
See [AUTHORS.md](AUTHORS.md) for project and upstream attribution. AI tools
assisted with parts of the software and documentation. Human maintainers reviewed
and tested the final work and remain responsible for it.

## License

VBSS is released under the [MIT License](LICENSE). Copyright (c) 2026 Polish Amiga Floppy Preservation Group.
