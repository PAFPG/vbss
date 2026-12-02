# VBS Structure And Recording Layout

This document consolidates the format description and terminology for VBS disk recordings. It uses one consistent vocabulary throughout:

- `frame` for one logical VBS frame
- `slot` for one block position inside a frame
- `VBS block` or `visual block` for the 17 x 352 logical rectangle stored in one slot
- `header row` for the first row of a VBS block
- `data row` for one of the remaining 16 rows
- `bit cell` for the smallest logical cell in the 352 x 272 grid
- `carrier cell` for one fixed visual carrier segment inside an encoded field
- `block number` for the block position within a track
- `track` for the reconstructed floppy track
- `RS block` for one of the three vertically stacked blocks in a FAST RS frame
- `RS block header` for the two-row header at the start of each RS block
- `RS block data` for the 86 payload rows inside an RS block
- `RS block trailer` for the single-row end marker of an RS block
- `RS chunk` for the full interleaved Reed-Solomon protected data unit

## 1. Overall Hierarchy

```text
video
└── disk
    └── track
        └── repeat
            └── frame
                └── slot
                    └── VBS block
                        ├── header row
                        └── data rows
                            └── bit cell
```

The key distinction is:

- `slot` means where a block appears inside one frame
- `block number` means where that block belongs inside one track

Those two concepts are not interchangeable.

## 2. Core PAL Parameters

| Item                   |  Value | Meaning                                    |
| ---------------------- | -----: | ------------------------------------------ |
| Frame width            |    352 | Logical columns per frame                  |
| Frame height           |    272 | Logical rows per frame                     |
| Block height           |     17 | Rows per VBS block                         |
| Blocks per frame       |     16 | Slots per frame                            |
| Frames per track       |      6 | Frames in one logical track pass           |
| Track repeat count     |      3 | Full repeats of each track                 |
| Blocks per track       |     94 | Real data blocks per track                 |
| Bytes per visual block |     64 | Data bytes stored in one VBS block         |
| Sectors per track      |     11 | Amiga sectors reconstructed from one track |
| Sector payload size    |  512 B | User payload per sector                    |
| Sector slot size       | 1088 B | Full MFM sector window                     |
| Total tracks           |    160 | Standard double-density floppy layout      |

Derived sizes:

- One track recording span: `6 x 3 = 18` frames
- One logical pass through a track: `6 x 16 = 96` slot observations
- One full repeated track capture: `18 x 16 = 288` slot observations
- One ADF track payload: `11 x 512 = 5632 B`
- Full ADF size: `160 x 5632 = 901120 B`

## 2a. Core NTSC Parameters

NTSC keeps the same logical frame width and the same `17`-row slot height as PAL. The difference is the shorter logical frame height, so NTSC has fewer slots per frame, not more.

| Item                   |  Value | Meaning                                    |
| ---------------------- | -----: | ------------------------------------------ |
| Frame width            |    352 | Logical columns per frame                  |
| Frame height           |    221 | Logical rows per frame                     |
| Block height           |     17 | Rows per VBS block                         |
| Blocks per frame       |     13 | Slots per frame                            |
| Frames per track       |      8 | Frames in one logical track pass           |
| Track repeat count     |      3 | Full repeats of each track                 |
| Blocks per track       |     94 | Real data blocks per track                 |
| Bytes per visual block |     64 | Data bytes stored in one VBS block         |
| Sectors per track      |     11 | Amiga sectors reconstructed from one track |
| Sector payload size    |  512 B | User payload per sector                    |
| Sector slot size       | 1088 B | Full MFM sector window                     |
| Total tracks           |    160 | Standard double-density floppy layout      |

Derived sizes:

- One track recording span: `8 x 3 = 24` frames
- One logical pass through a track: `8 x 13 = 104` slot observations
- One full repeated track capture: `24 x 13 = 312` slot observations
- One ADF track payload: `11 x 512 = 5632 B`
- Full ADF size: `160 x 5632 = 901120 B`

## 3. Frame Layout

A `frame` is one logical VBS image mapped to a `352 x 272` grid.

It is divided into 16 vertical `slots`, each exactly 17 rows high:

```text
frame
├── slot 00 -> rows 0..16
├── slot 01 -> rows 17..33
├── slot 02 -> rows 34..50
├── ...
└── slot 15 -> rows 255..271
```

So the full frame geometry is:

```text
16 slots x 17 rows = 272 rows
```

In interlaced work, one analyzed field is still mapped onto the same logical `352 x 272` grid. The logical frame does not change, only the source image from which it is sampled.

### VBS 3.x PAL Top White Marker

The Amiga `VideoBackupSystem-3.2_PAL` code allocates `3` extra raster lines above the logical frame and pre-fills the left edge of those lines with white before passing the actual `352 x 272` frame area to the low-level video writer.

Empirically, the same visual marker is present in captured PAL material from VBS `3.1` and `3.2`, and it may also exist in `3.0`. Because of that, the decoder now treats this marker as a practical `VBS 3.0+` indicator when it is detected reliably.

For the PAL build, this marker has these properties:

| Item                     |    Value | Meaning                              |
| ------------------------ | -------: | ------------------------------------ |
| Extra top lines          |      `3` | Raster lines above the logical frame |
| Frame bytes per row      |     `44` | `352 / 8` in 1 bpp packed form       |
| White bytes at left edge |     `13` | Leftmost bytes forced to `0xFF`      |
| White width              | `104 px` | `13 x 8` visible white pixels        |

This means the real emitted PAL picture may start with a white `104 x 3` marker touching the left edge of the active encoded area.

Important distinctions:

- this marker is generated intentionally by the VBS 3.2 PAL program, not by the decoder
- it sits above the logical `352 x 272` frame, not inside the logical slot grid
- after resampling, filtering, deinterlacing, or vertical blur, it may appear as a single bright top line rather than three clearly separated source rows
- because it touches the first encoded column, it can look like a white rectangle fused with the start of sync or data content

Decoder implication:

- if this top white marker is detected reliably, it should be treated as explicit top padding preceding the logical frame
- marker detection is shared for FAST and disk inputs so the decoder can report `VBS 3.0+` consistently when it is present
- the current geometry correction is applied only to FAST file-backup headers, not to Floppy Backup data
- the current decoder also has a small FAST-RS fallback that retries a few downward `y0` shifts when the initial geometry appears to include this padding and chunk decode would otherwise start above the real logical frame
- this correction is specific to recordings that preserve the VBS 3.2 PAL top marker and should not be assumed for all VBS sources

## 4. VBS Block Layout

One `VBS block` occupies one slot and has this logical size:

```text
17 rows x 352 bit cells
```

In packed bitplane terms, that is:

```text
17 rows x 44 bytes
```

Each block contains:

- 1 `header row`
- 16 `data rows`

### Header Row

The header row is split into four encoded fields:

```text
0..........9  10........21  22.......31  32........43
| sync mark |  checksum   | block hi | block low |
```

Field widths:

- sync mark: 10 carrier cells
- checksum: 12 carrier cells
- block high byte: 10 carrier cells
- block low byte: 12 carrier cells

The header row identifies the block type, validates the block, and stores the block number within the track.

### Data Rows

Each of the 16 data rows stores four encoded bytes:

```text
0..........9  10........21  22.......31  32........43
|  byte 0   |   byte 1    |  byte 2   |   byte 3    |
```

This gives:

```text
16 rows x 4 bytes = 64 bytes per VBS block
```

## 5. Bit Cells, Carrier Cells, And Encoded Segments

A `bit cell` is the smallest logical cell in the VBS grid. It is one black-or-white position in the `352 x 272` logical frame.

A `carrier cell` is the smallest fixed visual carrier region inside an encoded segment. Carrier cells are not the same thing as bit cells:

- `bit cell` describes the logical frame grid
- `carrier cell` describes the fixed visual substructure of an encoded field

Typical encoded fields use these carrier-cell widths:

- 10 carrier cells for one even-style encoded byte
- 12 carrier cells for one odd-style encoded byte
- 10 carrier cells for the sync-style header field

So the local hierarchy is:

```text
bit cell
-> carrier cell
-> encoded segment
-> block row
```

When working in field space, one logical bit cell has size:

```text
bit_cell_width  = field_bbox_width / 352
bit_cell_height = field_bbox_height / 272
```

## 6. Recording Phases

A VBS floppy recording is structured as a continuous sequence of frame groups:

1. First-block sync frames
2. Backup header frames
3. Track-sync frames
4. Data frames for all tracks
5. Final track-sync frames

### First-Block Sync Frames

These frames contain a repeated first-block sync marker rendered as strong vertical bars. Their purpose is to let the decoder lock onto the recording, stabilize timing, and establish one fixed analysis region.

### Backup Header Frames

After sync comes the backup header area. One header marker (BACKUPSYNC, slot 1) announces the section, and the actual backup header is repeated for redundancy. The slot layout depends on the VBS version: VBS 2.x and newer write four copies to slots 3, 5, 7 and 9 (floppy and FileSystem backups alike), while VBS 1.x (crc8 checksums) writes two adjacent copies to slots 3 and 4. The decoder counts the slot 4 copy only when slot 3 also decodes as a header at the same alignment, because a VBS 2.x+ frame aligned one block too high shows its slot 3 copy in slot 4. The header carries:

- backup type
- ASCII backup name
- backup date stamp

### Track-Sync Frames

Track-sync frames separate the header area from the data stream. They mark the handoff from metadata to track content.

### Data Frames

The data phase contains the actual floppy content. Each data frame holds 16 slots, and each track occupies 18 frames because the same six-frame track pass is repeated three times.

### Final Track-Sync Frames

After the last track, track-sync frames appear again to close the recording.

## 7. Track And Repeat Structure

One logical `track` is recorded as:

```text
repeat 0 -> 6 frames
repeat 1 -> 6 frames
repeat 2 -> 6 frames
```

So one track spans 18 frames total.

Each six-frame pass provides 96 slot observations, but only 94 distinct `block numbers` carry real track data. Across all three repeats, the decoder sees 288 observations and chooses the best candidate for each block number.

Tracks are stored one after another with a fixed stride of 18 frames starting from the first real data frame. There are no extra sync frames between consecutive tracks.

For a full floppy:

- 160 tracks are recorded (not linear order: 1,0,3,2,5,4,...,159)
- each track spans 18 frames
- total data-frame count is `160 x 18 = 2880`

The recorded track order is not assumed from frame position alone. The final track number is recovered from the sector metadata carried inside the reconstructed track.

### Block-Number Comparison Tables

The tables below compare the per-slot expected block numbers used by the current decoder for `VBS1` and `VBS2+`, but grouped by frame so the full 18-frame or 24-frame cycle is easier to scan.

- `Repeat` is 1-based and follows the logical repeat order inside one track.
- `Frame in repeat` is the frame index inside that repeat.
- `Frame in track` is the absolute frame index inside one full logical track.
- Slot sequences inside each table cell are listed in ascending slot order: `slot 1 -> slot N`.
- `TS` means a non-data slot beyond block `93` for that logical track.
- `VBS2+` uses the canonical repeat offsets `10 / 5 / 0`.
- `VBS1` uses the simpler decoder-side inferred repeat offsets `6 / 11 / 0`.

For PAL this means `3 repeats x 6 frames = 18 frames` per track.
For NTSC this means `3 repeats x 8 frames = 24 frames` per track.

#### PAL

| Repeat | Frame in repeat | Frame in track | VBS1 slots 1-16                                 | VBS2+ slots 1-16                                |
| ------ | --------------- | -------------- | ----------------------------------------------- | ----------------------------------------------- |
| 1      | 0               | 0              | 6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5           | 10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9           |
| 1      | 1               | 1              | 22,23,24,25,26,27,28,29,30,31,16,17,18,19,20,21 | 26,27,28,29,30,31,16,17,18,19,20,21,22,23,24,25 |
| 1      | 2               | 2              | 38,39,40,41,42,43,44,45,46,47,32,33,34,35,36,37 | 42,43,44,45,46,47,32,33,34,35,36,37,38,39,40,41 |
| 1      | 3               | 3              | 54,55,56,57,58,59,60,61,62,63,48,49,50,51,52,53 | 58,59,60,61,62,63,48,49,50,51,52,53,54,55,56,57 |
| 1      | 4               | 4              | 70,71,72,73,74,75,76,77,78,79,64,65,66,67,68,69 | 74,75,76,77,78,79,64,65,66,67,68,69,70,71,72,73 |
| 1      | 5               | 5              | 86,87,88,89,90,91,92,93,TS,TS,80,81,82,83,84,85 | 90,91,92,93,TS,TS,80,81,82,83,84,85,86,87,88,89 |
| 2      | 0               | 6              | 11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10           | 5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4           |
| 2      | 1               | 7              | 27,28,29,30,31,16,17,18,19,20,21,22,23,24,25,26 | 21,22,23,24,25,26,27,28,29,30,31,16,17,18,19,20 |
| 2      | 2               | 8              | 43,44,45,46,47,32,33,34,35,36,37,38,39,40,41,42 | 37,38,39,40,41,42,43,44,45,46,47,32,33,34,35,36 |
| 2      | 3               | 9              | 59,60,61,62,63,48,49,50,51,52,53,54,55,56,57,58 | 53,54,55,56,57,58,59,60,61,62,63,48,49,50,51,52 |
| 2      | 4               | 10             | 75,76,77,78,79,64,65,66,67,68,69,70,71,72,73,74 | 69,70,71,72,73,74,75,76,77,78,79,64,65,66,67,68 |
| 2      | 5               | 11             | 91,92,93,TS,TS,80,81,82,83,84,85,86,87,88,89,90 | 85,86,87,88,89,90,91,92,93,TS,TS,80,81,82,83,84 |
| 3      | 0               | 12             | 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15           | 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15           |
| 3      | 1               | 13             | 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 | 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 |
| 3      | 2               | 14             | 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47 | 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47 |
| 3      | 3               | 15             | 48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63 | 48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63 |
| 3      | 4               | 16             | 64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79 | 64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79 |
| 3      | 5               | 17             | 80,81,82,83,84,85,86,87,88,89,90,91,92,93,TS,TS | 80,81,82,83,84,85,86,87,88,89,90,91,92,93,TS,TS |

#### NTSC

The `NTSC` table applies the same current decoder formulas to NTSC geometry: `13` slots per frame, `8` frames per repeat, `94` real blocks per track.

| Repeat | Frame in repeat | Frame in track | VBS1 slots 1-13                        | VBS2+ slots 1-13                       |
| ------ | --------------- | -------------- | -------------------------------------- | -------------------------------------- |
| 1      | 0               | 0              | 6,7,8,9,10,11,12,0,1,2,3,4,5           | 10,11,12,0,1,2,3,4,5,6,7,8,9           |
| 1      | 1               | 1              | 19,20,21,22,23,24,25,13,14,15,16,17,18 | 23,24,25,13,14,15,16,17,18,19,20,21,22 |
| 1      | 2               | 2              | 32,33,34,35,36,37,38,26,27,28,29,30,31 | 36,37,38,26,27,28,29,30,31,32,33,34,35 |
| 1      | 3               | 3              | 45,46,47,48,49,50,51,39,40,41,42,43,44 | 49,50,51,39,40,41,42,43,44,45,46,47,48 |
| 1      | 4               | 4              | 58,59,60,61,62,63,64,52,53,54,55,56,57 | 62,63,64,52,53,54,55,56,57,58,59,60,61 |
| 1      | 5               | 5              | 71,72,73,74,75,76,77,65,66,67,68,69,70 | 75,76,77,65,66,67,68,69,70,71,72,73,74 |
| 1      | 6               | 6              | 84,85,86,87,88,89,90,78,79,80,81,82,83 | 88,89,90,78,79,80,81,82,83,84,85,86,87 |
| 1      | 7               | 7              | TS,TS,TS,TS,TS,TS,TS,91,92,93,TS,TS,TS | TS,TS,TS,91,92,93,TS,TS,TS,TS,TS,TS,TS |
| 2      | 0               | 8              | 11,12,0,1,2,3,4,5,6,7,8,9,10           | 5,6,7,8,9,10,11,12,0,1,2,3,4           |
| 2      | 1               | 9              | 24,25,13,14,15,16,17,18,19,20,21,22,23 | 18,19,20,21,22,23,24,25,13,14,15,16,17 |
| 2      | 2               | 10             | 37,38,26,27,28,29,30,31,32,33,34,35,36 | 31,32,33,34,35,36,37,38,26,27,28,29,30 |
| 2      | 3               | 11             | 50,51,39,40,41,42,43,44,45,46,47,48,49 | 44,45,46,47,48,49,50,51,39,40,41,42,43 |
| 2      | 4               | 12             | 63,64,52,53,54,55,56,57,58,59,60,61,62 | 57,58,59,60,61,62,63,64,52,53,54,55,56 |
| 2      | 5               | 13             | 76,77,65,66,67,68,69,70,71,72,73,74,75 | 70,71,72,73,74,75,76,77,65,66,67,68,69 |
| 2      | 6               | 14             | 89,90,78,79,80,81,82,83,84,85,86,87,88 | 83,84,85,86,87,88,89,90,78,79,80,81,82 |
| 2      | 7               | 15             | TS,TS,91,92,93,TS,TS,TS,TS,TS,TS,TS,TS | TS,TS,TS,TS,TS,TS,TS,TS,91,92,93,TS,TS |
| 3      | 0               | 16             | 0,1,2,3,4,5,6,7,8,9,10,11,12           | 0,1,2,3,4,5,6,7,8,9,10,11,12           |
| 3      | 1               | 17             | 13,14,15,16,17,18,19,20,21,22,23,24,25 | 13,14,15,16,17,18,19,20,21,22,23,24,25 |
| 3      | 2               | 18             | 26,27,28,29,30,31,32,33,34,35,36,37,38 | 26,27,28,29,30,31,32,33,34,35,36,37,38 |
| 3      | 3               | 19             | 39,40,41,42,43,44,45,46,47,48,49,50,51 | 39,40,41,42,43,44,45,46,47,48,49,50,51 |
| 3      | 4               | 20             | 52,53,54,55,56,57,58,59,60,61,62,63,64 | 52,53,54,55,56,57,58,59,60,61,62,63,64 |
| 3      | 5               | 21             | 65,66,67,68,69,70,71,72,73,74,75,76,77 | 65,66,67,68,69,70,71,72,73,74,75,76,77 |
| 3      | 6               | 22             | 78,79,80,81,82,83,84,85,86,87,88,89,90 | 78,79,80,81,82,83,84,85,86,87,88,89,90 |
| 3      | 7               | 23             | 91,92,93,TS,TS,TS,TS,TS,TS,TS,TS,TS,TS | 91,92,93,TS,TS,TS,TS,TS,TS,TS,TS,TS,TS |

## 8. Block Encoding Model

Each VBS block stores 64 encoded bytes. Those bytes represent a visual form of the floppy data stream rather than the final sector payload directly.

The header row contains:

- a data-block sync mark
- a block checksum
- the block number split into high and low bytes

The data rows contain four encoded bytes per row. Encoded fields alternate between even-style and odd-style forms. One visual carry bit is embedded in the encoding so byte-to-byte continuity can be preserved across the reconstructed stream.

If the sampled bitplane is shifted by one bit, the entire decoded block can still be normalized by applying one right shift before validation.

## 9. Redundancy And Block Selection

Every track is recorded three times, so each block number usually appears in three independent copies.

Only candidates with an expected data-block sync marker are considered for normal track assembly. Blocks decoded from a track pass whose own sector headers name a different track than the dump are foreign: they are not candidates in Phase 2 merge or repair, are not harvested from neighbouring `--scan-track-neighbors` windows, and are stored in `.vbss` selection infos as ineligible with the reason `block from another track pass`. Among those candidates, blocks are ranked by a multi-part comparison that prefers, in this order:

- blocks whose normalized checksum matches
- payloads confirmed by more independent source frames (Phase 2 merge and the saved selection infos): frames that decoded the identical payload and belong to a track pass whose own sector headers name the dump's track number; passes are split by the frame's block base and slot rotation, jitter variants and duplicated captures of one frame confirm once, and frames of a neighbouring track pass or blocks without a frame report do not confirm
- lower checksum-field mismatch distance
- lower header-sync mismatch distance
- lower average data-field mismatch distance
- higher overall plausibility score

The current decoder also has one conservative recovery path for damaged block headers. When a slot contains payload data but the header row is partially unreadable, the decoder may synthesize a repaired candidate by restoring the expected data sync, and when the frame layout is sufficiently constrained, also restoring the expected block number and checksum. These repaired candidates are intentionally penalized in selection so that genuine fully decoded headers still win whenever they exist.

The same conservative repair path is also used when a slot decodes with an expected data sync but an out-of-range block number. In that case the decoder may repair the primary frame-slot block by substituting the expected in-range block number and a matching checksum, so the saved `.vbss` no longer reports that slot as out of range.

An in-range number can also be wrong. With the `number` repair enabled, a slot with an expected data sync and a bad checksum is reassigned when the recognized frame layout gives a different expected block number. The repair replaces the block in both the candidate list and the frame report; it does not leave a candidate in the incorrect block's pool. Payload and stored checksum are preserved. If the number was the only error, checksum validation succeeds after this change; otherwise the block remains a checksum-bad candidate of its expected number. Checksum-valid blocks and frames without a recognized expected number are not remapped by this rule.

For legacy `.vbss` dumps that still contain the original out-of-range slot block, merge and inspection code can additionally synthesize a block-number-remap candidate that keeps the same payload and header sync but substitutes the expected in-range block number for selection purposes. This remap is stored explicitly as a repair annotation in `.vbss` and is shown in the GUI and very-verbose CLI output.

When such a repair is used, the repaired block carries explicit repair annotations in the dump and GUI so it is clear which header fields were synthesized.

The plausibility score is still part of the current selection logic. It is a combined quality value that:

- rewards an expected normalized sync marker
- rewards a matching normalized checksum
- penalizes header-sync Hamming distance
- penalizes checksum-field Hamming distance
- penalizes average data-field Hamming distance

FileSystem, FAST, and FASTCOMPR restores write a separate dump format (`"format": "vbsdecode-file-dump"`, see `src/vbsdecode/_vbs_file_dump.py`) with chunk reports and per-frame reports: sampled bbox and row offset, the VBS block of every slot (Standard) or the absolute TOP/MID/BOTTOM RS block numbers (FAST/FASTCOMPR), and the restore's verdict per slot (`ok`, `bad`, `none`). The `--inspect` inspector reads it as-is; floppy merge paths reject or skip it.

In the saved `.vbss` dump, only the aggregate data-distance sum used to derive that average is stored for each block. The full per-byte distance tuple is no longer persisted, repeated block payloads are stored once per track in a shared block table and referenced by index from the main candidate lists and frame reports, and per-slot `block_selection_infos` diagnostics persist the selected decision. This keeps reload faster and avoids serializing the same decoded block many times.

Floppy frame reports also persist `decoded_track_nr`, `repeat_number`, and `slot_statuses`. The decoder identifies the track from its pass and the repeat from block rotation, independent of dropped capture frames. The inspector reads these fields without rechecking checksums or deriving tracks and repeats from fixed frame strides. When reports overlap, the report belonging to the decoded track takes precedence over a neighbouring track's window. Missing metadata stays unknown; older dumps need regeneration. The dump version remains v1.

The decoder also stores the values the inspector would otherwise compute:

- `slot_block_numbers` (frame report): the block number per slot. A valid decoded number is kept; a missing, out-of-range or checksum-bad one is replaced by the expected number from the frame rotation or the track's learned layout. Slots without a recognized header have no number.
- `N bad candidates` (`slot_errors` category): a block number whose two or three eligible reads, as counted by the stored block selection, all fail the VBS checksum.
- `remap_sources` (track): `[block index, frame number, slot index]` of each block-number remap appended after the frame blocks.
- `header_backupsync_slot` and `header_tracksync_slot` (`video_geometry`): the header frame slots of the BACKUPSYNC marker and of TRACKSYNC, next to `header_block_indices`.
- `phase2_result` (disk): `bad_sectors` and `unconfirmed_sectors` as `[track, sector]` pairs from the video decode's Phase 2. Direct `.vbss` merges do not rewrite the dump, so their results are not stored.

The inspector shows these fields as stored. Dumps written before them show no block numbers, bad sectors or header slot layout until they are regenerated.

This redundancy is one of the main reasons the format remains decodable even when one or two repeats are visually degraded.

## 10. Raw Track Assembly

Recovered VBS blocks are reassembled into one raw track stream.

Each block contributes 64 encoded bytes, which expand into 128 bytes of raw MFM-style track data. With 94 blocks per track, that yields:

```text
94 x 128 = 12032 bytes
```

An additional 4-byte tail is retained for boundary alignment, so the assembled raw track stream is:

```text
12032 + 4 = 12036 bytes
```

This raw stream is the intermediate representation from which sector windows are decoded.

## 11. Sector Layout

The assembled raw track stream is interpreted as 11 consecutive Amiga MFM sector windows. Each sector window is 1088 bytes long.

### Sector Window Layout

One sector window has this logical structure:

```text
[0:4]      sync words
[4:8]      sector info odd
[8:12]     sector info even
[12:28]    label odd
[28:44]    label even
[44:48]    header checksum odd
[48:52]    header checksum even
[52:56]    data checksum odd
[56:60]    data checksum even
[60:572]   payload odd
[572:1084] payload even
```

The sector sync words are part of the logical sector layout even when they are restored at sector-decode time rather than stored directly in the assembled raw stream.

In other words:

- each sector window is 1088 bytes wide
- the first 4 bytes are reserved for the sector sync words
- the remaining 1084 bytes carry the encoded info, label, checksums, and payload

### Sync Words

Each sector begins with the standard Amiga sync pattern `0x4489 0x4489`.

Those sync words are logically present at the start of every sector window, but the assembled raw track stream keeps them implicit. They are restored when the sector window is interpreted.

### Sector Information Field

The sector information field is stored as one odd/even pair of 32-bit values. Once recombined, it yields:

- sector type
- track number
- sector number
- sectors remaining in the track

### Label Field

The label area is also stored in odd/even form and occupies 16 logical bytes. In normal disk images it is usually all zeros, but structurally it remains part of every sector.

### Header Checksum And Data Checksum

Two checksum fields follow:

- one for the sector header area
- one for the sector payload area

Each checksum is stored in odd/even form. The checksum logic operates on the encoded longwords inside the sector representation, not on the already-decoded payload bytes.

### Payload Field

The payload occupies 512 decoded bytes, but inside the sector window it is stored as two parallel halves:

- 512 bytes worth of odd-position bits
- 512 bytes worth of even-position bits

This is the standard Amiga odd/even encoding model.

### Odd/Even Reconstruction

Each 32-bit logical value is represented by two encoded longwords:

```text
odd  = bits in odd positions
even = bits in even positions
value = (odd << 1) | even
```

The same principle is used for the sector information field, label field, checksum fields, and payload data.

### Data Checksum Semantics

The payload checksum is computed across the encoded odd/even payload longwords by XOR accumulation. Clock-bit positions are masked out, so the checksum tracks only the data-bearing bit positions.

### Relation Between Raw Track And Sector Windows

The assembled raw track stream is `12036` bytes long.

The 11 sector windows cover the first:

```text
11 x 1088 = 11968 bytes
```

Within those sector windows, the sync words are logically present but restored during sector interpretation. The remaining bytes at the end of the raw track remain outside the 11 decoded sector windows and belong to the reconstructed continuous track stream rather than to an additional full sector.

## 12. ADF Output Layout

Once all 11 sectors of a track are decoded, their 512-byte payloads are concatenated into one ADF track payload:

```text
11 x 512 = 5632 bytes per track
```

The final ADF image is just the 160 reconstructed track payloads laid out back to back:

```text
adf_offset = track_number x 5632
```

So the full image size is:

```text
160 x 5632 = 901120 bytes
```

## 13. File Backup Variants

The sections above describe the floppy-backup path, where the video stream ultimately reconstructs disk tracks, sectors, and an ADF image.

VBS also supports file-backup recordings. In those recordings, the common outer structure is still the same:

- sync frames establish lock and the analysis region
- backup header frames identify the backup kind and label
- track-sync frames mark the transition into content

After that point, the payload is no longer interpreted as floppy tracks. Instead, the stream carries file-backup content made of:

- a serialized file tree describing directories and files
- one or more payload chunks containing the file data itself

The FAST file-backup variants are only available in VBS 2.0 and later. Earlier VBS versions use the standard `FileSystem` path rather than the FAST transport.

### FileSystem

The standard `FileSystem` variant stores the file tree first and then stores the file payload as ordinary content chunks.

In this mode:

- chunk alignment is recovered from the visual data stream
- payload bytes are taken directly from the decoded chunks
- no Reed-Solomon layer is used
- robustness comes from repeated sync structure, per-block validation, and chunk-level recovery

### FileSystem FAST

The `FileSystem FAST` variant, available from VBS 2.0 onward, switches to a chunked transport optimized for faster recovery.

In this mode:

- chunks carry their own offset and length metadata
- the file tree and payload can be reconstructed from independently decoded chunks
- Reed-Solomon protection is used on the transported chunk data

### FileSystem FAST Compressed

The `FileSystem FAST Compressed` variant, also available from VBS 2.0 onward, uses the same FAST chunk transport as `FileSystem FAST`, but adds compression to the payload representation.

In this mode:

- chunks are still independently addressed
- Reed-Solomon protection is still used
- payload data is compressed before final materialization into restored file contents
- the compressed payload uses a DCG byte-stream format
- DCG stores a mix of literal data and backward-copy references, so repeated byte sequences can be reconstructed from earlier output
- decompression happens after Reed-Solomon correction and before the restored file bytes are assembled

### FAST RS Frame Layout

The FAST file-backup variants (`FileSystem FAST` and `FileSystem FAST Compressed`) use a different frame layout from the floppy-backup path. Instead of 16 slots of 17-row VBS blocks, each frame carries three `RS blocks` stacked vertically inside the same 352-column logical grid. The vertical geometry follows the active video system: PAL samples `272` rows, while VBS 3.2 NTSC samples `221` rows.

#### RS Frame Parameters

| Item                   |              PAL |             NTSC | Meaning                           |
| ---------------------- | ---------------: | ---------------: | --------------------------------- |
| RS frame height        |              272 |              221 | Logical rows per RS frame         |
| RS blocks per frame    |                3 |                3 | Stacked blocks: top, mid, bottom  |
| RS block header rows   |                2 |                2 | Header at the start of each block |
| RS block data rows     |               86 |               69 | Payload rows per block            |
| RS block trailer rows  |                1 |                1 | Trailer at the end of each block  |
| RS block total rows    |               89 |               72 | 2 header + data + 1 trailer       |
| Empty separator rows   |                2 |                2 | Between consecutive blocks        |
| RS bytes per line      |                3 |                3 | Decoded payload bytes per row     |
| RS block data bytes    |              258 |              207 | data rows x 3 bytes               |
| RS block trailer value | `0x44 0x44 0x44` | `0x44 0x44 0x44` | Fixed marker for block boundary   |

Derived sizes:

- PAL: `89 = 2 + 86 + 1`, then `272 = 1 + 89 + 2 + 89 + 2 + 89`
- NTSC: `72 = 2 + 69 + 1`, then `221 = 1 + 72 + 2 + 72 + 2 + 72`

#### RS Frame Row Map

The PAL row map below is the reference example. NTSC uses the same three-block pattern, but each payload span is `69` rows instead of `86`, so the second and third block boundaries shift upward accordingly.

Each RS frame is divided into exactly 272 rows:

```text
row   0           empty (1 row)
rows  1..2        top block header (2 rows)
rows  3..88       top block data (86 rows)
row   89          top block trailer
rows  90..91      empty separator (2 rows)
rows  92..93      mid block header (2 rows)
rows  94..179     mid block data (86 rows)
row   180         mid block trailer
rows  181..182    empty separator (2 rows)
rows  183..184    bottom block header (2 rows)
rows  185..270    bottom block data (86 rows)
row   271         bottom block trailer
```

So the inter-block stride is 91 rows (89 block rows + 2 empty separator rows), and for a full frame:

```text
1 empty + 89 (top) + 2 empty + 89 (mid) + 2 empty + 89 (bottom) = 272
```

#### RS Block Header

Each RS block begins with a two-row header. The block number is encoded across both header rows using six XOR masks (`BH0` through `BH5`):

| Mask | Value  |
| ---- | ------ |
| BH0  | `0xDB` |
| BH1  | `0x0F` |
| BH2  | `0xF0` |
| BH3  | `0xAA` |
| BH4  | `0x33` |
| BH5  | `0x00` |

The two header rows together carry `2 x 3 = 6` bytes. Each byte is the block number XOR-ed with the corresponding mask. This allows the decoder to recover the block number and validate it against the expected sequence.

The three blocks within one frame carry consecutive block numbers. If the mid block is block `N`, then the top block is `N - 1` and the bottom block is `N + 1`.

#### RS Block Trailer

Each RS block ends with a single trailer row containing the fixed pattern `0x44 0x44 0x44`. The trailer confirms the block boundary and can be used for alignment validation.

#### RS Block Data

Each of the 86 data rows in an RS block encodes 3 payload bytes, giving 258 bytes per block. Data bytes are encoded visually using the same bitplane representation as the floppy path: each row is packed into 44 bytes (352 bits), and the payload is recovered by decoding the 3 leftmost complete bytes from the packed row.

#### RS Chunk Header

Before data frames begin, a chunk header preamble occupies three consecutive frames. The chunk header carries a 9-byte marker followed by 9 bytes of metadata:

- bytes 0..3: chunk offset (big-endian unsigned 32-bit)
- bytes 4..7: chunk length (big-endian unsigned 32-bit)
- byte 8: checksum (low 8 bits of the sum of bytes 0..7)

During the preamble phase the 18 header+metadata bytes (3 header-marker rows + 3 metadata rows) are repeated down the 272 rows of each frame with an 8-row period, and each preamble frame is displayed multiple times to ensure capture reliability. The first marker of a correctly aligned frame sits on logical row 7, so the first marker row found only fixes the row phase: the decoder shifts the bbox to the nearest position that puts a marker on row 7 (a marker on row 0 means the bbox is one row too high).

#### RS Chunk Assembly

Across the data frames that follow the preamble, the decoder collects RS blocks by their block number. Three consecutive blocks are decoded per frame, and frames advance until all required blocks are present.

The collected block payloads are concatenated in block-number order to form the raw RS chunk. This chunk is then passed through Reed-Solomon correction (see below) before being interpreted as file-tree or file-payload data.

### Where Reed-Solomon Is Used

Reed-Solomon protection is used in these file-backup variants:

- `FileSystem FAST`
- `FileSystem FAST Compressed`

It is not used in:

- `FileSystem`
- `Floppy Backup` - AmigaDOS disk recordings described earlier in this document

## 14. Optional Reed-Solomon Protection

When Reed-Solomon protection is present, it is part of the FAST file-backup path rather than the Floppy Backup path.

In that mode:

- 239 data bytes become 255 coded bytes
- 16 parity bytes are added per codeword
- codewords are interleaved across the stream
- up to 8 erroneous bytes per codeword can be corrected

This protection is used by `FileSystem FAST` and `FileSystem FAST Compressed`.

Those two RS-protected FAST variants are available only in VBS 2.0 and later.

When it is not used, robustness comes only from the repeated video structure and from block- or chunk-level validation.

### RS Interleaving

The RS chunk is not a simple sequence of codewords laid end to end. Instead, the raw bytes are interleaved across all codewords in the chunk.

If the chunk contains `numcw` codewords of 255 bytes each, the byte at position `j * numcw + cw` in the raw chunk belongs to codeword `cw` at symbol position `j`. In other words, the first `numcw` bytes of the raw chunk carry symbol 0 of every codeword, the next `numcw` bytes carry symbol 1, and so on up to symbol 254.

This interleaving spreads burst errors across many codewords, so a localized video defect damages at most a few symbols in each codeword rather than destroying one codeword entirely.

## 15. Short Summary

The shortest correct description of the format is:

```text
frame
└── 16 slots
    └── 1 VBS block per slot
        └── 17 rows x 352 bit cells
            ├── row 0      = header row
            └── rows 1..16 = data rows
```

And in recording order:

```text
sync frames
-> backup header frames
-> track-sync frames
-> repeated track data frames
-> final track-sync frames
```
