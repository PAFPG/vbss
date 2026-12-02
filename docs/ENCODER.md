# VBS Encoder

`vbse.py` creates a Video Backup System floppy-backup video from a standard 880 KiB Amiga ADF image.

The CLI uses the same colored PAFPG banner and release details as `vbss`, with the
Encoder title and the shared package version. Colors follow the same terminal
and `NO_COLOR` rules as the decoder.
Running without arguments prints the banner, slogan and help, then exits successfully.
The slogan uses the decoder's green `selected` color role.

## Usage

```text
python vbse.py input.adf [-o output.mkv] [--name NAME] [--comment TEXT] [--interlace]
```

- The input must contain exactly 160 ADF tracks (901,120 bytes).
- The default output is an FFV1 MKV next to the input ADF.
- `--name` sets the backup name stored in header blocks; without it, the input file stem is used.
- Long titles on the visual header automatically use a smaller font to fit inside the header box.
- The visual header footer includes `https://github.com/PAFPG/vbss` and `https://www.pafpg.pl`.
- `--comment` adds a gray comment to the visual header card.
- `--interlace` writes PAL interlaced output at 25 container fps (50 fields per second). The default is progressive PAL at 50 fps.

## Output Layout

The encoder writes a VBS 3.2-compatible floppy sequence:

1. A four-second visual header card.
2. A track-sync frame, backup header frame, and another track-sync frame.
3. Eighteen data frames for each of 160 tracks, written in VBS physical track order.
4. A final black frame.

Each track contains 94 VBS blocks. The MFM encoder formats eleven Amiga sectors per track and the frame renderer produces the three six-frame repeat passes expected by the decoder.

The final VBS block wraps to the beginning of the track when the sector stream ends,
matching VideoBackupSystem 3.2. Its remaining 32 payload bytes repeat the first 32
bytes of block 0 instead of using constant `0xff` padding.

The binary backup header is written to slots 3, 5, 7 and 9, the VBS 2.x+ layout
(VBS 1.x used slots 3 and 4). It retains TRACKSYNC in slot 12. Slot 14 is empty; the encoder
signature appears only on the visual header card, not in an extra binary header block.

## Implementation

- `encoder/carrier_encode.py`: VBS carrier-row and block encoding.
- `encoder/mfm_encode.py`: Amiga MFM sector and track encoding.
- `encoder/frame_render.py`: visual header, sync, header, and data-frame rendering.
- `encoder/video_write.py`: FFV1 writing through a temporary output path.
- `encoder/cli_encode.py`: command-line validation and orchestration.

The supported compatibility check is a round trip: encode an ADF with `vbse.py`, decode the resulting MKV with `vbss.py`, then compare the recovered ADF content.
