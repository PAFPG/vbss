# VHS Capture Tips

## Playback Hardware

- Use a well-maintained VCR with stable tracking.
- Keep sharpening at its normal setting. Excessive sharpening can damage carrier edges.
- Noise-reduction modes are acceptable when they do not alter frame timing.
- Use composite or S-Video output. A time-base corrector can help, but VBS tolerates some jitter and dropped frames.

## Capture Settings

- Capture PAL at 720x576 or NTSC at 720x480.
- Preserve the original interlaced signal. Do not deinterlace during capture; the decoder reconstructs fields itself.
- Prefer YUV 4:2:2 (BT.601) or grayscale. RGB24 is a fallback for capture codecs without YUV or grayscale support.
- Use lossless capture codecs where possible, such as UtVideo `ULY2` or `UMY2`, Lagarith or FFV1.

Example FFV1 settings:

```text
-c:v ffv1 -level 3 -coder 1 -context 1 -g 1
```

## Re-encoding

Avoid re-encoding a capture before decoding unless storage or transfer constraints require it. Lossless capture is preferred.

When a lossy intermediary is unavoidable, retain interlacing and use a high-quality 4:2:2 or grayscale encode. Test the resulting video against the original capture with a representative decode before processing a full tape.

Noise reduction can make files smaller but may erase VBS carrier detail. Apply only mild filtering and verify the decode result; do not assume a smaller file is a better source.
