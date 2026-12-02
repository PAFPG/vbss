from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare checksum-bad VBS block candidates against nearby checksum-valid candidates "
            "in the same .vbss dump and report positional/diff patterns."
        )
    )
    parser.add_argument("vbss_path", type=Path, help="Path to the .vbss dump to analyze")
    parser.add_argument(
        "--track",
        dest="tracks",
        action="append",
        type=int,
        default=[],
        help="Limit analysis to a specific decoded track number; repeatable",
    )
    parser.add_argument(
        "--slot",
        dest="slots",
        action="append",
        type=int,
        default=[],
        help="Limit bad-candidate targets to a specific slot index; repeatable",
    )
    parser.add_argument(
        "--max-frame-delta", type=int, default=6, help="Search window for local matching in frame units (default: 6)"
    )
    parser.add_argument(
        "--max-slot-delta", type=int, default=16, help="Search window for local matching in slot units (default: 16)"
    )
    parser.add_argument(
        "--max-byte-diff",
        type=int,
        default=32,
        help="Keep only local matches with at most this many differing payload bytes (default: 32)",
    )
    parser.add_argument(
        "--top-limit", type=int, default=20, help="How many entries to print per aggregate section (default: 20)"
    )
    parser.add_argument(
        "--sample-limit", type=int, default=20, help="How many plausible bad->good pair examples to print (default: 20)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from scripts.candidate_compare import analyze_vbss_file, format_dump_candidate_summary

    parser = build_parser()
    args = parser.parse_args(argv)

    summary = analyze_vbss_file(
        args.vbss_path,
        track_numbers=tuple(args.tracks),
        bad_slots=tuple(args.slots),
        max_frame_delta=args.max_frame_delta,
        max_slot_delta=args.max_slot_delta,
        max_byte_diff=args.max_byte_diff,
    )
    print(format_dump_candidate_summary(summary, sample_limit=args.sample_limit, top_limit=args.top_limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
