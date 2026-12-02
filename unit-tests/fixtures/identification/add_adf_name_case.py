from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append an ADF naming regression case with explicit expectations.")
    parser.add_argument("adf", type=Path, help="Source ADF (read only)")
    parser.add_argument("--expected-source", choices=("tosec", "adfw"), required=True)
    parser.add_argument("--expected-label", required=True)
    parser.add_argument("--expected-output-label", required=True)
    parser.add_argument("--expected-similarity-ratio", type=float, help="ADF-W ratio in [0, 1], not a percentage")
    parser.add_argument("--case-id", help="Unique case identifier; defaults to the ADF filename stem")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("adf_name_cases.jsonl"))
    args = parser.parse_args(argv)
    if args.expected_source == "adfw":
        if args.expected_similarity_ratio is None or not 0 <= args.expected_similarity_ratio <= 1:
            parser.error("ADF-W requires --expected-similarity-ratio in [0, 1]")
    elif args.expected_similarity_ratio is not None:
        parser.error("TOSEC cases must omit --expected-similarity-ratio")
    case_id = args.adf.stem if args.case_id is None else args.case_id
    if not all(value.strip() for value in (case_id, args.expected_label, args.expected_output_label)):
        parser.error("Case identifier and expected labels must not be empty")

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from vbsdecode.adfw_identification import build_adf_identification_metadata

    try:
        existing = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        cases = [json.loads(line) for line in existing.splitlines() if line.strip()]
        if any(case["case_id"] == case_id for case in cases):
            parser.error(f"Case already exists: {case_id}")
        metadata = build_adf_identification_metadata(args.adf.read_bytes())
        case = {
            "case_id": case_id,
            "expected_source": args.expected_source,
            "expected_label": args.expected_label,
            "expected_output_label": args.expected_output_label,
            "expected_similarity_ratio": args.expected_similarity_ratio,
            "adf_size": metadata.adf_size,
            "bootblock_dword0_hex": _hex_or_none(metadata.bootblock_dword0),
            "rootblock_disk_name": metadata.rootblock_disk_name,
            "md5_hex": metadata.md5_hex,
            "adf_crc32_hex": _hex_or_none(metadata.adf_crc32),
            "doscopy_crc32_hex": _hex_or_none(metadata.doscopy_crc32),
            "bamcopy_crc32_hex": _hex_or_none(metadata.bamcopy_crc32),
            "track_crc16_hex": " ".join(f"{track.crc16:04x}" for track in metadata.tracks),
        }
        with args.output.open("a", encoding="utf-8") as output:
            if existing and not existing.endswith("\n"):
                output.write("\n")
            output.write(json.dumps(case) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Added {case_id} to {args.output}")
    return 0


def _hex_or_none(value: int | None) -> str | None:
    return None if value is None else f"{value:08x}"


if __name__ == "__main__":
    raise SystemExit(main())
