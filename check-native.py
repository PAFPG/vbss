"""Smoke-test the installed native MFM decoder without using capture fixtures."""

import argparse
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tree", action="store_true", help="test the in-place build, not site-packages")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "src"
    if args.source_tree:
        sys.path.insert(0, str(source))

    from vbsdecode import _mfm_accel
    from vbsdecode.floppy_restore import using_native_mfm_decoder

    if args.source_tree and Path(_mfm_accel.__file__).resolve().parent != source / "vbsdecode":
        raise SystemExit(f"Loaded an extension outside the checkout: {_mfm_accel.__file__}")
    if not _mfm_accel.__file__.endswith(tuple(EXTENSION_SUFFIXES)) or not using_native_mfm_decoder():
        raise SystemExit("The installed decoder is not using the native MFM extension")
    track = bytearray(128)
    if not _mfm_accel.decode_block_into_track(track, bytes(64), 0) or track != b"\xaa" * 128:
        raise SystemExit("Native MFM block decode failed")
    print(f"Native MFM decode passed: {_mfm_accel.__file__}")


if __name__ == "__main__":
    main()
