"""Data files for the Windows PyInstaller specs, from the actual build environment."""

import sys
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def _wheel_notices(name: str) -> list[tuple[str, str]]:
    dist = distribution(name)
    files = []
    for path in dist.files or ():
        if not path.parts[0].endswith(".dist-info"):
            continue
        if path.parts[1:2] == ("licenses",) or path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
            files.append((str(dist.locate_file(path)), str(path.parent)))
    if not files:
        raise ValueError(f"No installed wheel license files found for {name} {dist.version}")
    return files


def notice_data() -> list[tuple[str, str]]:
    data = [("LICENSE", "."), ("THIRD-PARTY-NOTICES.md", "."), (str(Path(sys.base_prefix) / "LICENSE.txt"), "CPython")]
    for name in ("numpy", "Pillow", "opencv-python", "PyInstaller"):
        data.extend(_wheel_notices(name))
    if sys.version_info < (3, 14):
        data.extend(_wheel_notices("backports.zstd"))
    # These imports appeared in frozen module inventories from development environments.
    for name in (
        "charset-normalizer",
        "PyYAML",
        "setuptools",
        "jaraco.context",
        "jaraco.functools",
        "more-itertools",
        "packaging",
    ):
        with suppress(PackageNotFoundError):
            data.extend(_wheel_notices(name))
    return data
