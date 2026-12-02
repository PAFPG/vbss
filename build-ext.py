"""Build script for _mfm_accel Cython extension.

Usage:
    python build-ext.py              -- build in-place (Linux: setuptools; Windows: Clang)
    python build-ext.py --clean      -- remove build artifacts
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PYX_SOURCE = Path("src/vbsdecode/_mfm_accel.pyx")


def _resolve_clang(override: str | None = None) -> Path:
    for name, value in (
        ("--clang", override),
        ("CLANG_MINGW_UCRT", os.environ.get("CLANG_MINGW_UCRT")),
        ("CLANG_MINGW_MSVCRT", os.environ.get("CLANG_MINGW_MSVCRT")),
    ):
        if not value:
            continue
        path = Path(value)
        candidates = (path / "bin" / "clang.exe", path / "clang.exe") if path.is_dir() else (path,)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"{name} does not point to an LLVM-MinGW compiler: {value}")
    raise FileNotFoundError("Set CLANG_MINGW_UCRT or CLANG_MINGW_MSVCRT to your LLVM-MinGW installation.")


def _windows_compiler(override: str | None) -> Path:
    clang = _resolve_clang(override)
    triple = subprocess.check_output([str(clang), "-print-target-triple"], text=True).strip()
    if triple not in {"x86_64-w64-windows-gnu", "x86_64-pc-windows-gnu"}:
        raise ValueError(f"Expected x64 LLVM-MinGW (windows-gnu), but {clang} targets {triple}.")
    return clang


def clean():
    for ext in (".pyd", ".so"):
        for p in PYX_SOURCE.parent.glob(f"_mfm_accel*{ext}"):
            p.unlink()
            print(f"Removed {p}")
    build_dir = Path("build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
        print("Removed build/")


def build(clang_override: str | None = None):
    import importlib.machinery
    import sysconfig

    if sys.platform.startswith("linux"):
        from Cython.Build import cythonize
        from setuptools import Distribution, Extension

        extensions = cythonize(
            [Extension("vbsdecode._mfm_accel", [str(PYX_SOURCE)], extra_compile_args=["-O2"])],
            build_dir="build/cython",
            force=True,
        )
        dist = Distribution({"ext_modules": extensions, "package_dir": {"": "src"}})
        build_cmd = dist.get_command_obj("build_ext")
        build_cmd.inplace = build_cmd.force = True
        dist.run_command("build_ext")
        return

    try:
        clang = _windows_compiler(clang_override)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))

    # Step 1: Cythonize .pyx -> .c
    print("=== Cythonizing ===")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "cython",
            str(PYX_SOURCE),
        ]
    )
    c_file = PYX_SOURCE.with_suffix(".c")
    assert c_file.exists(), f"Cython did not produce {c_file}"
    print(f"Generated {c_file}")

    # Step 2: Compile with Clang

    # Use sysconfig to find base Python include/libs (works in venvs)
    include_dir = sysconfig.get_path("include")
    # On Windows the libs dir is <base>/libs next to the base python.exe
    base_prefix = Path(sys.base_prefix)
    libs_dir = base_prefix / "libs"

    vi = sys.version_info
    # Use the real extension suffix Python expects (e.g. .cp311-win_amd64.pyd)
    ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    out_name = f"_mfm_accel{ext_suffix}"
    out_path = PYX_SOURCE.parent / out_name

    print(f"=== Compiling with Clang -> {out_path} ===")
    cmd = [
        str(clang),
        "-shared",
        "-O2",
        "-Wall",
        f"-I{include_dir}",
        f"-L{libs_dir}",
        f"-lpython{vi.major}{vi.minor}",
        "-o",
        str(out_path),
        str(c_file),
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--clang", help="explicit x64 LLVM-MinGW compiler or installation directory (Windows)")
    args = parser.parse_args()
    if args.clean:
        clean()
    else:
        build(args.clang)
