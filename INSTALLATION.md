# Installation from sources

## Windows quick start

Make sure you have Python installed (tested on 3.12-3.14).
In the cloned directory run :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install .
```

This installs all dependencies and builds the native MFM decoder (Cython extension)
if a compatible C compiler is available. For standard Windows CPython, install Visual Studio C++ Build Tools with the Windows SDK (including UCRT headers and libraries). If compilation fails, the package can still install using the Python fallback; run `python -I check-native.py` to check which backend was actually built.

If you upgrade Python under an existing `.venv`, rerun `./install.cmd` from the
repository root to force-reinstall binary packages such as NumPy for the new ABI.

## Debian and WSL

Use Linux CPython (not the Windows `.venv`) and a native C compiler with matching Python headers. On Debian 12 the prerequisite packages are `build-essential`, `python3-dev`, `python3-venv`, `libgl1` and `libglib2.0-0`. From the repository root in a Linux shell:

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install .
python -I check-native.py
vbss --help
vbse --help
adfid --help
```

The isolated package build compiles the checked-in Cython-generated C; Cython itself is not required. A successful `pip install` alone is not proof of acceleration: `check-native.py` checks the installed extension, the decoder's active backend and a known MFM block without any capture fixtures. Expect the path of a Linux `.so` inside the venv. If it fails, check the compiler and Python headers, then reinstall with `python -m pip install --no-cache-dir --force-reinstall .`.

To regenerate from `.pyx` for development instead, use the same Linux venv and run `python -m pip install 'setuptools>=77' 'Cython>=3'`, `python build-ext.py`, then `PYTHONPATH=src python check-native.py`. This strict in-place build uses the Linux compiler selected by setuptools and does not fall back on compiler errors.

This is a source install, not a Linux release package. GUI modes additionally need `python3-tk` and a display; `--split-video` needs `ffmpeg` on `PATH`.

## Development install

```powershell
pip install -e ".[dev]"
pre-commit install
```

Installs in editable mode with development tools and activates repository hooks.

See [CONTRIBUTING.md](CONTRIBUTING.md) for validation and maintainer release steps.

## Native compiler

`pip install .` uses setuptools and its platform compiler. The standalone Windows scripts (`build-cython-modules.cmd`, `build-dist.cmd`, `release.ps1`) instead build the decoder with x64 LLVM-MinGW. Set `CLANG_MINGW_UCRT` (preferred), or `CLANG_MINGW_MSVCRT` if UCRT is not configured. Each accepts the path to `clang.exe`, its `bin` directory, or the toolchain root. An invalid configured path is an error; neither `CLANG_MSVC`, `CC`, `CLANG_DIR` nor `PATH` is used as a fallback on Windows. The Linux build is unchanged.

```powershell
$env:CLANG_MINGW_UCRT = "C:\toolchains\llvm-mingw-ucrt"
.\.venv\Scripts\python.exe build-ext.py
.\.venv\Scripts\python.exe -I check-native.py --source-tree
```

To override the compiler for one build, use `build-ext.py --clang <path>` or `release.ps1 -ClangPath <path>`. The compiler must target x86-64 Windows GNU; a separate MSVC SDK is not needed for this LLVM-MinGW build.

## Optional Windows Components

The `--inspect` inspector and `--wizard` run-options window require the Tcl/Tk component bundled with the standard Windows Python installer. Install `ffmpeg` and add it to `PATH` if you want to have per-backup video splitting feature using `--split-video`.

## Running

After installation, the `vbss` command is available:

```powershell
vbss <video-file> [options]
```

Or via the original entry point:

```powershell
python vbss.py <video-file> [options]
```

## Running tests

```powershell
.\unit-tests.cmd
```
