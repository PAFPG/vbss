# Distribution

VBSS builds two Windows one-folder PyInstaller applications: the decoder and the encoder. Keep each executable with its accompanying files when distributing it.

## Build Environment

Run from the repository root using its `.venv`. If it does not exist, create it with `python -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
```

For a Windows release, use an x64 Python interpreter and an x64 LLVM-MinGW toolchain. The standalone extension builder prefers `CLANG_MINGW_UCRT`; it uses `CLANG_MINGW_MSVCRT` only when UCRT is unset. `-ClangPath` overrides both for a single release. See [INSTALLATION.md](../INSTALLATION.md#native-compiler) for accepted path forms. This choice is independent of the compiler used by setuptools during `pip install .`.

## PyInstaller

Use the existing repository virtual environment:

```
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
```

To build both distributables in one step:

```
build-dist.cmd
```

The script installs pinned PyInstaller/Cython tools from `requirements-build.txt`, rebuilds the `_mfm_accel` Cython extension via `build-ext.py`, and only then packages the executables. The same file also pins `build` and `twine` for sdist/wheel validation.
It now fails early if the native extension cannot be rebuilt. The same LLVM-MinGW configuration applies to both build scripts.
Both entry points are built as one-folder (`onedir`) PyInstaller apps.
The decoder executable is named `vbss.exe`; its distribution directory remains `dist/vbs`.
Phase 2 checks available Windows physical and commit memory before each worker pool.
It reserves 512 MiB and budgets 512 MiB per worker, capped by CPU count, job count,
and 12 workers. With 2.4 GiB available, it selects 3 workers. These are scheduling
budgets, not hard memory limits. A single worker runs in the main process.
The console reports the selected worker count and available memory.
The decoder launcher sets `OPENBLAS_NUM_THREADS=1` before loading NumPy or spawning
workers to avoid multiplying OpenBLAS thread pools across processes.
For Python before 3.14, the project uses `backports.zstd` as the `compression.zstd` backport. When building with Python 3.14+, the standard-library `compression.zstd` module is used instead.

Decoder / salvager executable:

```
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm vbs.spec
```

Output:

```
dist\vbs\vbss.exe
```

`vbs.spec` builds the decoder CLI entry point from `vbss.py` as a one-folder PyInstaller app and keeps the optional `--inspect` tkinter inspector bundled.
It bundles the placeholder `README.md` files in `databases/TOSEC` and `databases/ADF-W`, but no database caches or data sources.

Encoder executable:

```
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm vbse.spec
```

Output:

```
dist\vbse\vbse.exe
```

`vbse.spec` builds the encoder CLI entry point from `vbse.py` as a one-folder PyInstaller app.

## Notices in both Windows bundles

The specs collect [third-party notices](../THIRD-PARTY-NOTICES.md), the VBSS and CPython license files, and upstream license files from installed wheels. Keep these alongside the components under `_internal`, including OpenCV's `LICENSE-3RD-PARTY.txt`. Before publishing, inspect both final ZIPs and the freezer's module/DLL inventory; check the exact codec builds, their corresponding sources and any redistribution conditions. No fixture or database export rules are changed by these notices.

## Windows Sandbox smoke test

With Windows Sandbox enabled, `dist\vbs` built, and the Noisy Rabbit fixture available locally, run from the repository root:

```powershell
.\e2e-tests\test-dist-sandbox.ps1
```

Close any existing Sandbox session before running. The test uses `dist\release\databases.zip` by default; pass `-DatabaseZip` to use another trusted release database archive, including `databases-full.zip`. The Sandbox runs offline with read-only inputs. The guest sees the fixtures at `C:\vbss-test\fixtures`. It copies `vbss.exe` with its dependencies and the selected Noisy Rabbit AVI into `%USERPROFILE%\vbs`, removes any preinstalled databases from the guest copy, and installs the supplied archive there. The decoder runs from `%USERPROFILE%\vbs` and writes the ADF and other outputs into the per-input subdirectory.

The host command waits for a pass/fail result. It checks that VBSS used native Cython MFM decoding, read all 1760 sectors correctly, produced an ADF with the fixture's reference MD5, and reported `Noisy Rabbit (2025-04-12)(Smith, Robert)(GW)[AMOS]` as the exact TOSEC match. The script prints the host directory containing `status.txt` and, when produced, `decoder.log`. The Sandbox console shows progress and the final result, then prompts `Press any key to close Windows Sandbox`. Press a key in that console to request that the host close the Sandbox window. If Windows shows a confirmation dialog, confirm it before rerunning.

To test without databases, run `.\e2e-tests\test-dist-sandbox.ps1 -SkipDatabases`. No database ZIP is required or copied. The guest still removes preinstalled databases, runs without `--id`, and checks native decoding, sector counts and ADF MD5 without requiring a TOSEC match.

## Release assets

`release.ps1` produces the files attached to a GitHub release:

```powershell
.\release.ps1
```

Database caches are ignored by Git and never included in the executable bundles.
With a local `databases/tosec.cache`, the release also creates `databases.zip`.
With both TOSEC and ADF-W caches it also creates `databases-full.zip`. To use a
separate input directory, pass `-FullDatabasesPath` with the caches and, for the
full archive, the two database README files. With no caches the executable
bundles still build normally.

Run the VS Code **Release** task from the GitHub checkout to build from public
sources. Choose E2E `smoke` (public fixtures, the task default), `full` (requires
maintainer-only fixtures), or `none`. E2E tests run against the
newly built `vbss.exe` before packaging, not the source decoder. Release E2E
reports timing regressions against the stored development baselines without
blocking packaging; correctness failures still block it. You can also select a
mode with `.\release.ps1 -E2E smoke` or test an existing executable with
`.\e2e-tests.cmd --exe C:\path\to\vbss.exe`.

Windows Sandbox is a separate choice. Select `yes` in the VS Code task or pass
`-RunReleaseTests` to test the packaged decoder ZIP with a TOSEC database archive
before `SHA256SUMS.txt` is written. The test requires a TOSEC cache. If the
build uses a temporary TOSEC archive for Sandbox, that archive is not added to
the release. The Sandbox closes without waiting for a key. Ordinary command-line
packaging and GitHub CI do not require Sandbox or local database caches.

It rebuilds the Cython extension with LLVM-MinGW and checks that the in-place module decodes a known MFM block before cleaning previous outputs. It then builds both PyInstaller apps, runs `--help` on each executable, and writes to `dist\release`:

- `vbss-<version>-win64.zip` - the decoder (`vbss.exe` and its `_internal` folder)
- `vbse-<version>-win64.zip` - the encoder (`vbse.exe` and its `_internal` folder)
- `SHA256SUMS.txt`

The version comes from `pyproject.toml`. Use `-SkipToolInstall` to skip `pip install -r requirements-build.txt`.
