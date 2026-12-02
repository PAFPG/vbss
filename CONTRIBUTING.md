# Contributing

## Scope

Contributions to decoder code, tests, documentation, and public fixture metadata are welcome. Keep changes focused and include regression coverage when behavior changes.

Do not submit ADF images, unapproved recordings, private fixture data, locally generated outputs, identification databases, or copies of the upstream Amiga sources.

## Development Setup

This project is Windows-first. Use Python 3.10 or newer and install the development dependencies:

```powershell
pip install -e ".[dev]"
```

Run the narrowest relevant test first. Before proposing a wider change, run:

```powershell
.\unit-tests.cmd
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Decoder, track assembly, and repair changes also require a targeted fixture run and timing comparison before the full e2e suite.

Pass pytest options to `unit-tests.cmd`, for example `unit-tests.cmd -k block`.
Run public end-to-end cases with `e2e-tests.cmd`; a filename filter such as
`e2e-tests.cmd noisy-rabbit` limits the cases. The runner checks output hashes,
recovery quality, and total/sampling timings against any baselines recorded for
the current host in the fixture sidecars. Regressions above 5% warn; regressions
at or above 10% fail. Use `--strict-timing` to fail on the warning threshold too.
Use `--update-baselines` only after reviewing a deliberate baseline change,
not to hide a regression. Tests requiring absent optional fixtures skip.

## Fixtures and Databases

Public fixture files must be listed in `fixtures-public-manifest.json`. Do not commit maintainer-only fixtures.

Do not commit database caches. See [docs/DATABASES.md](docs/DATABASES.md) and [unit-tests/fixtures/README.md](unit-tests/fixtures/README.md).

## Maintainer Release Steps

Before a release, bump `[project].version` in `pyproject.toml`. This is the only
manually maintained version. The pre-commit hook updates the generated
PyInstaller fallback in `src/vbsdecode/_package_version.py` and current release
date in `src/vbsdecode/_cli_presentation.py`. Review and stage both generated
changes before committing. To run the hook manually:

```powershell
pre-commit run sync-release-metadata --all-files
```

Installed packages read their version through `importlib.metadata`, while
`python vbss.py` reads the source checkout metadata. See [docs/DIST.md](docs/DIST.md)
for Windows executable builds.
