# Test Fixtures

Fixture data remains under the existing `unit-tests/fixtures/` and `e2e-tests/fixtures/` directories. PNG and BIN files are public; other formats are private by default unless their exact paths appear in `fixtures-public-manifest.json`.

## Public PNG Regression Fixtures

All PNG files under the fixture directories are published as decoder regression data. They are frames extracted by Polish Amiga Floppy Preservation Group from recordings it owns and are released under CC0-1.0.

`data-frames/data_frame_cases.json` and `header/header_cases.json` are public companion metadata for those images under the same license. Every public PNG and companion file has its size and SHA-256 recorded in `fixtures-public-manifest.json`.

## Public Known-Sector Fixtures

The two 512-byte BIN files under `known-sector/` are deterministic repair patterns generated or captured by Polish Amiga Floppy Preservation Group. They are released under CC0-1.0 and indexed by size and SHA-256 in `fixtures-public-manifest.json`.

## Public WinUAE Integration Fixtures

| Path                                                | Description                                                                       |
| --------------------------------------------------- | --------------------------------------------------------------------------------- |
| `e2e-tests/fixtures/noisy-rabbit-winuae-A1200.avi`  | Video fixture shared with the e2e suite, used by `unit-tests/test_integration.py` |
| `unit-tests/fixtures/integration/noisy-rabbit.vbss` | VBS dump with video geometry metadata (zstd-compressed JSON)                      |

Decoded track payloads are verified against SHA-256 values stored in `fixtures-public-manifest.json`. No reference ADF is stored locally or published.

The public WinUAE fixture family is owned by Polish Amiga Floppy Preservation Group and released under CC0-1.0. See [FIXTURES-LICENSE.md](../../FIXTURES-LICENSE.md).

## Private Fixtures

All files that are neither PNG nor BIN and are not explicitly listed in the public manifest remain available to maintainers locally but are ignored by Git. Tests that require absent private data must skip explicitly instead of failing collection.

This includes historical `tables-port` snapshots and non-WinUAE game/video cases.

Keep maintainer-only E2E videos with their JSON sidecars. Public E2E runs use only the published fixtures.

## Regenerating `noisy-rabbit.vbss`

```text
python vbss.py e2e-tests\fixtures\noisy-rabbit-winuae-A1200.avi
```

Copy the generated `.vbss` from the output directory back to `unit-tests/fixtures/integration/noisy-rabbit.vbss`, then update its size and SHA-256 in `fixtures-public-manifest.json`.
