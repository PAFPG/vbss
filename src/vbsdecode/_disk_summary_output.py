from __future__ import annotations

from collections.abc import Sequence

from ._disk_summary import _disk_summary_hints as _disk_summary_hints_impl


def _disk_summary_hints(summaries: Sequence[object], *, disk_summary_has_errors) -> tuple[str, ...]:
    return _disk_summary_hints_impl(summaries, disk_summary_has_errors=disk_summary_has_errors)


def _print_disk_summary_hints(summaries: Sequence[object], *, paint, disk_summary_has_errors, stream=None) -> None:
    hints = _disk_summary_hints(summaries, disk_summary_has_errors=disk_summary_has_errors)
    if not hints:
        return

    print(f"  {paint('Hints:', 'track', stream=stream)}", file=stream)
    for hint in hints:
        print(f"    - {hint}", file=stream)
