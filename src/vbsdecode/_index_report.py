from __future__ import annotations

import base64
import json
import sys
import sysconfig
from collections.abc import Iterable
from html import escape
from pathlib import Path

from .console_colors import _fmt_time_taken

_report_style = """
:root {
    --polynesian-blue: #044389; --carolina-blue: #7cafc4; --cornflower-blue: #5995ed;
    --orange-web: #ffad05; --oxford-blue: #011b3d; --icterine: #fcff4b;
    --dark-bg: var(--oxford-blue); --light-text: #f8f8f8; --black: #000;
    --white-shadow: #ffffff80; --text: #fff;
    --ink: var(--light-text); --muted: var(--carolina-blue);
    --line: color-mix(in srgb, var(--carolina-blue) 30%, transparent); --accent: var(--cornflower-blue);
}
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--dark-bg);
  font: 14px/1.5 'Segoe UI', sans-serif; letter-spacing: 0; }
header { background: var(--polynesian-blue); border-bottom: 4px solid var(--orange-web); }
.masthead { max-width: 1500px; margin: auto; padding: 28px 32px;
  display: flex; gap: 24px; align-items: center; }
.logo { width: 96px; height: 96px; flex: 0 0 96px; }
.brand { color: var(--icterine); font-weight: 700; margin: 0 0 4px; }
h1 { font: 700 28px/1.2 Georgia, serif; margin: 0; overflow-wrap: anywhere; }
.metadata { color: var(--light-text); margin: 12px 0 0; overflow-wrap: anywhere; }
main { max-width: 1500px; margin: auto; padding: 28px 32px 40px; }
h2 { font: 700 21px/1.3 Georgia, serif; margin: 0 0 14px; color: var(--orange-web); }
.table-scroll { overflow-x: auto; background: var(--dark-bg); border: 1px solid var(--line); }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.backups { min-width: 1050px; }
th { text-align: left; background: var(--polynesian-blue); font-size: 12px; color: var(--text); }
th, td { padding: 12px 14px; border-bottom: 1px solid var(--line); vertical-align: top; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:nth-child(even) { background: color-mix(in srgb, var(--cornflower-blue) 10%, var(--dark-bg)); }
.label { min-width: 160px; max-width: 360px; font-weight: 600; overflow-wrap: anywhere; }
.number, .time, .frame { white-space: nowrap; }
.status { min-width: 135px; }
.summary { margin-top: 30px; display: grid; grid-template-columns: minmax(0, 650px) minmax(0, 1fr); gap: 32px; }
.totals { align-self: start; border-left: 4px solid var(--orange-web); padding-left: 20px; }
.totals p { margin: 0 0 16px; color: var(--muted); }
.totals strong { display: block; font-size: 22px; color: var(--icterine); overflow-wrap: anywhere; }
footer { max-width: 1500px; margin: auto; padding: 20px 32px; border-top: 1px solid var(--line);
  color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
.invocation { margin-top: 12px; font-size: 11px; }
.invocation summary { cursor: pointer; font-weight: 600; }
.invocation pre { white-space: pre-wrap; overflow-wrap: anywhere; margin: 6px 0 0; }
a { color: var(--accent); }
@media (max-width: 700px) {
  .masthead { padding: 20px 16px; gap: 14px; align-items: flex-start; }
  .logo { width: 64px; height: 64px; flex-basis: 64px; }
  h1 { font-size: 22px; } main { padding: 22px 16px; }
  .summary { grid-template-columns: minmax(0, 1fr); gap: 24px; } footer { padding: 20px 16px; }
}
@page { size: A4 landscape; margin: 12mm; }
@media print {
    :root { --ink: var(--black); --muted: var(--black); --line: var(--carolina-blue); }
    body { background: var(--text); font-size: 10px; }
    header { background: var(--text); border-bottom-color: var(--polynesian-blue); }
    .table-scroll, tbody tr:nth-child(even), th { background: var(--text); }
    .brand, h2, .totals strong, th { color: var(--polynesian-blue); }
    .metadata { color: var(--black); }
  .masthead, main, footer { padding: 12px 0; }
  .logo { width: 64px; height: 64px; flex-basis: 64px; }
  h1 { font-size: 22px; } .table-scroll { overflow: visible; }
  .backups { min-width: 0; table-layout: fixed; } th, td { padding: 6px; overflow-wrap: anywhere; }
  .label { min-width: 0; } .status { min-width: 0; }
  .number, .time, .frame { white-space: normal; }
  thead { display: table-header-group; } tr { break-inside: avoid; }
  .summary { break-inside: avoid; } a { color: inherit; text-decoration: none; }
}
"""


def _report_logo_path() -> Path:
    if getattr(sys, "frozen", False):
        root = Path(sys._MEIPASS)
    elif (Path(__file__).resolve().parents[2] / "media").is_dir():
        root = Path(__file__).resolve().parents[2]
    else:
        root = Path(sysconfig.get_path("data")) / "share" / "vbss"
    return root / "media" / "logo-filled-128x128.png"


def _report_cell(value: object, class_name: str = "") -> str:
    text = "unknown" if value is None else str(value)
    return f'<td class="{class_name}">{escape(text)}</td>'


def _report_status_cell(entry: dict[str, object]) -> str:
    cell = _report_cell(entry.get("status"), "status")
    sector_tooltip = entry.get("sector_status_tooltip")
    if isinstance(sector_tooltip, str) and sector_tooltip:
        cell = cell.replace(
            '<td class="status">',
            f'<td class="status" title="{escape(sector_tooltip, quote=True)}">',
        )
    error_title = (
        "Incomplete recovery or checksum errors in file backup data (recovered/total)."
        if isinstance(entry.get("file_backup"), dict)
        else "Bad sectors; + N missing indicates sectors from tracks absent from the recording."
    )
    for icon, title in (
        ("\u274c", sector_tooltip or error_title),
        ("\u26a0\ufe0f", "Unconfirmed sectors: no TOSEC/ADF-W confirmation; not necessarily bad sectors."),
    ):
        cell = cell.replace(icon, f'<span title="{escape(title, quote=True)}">{icon}</span>')
    return cell


def _report_sector_cells(entry: dict[str, object]) -> list[str]:
    if entry.get("decoded") is False and entry.get("error"):
        error = escape(str(entry["error"]), quote=True)
        return [
            f'<td class="status" title="{error}">❌ File backup not decoded</td>',
            _report_cell("-"),
            _report_cell("-"),
        ]
    if isinstance(entry.get("file_backup"), dict):
        return [_report_status_cell(entry), _report_cell("-"), _report_cell("-")]
    if entry.get("bad_sectors") is None:
        return [_report_cell(None, "status") for _ in range(3)]

    bad = int(entry.get("bad_sectors", 0) or 0)
    missing = int(entry.get("missing_sectors", 0) or 0)
    unused = int(entry.get("bad_unused_sectors", 0) or 0)
    missing_unused = min(missing, unused, int(entry.get("missing_unused_sectors", 0) or 0))
    bad_unused = min(bad, max(0, unused - missing_unused))

    def counts(bad_count: int, missing_count: int) -> str:
        parts = [str(bad_count)] if bad_count else []
        if missing_count:
            parts.append(f"{missing_count} missing")
        return ", ".join(parts)

    bad_text = counts(bad - bad_unused, missing - missing_unused)
    if bad_text:
        bad_text = f"\u274c {bad_text}"
    if not bad_text and not entry.get("interrupted"):
        bad_text = "\u2705"
    if entry.get("interrupted"):
        bad_text += " (interrupted)"
    tooltip_lines = str(entry.get("sector_status_tooltip") or "").splitlines()
    cells = []
    for text, categories in (
        (bad_text, ("Bad:", "Bad MFM:", "Bad DOS:", "Missing:")),
        (
            counts(bad_unused, missing_unused),
            (
                "Bad unused:",
                "Bad unused MFM:",
                "Bad unused DOS:",
                "Missing unused:",
            ),
        ),
    ):
        tooltip = "\n".join(line for line in tooltip_lines if line.startswith(categories))
        if not tooltip:
            tooltip = "Sector details are unknown."
        cells.append(f'<td class="status" title="{escape(str(tooltip), quote=True)}">{escape(text)}</td>')
    unconfirmed = int(entry.get("unconfirmed_sectors", 0) or 0)
    cells.append(
        '<td class="status" title="No TOSEC/ADF-W confirmation; not necessarily bad sectors.">'
        + (str(unconfirmed) if unconfirmed else "")
        + "</td>"
    )
    return cells


def _report_position_cell(position: object) -> str:
    values = position if isinstance(position, dict) else {}
    frame = values.get("frame")
    tooltip = f"Frame: {frame if frame is not None else 'unknown'}"
    text = values.get("time") or "unknown"
    return f'<td class="time" title="{escape(tooltip, quote=True)}">{escape(str(text))}</td>'


def _report_restore_time_cell(entry: dict[str, object]) -> str:
    def duration(key: str) -> str:
        value = entry.get(key)
        return _fmt_time_taken(value) if isinstance(value, int | float) and value >= 0 else "unknown"

    tooltip = (
        "File backup restore time"
        if isinstance(entry.get("file_backup"), dict) or entry.get("error")
        else (
            f"Sampling time: {duration('sampling_time_seconds')}\n"
            f"Assembling time: {duration('assembling_time_seconds')}"
        )
    )
    return f'<td class="time" title="{escape(tooltip, quote=True)}">{escape(duration("restore_time_seconds"))}</td>'


def _report_file_errors_cell(entry: dict[str, object]) -> str:
    counts = entry.get("file_backup")
    if not isinstance(counts, dict):
        return _report_cell("unknown" if entry.get("error") else "-", "status")
    parts = []
    for key, label in (
        ("rs_corrections", "RS corrections"),
        ("repaired_blocks", "repaired blocks"),
        ("repaired_header_sync", "sync header repairs"),
        ("repaired_header_number", "number header repairs"),
        ("uncorrected_errors", "uncorrected"),
    ):
        if key in counts:
            value = counts[key]
            parts.append(f"{label}: {value if value is not None else 'unknown'}")
    return _report_cell(", ".join(parts) if parts else "unknown", "status")


def _report_score(value: object) -> str:
    text = "unknown" if value is None else str(value)
    score, separator, recovered = text.partition(" (recovered ")
    if not separator:
        return escape(text)
    tooltip = f"Recovered {recovered.removesuffix(')')}"
    return f'<span title="{escape(tooltip, quote=True)}">{escape(score)}</span>'


def _vbs_version_family(entry: dict[str, object]) -> str | None:
    major = str(entry.get("detected_vbs_version", "")).partition(".")[0]
    return f"{major}.x" if major in {"1", "2", "3"} else None


def _has_mixed_vbs_versions(entries: Iterable[dict[str, object]]) -> bool:
    return len({family for entry in entries if (family := _vbs_version_family(entry)) is not None}) > 1


def _report_backup_row(entry: dict[str, object], kind: str, *, show_vbs_version: bool = False) -> str:
    cells = [_report_cell(f"{entry['backup_number']:03d}", "number")]
    cells.append(_report_cell(entry.get("backup_type")))
    if show_vbs_version:
        cells.append(_report_cell(_vbs_version_family(entry) or "unknown"))
    cells.extend(
        (
            _report_cell(entry.get("backup_name"), "label"),
            *_report_sector_cells(entry),
            _report_file_errors_cell(entry),
            _report_cell(entry.get("identification")),
        )
    )
    cells.extend(
        (
            _report_position_cell(entry.get("start")),
            _report_position_cell(entry.get("end")),
            _report_restore_time_cell(entry),
        )
    )
    if kind != "video":
        cells.append(f'<td class="score">{_report_score(entry.get("score"))}</td>')
    return "<tr>" + "".join(cells) + "</tr>"


def _render_index_html(payload: dict[str, object]) -> str:
    kind = payload["kind"]
    entries = payload["backups"]
    show_vbs_version = _has_mixed_vbs_versions(entries)
    sector_columns = ["Bad sectors", "Bad unused sectors", "Unconfirmed sectors"]
    columns = ["#", "Type", "Label", *sector_columns, "File errors", "ID", "Start", "End", "Restore Time"]
    if show_vbs_version:
        columns.insert(2, "VBS Version")
    if kind != "video":
        columns.append("Score")
    headings = "".join(f'<th scope="col">{escape(column)}</th>' for column in columns)
    rows = "".join(_report_backup_row(entry, kind, show_vbs_version=show_vbs_version) for entry in entries)
    summary = "".join(
        "<tr>" + _report_cell(metric) + _report_cell(value) + "</tr>" for metric, value in payload["summary"].items()
    )
    totals = "".join(
        f"<p>{escape(metric)}<strong>"
        f"{_report_score(value) if metric == 'Total Score' else escape(str(value))}</strong></p>"
        for metric, value in payload["totals"].items()
    )
    logo = base64.b64encode(_report_logo_path().read_bytes()).decode("ascii")
    title = escape(str(payload["title"]))
    description = escape(str(payload.get("video") or payload["source"]))
    if kind == "video":
        description = f"<strong>Video:</strong> {description}"
    created = escape(str(payload["created_at"]))
    program = escape(str(payload["program_version"]).split(",", 1)[0])
    invocation = payload.get("invocation")
    invocation_footer = ""
    if isinstance(invocation, dict):
        invocation_text = escape(json.dumps(invocation, ensure_ascii=False, allow_nan=False))
        invocation_footer = (
            '<details class="invocation"><summary>Invocation parameters</summary>'
            f"<pre>{invocation_text}</pre></details>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_report_style}</style></head><body>
<header><div class="masthead">
<img class="logo" src="data:image/png;base64,{logo}" alt="PAFPG" width="96" height="96">
<div><p class="brand">Polish Amiga Floppy Preservation Group</p><h1>{title}</h1>
<p class="metadata">{description}</p></div></div></header>
<main><section aria-label="Backups"><div class="table-scroll">
<table class="backups"><thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table>
</div></section><section class="summary" aria-labelledby="summary-title">
<div><h2 id="summary-title">Summary</h2><div class="table-scroll"><table>
<thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead>
<tbody>{summary}</tbody></table></div></div><div class="totals">{totals}</div></section></main>
<footer>Created at {created} &middot; <a href="https://github.com/PAFPG/vbss">{program} by ZeeWolf/PAFPG</a>
&middot; <a href="https://www.pafpg.pl">www.pafpg.pl</a>{invocation_footer}</footer></body></html>
"""
