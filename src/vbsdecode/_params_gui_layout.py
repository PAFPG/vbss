"""Tab layout of the ``--wizard`` wizard: grouping, order, and display labels of CLI options.

Items in each tab are ordered from the most to the least frequently used option. Descriptions are not
duplicated here; tooltips show the argparse help text of each option.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .constants import SECTORS_PER_TRACK

_MAX_ADF_SECTOR = 160 * SECTORS_PER_TRACK - 1


@dataclass(frozen=True)
class _Option:
    """One wizard row; several store_true options form one group of mutually exclusive radio buttons.

    ``none_label`` names the extra radio button that omits the option; it is required for exclusive
    choices without an argparse default, where the default radio button already means "omitted".
    ``value_range`` shows a slider for integer options whose parser enforces both bounds.
    ``unavailable_reason`` returns a hint when the option cannot work on this machine; the flag row is
    then disabled and never added to the command line.
    """

    options: tuple[str, ...]
    label: str
    choice_labels: tuple[tuple[str, str], ...] = ()
    none_label: str = ""
    value_range: tuple[int, int] | None = None
    unavailable_reason: Callable[[], str | None] | None = None


def _ffmpeg_unavailable_reason() -> str | None:
    from ._output_paths import FFMPEG_UNAVAILABLE_HINT, ffmpeg_copy_available

    return None if ffmpeg_copy_available() else FFMPEG_UNAVAILABLE_HINT


@dataclass(frozen=True)
class _Section:
    title: str


@dataclass(frozen=True)
class _Tab:
    title: str
    icon: str
    description: str
    items: tuple[_Option | _Section, ...]


def _opt(option: str, label: str, *choice_labels: tuple[str, str]) -> _Option:
    return _Option(options=(option,), label=label, choice_labels=choice_labels)


PARAMS_GUI_TABS: tuple[_Tab, ...] = (
    _Tab(
        "General",
        "⚙",
        "Console output and logging controls.",
        (
            _opt("--verbose", "Verbose output"),
            _opt("--brief", "Brief console output"),
            _opt("--very-verbose", "Very verbose output (per-frame blocks)"),
            _opt("--log-errors", "Log decode details for failing tracks only"),
            _opt("--wall", "Show wall-clock time in log lines"),
        ),
    ),
    _Tab(
        "Video",
        "📼",
        "Scan range, video standard, and source sampling for video input.",
        (
            _Section("Scan range"),
            _opt("--scan-from", "Start at frame or time"),
            _opt("--scan-to", "Stop at frame or time"),
            _opt("--max-backups", "Stop after N backups"),
            _Section("Video format"),
            _Option(
                options=("--video-standard",),
                label="Video standard",
                choice_labels=(("pal", "PAL"), ("ntsc", "NTSC"), ("ntsc-in-pal", "NTSC VBS in PAL capture")),
                none_label="Auto-detect",
            ),
            _Option(
                options=("--scan",),
                label="Scan mode",
                choice_labels=(("p", "Progressive"), ("i", "Interlaced")),
                none_label="Auto-detect",
            ),
            _opt("--field-order", "Field order", ("tff", "Top field first"), ("bff", "Bottom field first")),
            _Section("Sampling"),
            _opt("--sample-effort", "Sampling effort (probes per pixel)"),
            _opt(
                "--probing",
                "Cell probing",
                ("binary", "Binary"),
                ("raw", "Raw brightness"),
            ),
        ),
    ),
    _Tab(
        "Restore",
        "🔄",
        "Re-run selected backups using frame windows and dumps saved by an earlier run.",
        (
            _Section("Backup index location"),
            _opt("--restore-index", "Index directory or file"),
            _opt("--restore-backup", "Restore selected backups"),
            _opt("--use-vbss", "Use cached .vbss dumps instead of decoding video"),
        ),
    ),
    _Tab(
        "Floppy decode",
        "💾",
        "Sampling jitter, TBC and VBS version apply to floppy and FileSystem Standard. "
        "Track/MFM controls are floppy-only.",
        (
            _opt("--scan-track-neighbors", "Scan neighboring track windows (recover blocks and missing tracks)"),
            _Section("Sampling jitter"),
            _opt("--col-jitter", "Horizontal jitter tolerance (px)"),
            _opt("--y0-jitter", "Vertical jitter tolerance (px)"),
            _opt("--slot-phase-jitter", "Slot phase jitter tolerance (rows)"),
            _opt("--tbc", "Per-row time-base correction"),
            _Section("Block decoding"),
            _opt("--block-selection", "Block selection", ("vbss", "Best score"), ("vbs", "First valid (like VBS)")),
            _Option(
                options=("--vbs",),
                label="VBS version",
                choice_labels=(("1", "1.x (crc8)"), ("2", "2.x+ (sum)"), ("3", "3.x (sum + white marker)")),
                none_label="Auto-detect",
            ),
            _opt("--skip-redundant-repeats", "Skip track repeats once all blocks were seen"),
            _Section("Diagnostics"),
            _opt("--use-python-mfm", "Use Python MFM decoder (slower)"),
        ),
    ),
    _Tab(
        "Repair",
        "🔧",
        "Floppy sector recovery and FileSystem Standard block repairs. FAST/FASTCOMPR use Reed-Solomon decoding.",
        (
            _opt("--repair-blocks", "Repair classes"),
            _opt("--no-repair", "Disable payload repairs (keep selected sync/number)"),
            _Section("Advanced search budgets"),
            _opt("--repair-max-candidates-per-block", "Maximum candidates per block"),
            _opt("--repair-max-combinations", "Maximum combinations"),
            _opt("--repair-max-passes", "Maximum repair passes"),
            _opt("--dos-crc-repair-max-passes", "Maximum AmigaDOS CRC repair passes"),
        ),
    ),
    _Tab(
        "Verify & identify",
        "🔍",
        "AmigaDOS checksum verification and identification of restored disk images.",
        (
            _opt("--verify-amiga-dos", "Verify AmigaDOS block checksums"),
            _opt("--id", "Identify backup with TOSEC/ADF-W databases"),
            _Option(options=("--id-threshold",), label="ADF-W name similarity threshold (%)", value_range=(0, 100)),
        ),
    ),
    _Tab(
        "Output",
        "📂",
        "Output location, image format, and extra files.",
        (
            _opt("--output-dir", "Output directory"),
            _opt(
                "--output-format",
                "Image format",
                ("adf", "ADF"),
                ("eadf:std", "Extended ADF (standard tracks)"),
                ("eadf:ext", "Extended ADF (raw MFM)"),
            ),
            _Option(
                options=("--split-video",),
                label="Split video into per-backup clips",
                unavailable_reason=_ffmpeg_unavailable_reason,
            ),
        ),
    ),
    _Tab(
        "Inspector",
        "🔬",
        "Interactive decode inspector for a video and its cached .vbss dump.",
        (
            _opt("--inspect", "Open inspector with .vbss dump"),
            _Option(options=("--sector",), label="Go to ADF sector", value_range=(0, _MAX_ADF_SECTOR)),
            _opt("--edit", "Open sector candidate editor"),
            _opt("--track", "Go to track"),
            _opt("--frame", "Go to frame"),
            _opt("--slot", "Go to frame slot"),
        ),
    ),
)


def layout_options() -> list[str]:
    return [
        option for tab in PARAMS_GUI_TABS for item in tab.items if isinstance(item, _Option) for option in item.options
    ]
