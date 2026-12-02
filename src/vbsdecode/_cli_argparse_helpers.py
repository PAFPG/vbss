from __future__ import annotations

import argparse
from pathlib import Path

from .floppy_restore import REPAIR_BLOCK_CHOICES, REPAIR_BLOCK_MIX_CHOICES, RepairBudget
from .png_input import validate_sample_effort

PARAMS_GUI_OPTION = "--wizard"


class _DescriptionFirstArgumentParser(argparse.ArgumentParser):
    no_args_usage_header = ""
    examples: tuple[tuple[str, str], ...] = ()

    def format_help(self) -> str:
        formatter = self._get_formatter()

        formatter.add_text(self.description)
        formatter.add_usage(self.usage, self._actions, self._mutually_exclusive_groups)

        for action_group in self._action_groups:
            formatter.start_section(action_group.title)
            formatter.add_text(action_group.description)
            formatter.add_arguments(action_group._group_actions)
            formatter.end_section()

        formatter.add_text(self.epilog)
        if self.examples:
            # Python 3.14+ supplies colors through the active argparse formatter.
            theme = getattr(formatter, "_theme", None)
            reset = getattr(theme, "reset", "")
            program = f"{getattr(theme, 'prog', '')}vbss{reset}"
            option_color = getattr(theme, "long_option", "")
            label_color = getattr(theme, "label", "")
            formatter.start_section("Examples")
            for description, arguments in self.examples:
                colored_arguments = " ".join(
                    f"{option_color if arg.startswith('--') else label_color}{arg}{reset}" for arg in arguments.split()
                )
                formatter.add_text(f"{description}\n{program} {colored_arguments}")
            formatter.end_section()

        formatted_help = formatter.format_help()
        header_source = self.no_args_usage_header
        if callable(header_source):
            header = header_source.__func__() if getattr(header_source, "__self__", None) is self else header_source()
        else:
            header = header_source
        if not header:
            return formatted_help
        return f"{header}\n{formatted_help}"


def _parse_sample_effort(value: str) -> int:
    try:
        sample_effort = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid sample effort: {value}") from exc

    try:
        return validate_sample_effort(sample_effort)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _build_repair_budget(
    *,
    max_candidates_per_block: int,
    max_combinations: int,
    max_passes: int,
    dos_crc_max_passes: int,
) -> RepairBudget | None:
    default_budget = RepairBudget()
    budget = RepairBudget(
        max_candidates_per_block=max_candidates_per_block,
        max_combinations=max_combinations,
        max_passes=max_passes,
        dos_crc_max_passes=dos_crc_max_passes,
    )
    return None if budget == default_budget else budget


VIDEO_STANDARD_CHOICES = ("pal", "ntsc", "ntsc-in-pal")


class _VideoStandardAction(argparse.Action):
    """``--video-standard``: sets the pal/ntsc/ntsc_in_pal flags the pipeline and dump metadata use."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        setattr(namespace, self.dest, values)
        namespace.pal = values == "pal"
        namespace.ntsc = values == "ntsc"
        namespace.ntsc_in_pal = values == "ntsc-in-pal"


class _RestoreIndexAction(argparse.Action):
    """``--restore-index``: a directory holding the backup index, or the index file itself."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        path = Path(values).resolve()
        setattr(namespace, self.dest, path)
        namespace.restore_backup_dir = path if path.is_dir() else None
        namespace.restore_backup_index = None if path.is_dir() else path


class _AllRepairBlocks(tuple):
    """``--repair-blocks all``: every category; option validation drops adf-w when --id is absent."""


def _parse_repair_blocks(value: str) -> tuple[str, ...]:
    text = value.strip().lower()
    if not text or text == "none":
        return ()
    if text == "all":
        return _AllRepairBlocks(REPAIR_BLOCK_CHOICES)

    aliases = {
        "column": "column-mix",
        "splice": "column-mix",
        "line": "line-mix",
        "sparse-line": "sparse-line-mix",
        "line-sparse": "sparse-line-mix",
        "sparse-row": "sparse-row-mix",
        "row-sparse": "sparse-row-mix",
    }

    parsed: list[str] = []
    for part in text.split(","):
        token = aliases.get(part.strip().lower(), part.strip().lower())
        if token == "mix":
            parsed.extend(choice for choice in REPAIR_BLOCK_MIX_CHOICES if choice not in parsed)
            continue
        if token not in REPAIR_BLOCK_CHOICES:
            raise argparse.ArgumentTypeError(
                f"invalid repair block option {token!r}; choose from mix, {', '.join(REPAIR_BLOCK_CHOICES)}"
            )
        if token not in parsed:
            parsed.append(token)
    return tuple(parsed)
