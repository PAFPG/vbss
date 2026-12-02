from __future__ import annotations

from vbsdecode import _cli_merge_prelude as merge_prelude
from vbsdecode.vbs_dump import VbsDiskDump


def _make_dump(*, label: str = "Test Disk") -> VbsDiskDump:
    return VbsDiskDump(
        label=label,
        source_path="capture.vbss",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(),
    )


def test_prepare_merge_vbs_inputs_skips_repaired_block_entries_when_not_very_verbose() -> None:
    calls = 0
    dump = _make_dump()

    def fake_repaired_block_entries_from_dump(_dump: VbsDiskDump) -> tuple[object, ...]:
        nonlocal calls
        calls += 1
        return (("unused",),)

    result = merge_prelude._prepare_merge_vbs_inputs(
        (),
        vbs_mode="sum",
        vbs_track_dumps=None,
        vbs_disk_dumps=(dump,),
        disk_label=None,
        include_repaired_block_entries=False,
        deps=merge_prelude._MergePreludeDeps(
            load_vbs_dump=lambda _path: dump,
            normalize_disk_label=lambda value: value or "Recovered Disk",
            resolve_auto_checksum_mode_for_blocks=lambda *args, **kwargs: "sum",
            set_active_checksum_mode=lambda _mode: None,
            repaired_block_entries_from_dump=fake_repaired_block_entries_from_dump,
        ),
    )

    assert result.repaired_block_entries == ()
    assert calls == 0


def test_prepare_merge_vbs_inputs_warns_for_previous_version(capsys) -> None:
    dump = VbsDiskDump(
        label="Legacy dump",
        source_path="capture.avi",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(),
        source_version=99,
    )

    merge_prelude._prepare_merge_vbs_inputs(
        ("legacy.vbss",),
        vbs_mode="sum",
        vbs_track_dumps=None,
        vbs_disk_dumps=None,
        disk_label=None,
        deps=merge_prelude._MergePreludeDeps(
            load_vbs_dump=lambda _path: dump,
            normalize_disk_label=lambda value: value or "Recovered Disk",
            resolve_auto_checksum_mode_for_blocks=lambda *args, **kwargs: "sum",
            set_active_checksum_mode=lambda _mode: None,
            repaired_block_entries_from_dump=lambda _dump: (),
        ),
    )

    warning = capsys.readouterr().err
    assert "legacy.vbss was created by a previous VBSS version (99)" in warning
    assert "Reprocess the source video (capture.avi) when possible" in warning


def test_prepare_merge_vbs_inputs_collects_repaired_block_entries_when_very_verbose() -> None:
    dump_a = _make_dump(label="Disk A")
    dump_b = _make_dump(label="Disk B")

    result = merge_prelude._prepare_merge_vbs_inputs(
        (),
        vbs_mode="sum",
        vbs_track_dumps=None,
        vbs_disk_dumps=(dump_a, dump_b),
        disk_label=None,
        include_repaired_block_entries=True,
        deps=merge_prelude._MergePreludeDeps(
            load_vbs_dump=lambda _path: dump_a,
            normalize_disk_label=lambda value: value or "Recovered Disk",
            resolve_auto_checksum_mode_for_blocks=lambda *args, **kwargs: "sum",
            set_active_checksum_mode=lambda _mode: None,
            repaired_block_entries_from_dump=lambda dump: (
                (dump.label, "shared"),
                (dump.label, "unique"),
            ),
        ),
    )

    assert result.repaired_block_entries == (
        ("Disk A", "shared"),
        ("Disk A", "unique"),
        ("Disk B", "shared"),
        ("Disk B", "unique"),
    )
