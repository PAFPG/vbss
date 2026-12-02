import json
from types import SimpleNamespace

import pytest

from vbsdecode._restore_report import load_restore_baseline, print_restore_comparison, restore_comparison


def _entry(bad, missing=0, ratio=None):
    return {
        "bad_sectors": bad,
        "missing_sectors": missing,
        "disk_identification": {"selected_source": "adfw", "selected_similarity_ratio": ratio},
    }


def test_restore_comparison_classifies_changes():
    assert restore_comparison(_entry(3, 11), _entry(3))[0] == "Improved"
    assert restore_comparison(_entry(3), _entry(4))[0] == "Worsened"
    assert restore_comparison(_entry(3), _entry(3))[0] == "Unchanged"
    assert restore_comparison(_entry(3, ratio=1), _entry(2, ratio=0.994))[0] == "Mixed"
    assert restore_comparison(_entry(0, ratio=0.994), _entry(0, ratio=1))[0] == "Improved"


def test_missing_identification_is_not_a_regression():
    assert restore_comparison(_entry(3, ratio=1), _entry(2))[0] == "Improved"
    assert "not compared: ID %" in restore_comparison(_entry(3, ratio=1), _entry(2))[1]
    assert restore_comparison({**_entry(0), "decoded": False}, _entry(0))[0] == "Not compared"
    assert restore_comparison(None, _entry(0))[0] == "Not compared"
    assert restore_comparison(_entry(0), None)[0] == "Not compared"


def test_report_matches_original_backup_numbers_and_reports_failed_runs(capsys):
    print_restore_comparison(
        {210: _entry(3, 11), 211: _entry(0)},
        [{"backup_number": 210, "backup_name": "sen_dysk1", **_entry(3)}],
    )
    text = capsys.readouterr().out
    assert "210 [Improved] sen_dysk1: bad+missing: 14 -> 3" in text
    assert "211 [Not compared]" in text


def test_baseline_survives_index_overwrite(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"backups": [{"backup_number": 210, **_entry(3, 11)}]}), encoding="utf-8")
    baseline = load_restore_baseline(index, [210, 211])
    index.write_text(json.dumps({"backups": [{"backup_number": 210, **_entry(0)}]}), encoding="utf-8")
    assert baseline[210]["bad_sectors"] == 3
    assert baseline[210]["missing_sectors"] == 11
    assert baseline[211] is None


def test_used_sector_regression_is_not_hidden_by_total_improvement():
    previous = {**_entry(10), "bad_unused_sectors": 10, "missing_unused_sectors": 0}
    current = {**_entry(2), "bad_unused_sectors": 0, "missing_unused_sectors": 0}
    assert restore_comparison(previous, current)[0] == "Mixed"


def test_file_backup_missing_counts():
    previous = {"file_backup": {"files": 13, "recovered_files": 10, "directories": 2, "recovered_directories": 2}}
    current = {"file_backup": {"files": 13, "recovered_files": 13, "directories": 2, "recovered_directories": 2}}
    assert restore_comparison(previous, current)[0] == "Improved"


@pytest.mark.parametrize("dry_run", [False, True])
def test_vbss_batch_reports_even_without_saved_index(monkeypatch, tmp_path, capsys, dry_run):
    from vbsdecode import _vbss_runner as runner

    args = SimpleNamespace(
        id=False, dry_run=dry_run, output_dir=tmp_path, restore_baseline={210: _entry(3), 211: _entry(0)}
    )
    deps = SimpleNamespace(
        perf_counter=lambda: 1.0, effective_vbs_mode=lambda _args: "auto", paint=lambda text, _role: text
    )
    monkeypatch.setattr(runner, "_run_vbss_merge_request", lambda *args, **kwargs: SimpleNamespace(rc=0))
    monkeypatch.setattr(runner, "_write_vbss_batch_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_print_vbss_batch_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_vbss_batch_index_entries", lambda _results: [_entry(0)])
    assert (
        runner._run_vbss_batch_inputs(args, (tmp_path / "210 - first.vbss", tmp_path / "211 - second.vbss"), deps=deps)
        == 0
    )
    text = capsys.readouterr().out
    assert "210 [Improved]" in text
    assert "211 [Unchanged]" in text


def test_video_finish_prints_comparison_in_brief_dry_run(monkeypatch, tmp_path, capsys):
    from vbsdecode import _cli_decode_pipeline as pipeline
    from vbsdecode._sequence_pipeline import _DecodePipelineFinishRequest

    monkeypatch.setattr(pipeline, "_write_backup_index_bound", lambda *args, **kwargs: None)
    request = _DecodePipelineFinishRequest(
        rc=0,
        input_path=tmp_path / "capture.avi",
        source=SimpleNamespace(),
        backup_index_entries=[{"backup_number": 210, **_entry(3)}],
        decoded_summaries=[],
        dry_run=True,
        output_root=tmp_path,
        vbs_mode="auto",
        start_time=0,
        brief=True,
        verbose=False,
        very_verbose=False,
        run_timings=SimpleNamespace(),
        restore_baseline={210: _entry(3, 11)},
    )
    assert pipeline._finish_decode_pipeline(request=request) == 0
    assert "210 [Improved]" in capsys.readouterr().out
