from pathlib import Path

from vbsdecode import _output_paths as output_paths


def test_auto_output_path_for_video_uses_source_stem_and_index(tmp_path: Path):
    video_path = tmp_path / "64plus4-01-03.avi"
    video_path.write_bytes(b"stub")

    output = output_paths._auto_output_path(video_path, 2, "PD Pack #3")

    assert output == tmp_path / "64plus4-01-03" / "002 - PD Pack #3.adf"


def test_auto_output_path_for_frame_dir_uses_directory_name(tmp_path: Path):
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()

    output = output_paths._auto_output_path(frame_dir, 1, "Disk:One")

    assert output == tmp_path / "001 - Disk_One.adf"


def test_auto_output_path_uses_unknown_when_label_is_blank(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output = output_paths._auto_output_path(video_path, 27, "   ")

    assert output == tmp_path / "capture" / "027 - Unknown.adf"


def test_output_path_with_bad_sector_suffix_appends_bad_count(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.adf"

    suffixed = output_paths._output_path_with_bad_sector_suffix(output_path, 1)

    assert suffixed == tmp_path / "001 - Disk_One [b 1 sect].adf"


def test_output_path_with_bad_sector_suffix_keeps_clean_name_when_no_bad_sectors(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.adf"

    suffixed = output_paths._output_path_with_bad_sector_suffix(output_path, 0)

    assert suffixed == output_path


def test_special_disk_type_tag_detects_modern_quarterback_backup_disk_number() -> None:
    adf_data = b"Qb01" + (b"\x00" * 32)

    assert output_paths._special_disk_type_tag(adf_data) == "(Quarterback 5-6 backup)(Disk 01)"


def test_special_disk_type_tag_detects_antique_quarterback_backup_disk_number() -> None:
    adf_data = b"QB01" + (b"\x00" * 32)

    assert output_paths._special_disk_type_tag(adf_data) == "(Quarterback 4 backup)(Disk 01)"


def test_append_output_label_tag_adds_space_for_plain_label() -> None:
    assert (
        output_paths._append_output_label_tag("Lotustr1", "(Quarterback 5-6 backup)(Disk 01)")
        == "Lotustr1 (Quarterback 5-6 backup)(Disk 01)"
    )


def test_append_output_label_tag_adds_space_before_parenthesized_special_suffix_after_bracket_tag() -> None:
    assert (
        output_paths._append_output_label_tag("Lotustr1[ADF-W]", "(Quarterback 5-6 backup)(Disk 01)")
        == "Lotustr1[ADF-W] (Quarterback 5-6 backup)(Disk 01)"
    )


def test_strip_special_disk_type_tag_removes_legacy_and_descriptive_suffixes() -> None:
    assert output_paths._strip_special_disk_type_tag("Lotustr1 [QB backup disk 01]") == "Lotustr1"
    assert output_paths._strip_special_disk_type_tag("Lotustr1 (Quarterback 4 backup)(Disk 01)") == "Lotustr1"


def test_unique_output_path_keeps_name_when_file_does_not_exist(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.adf"

    unique_path = output_paths._unique_output_path(output_path)

    assert unique_path == output_path


def test_unique_output_path_appends_counter_when_adf_exists(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.adf"
    output_path.write_bytes(b"existing")
    (tmp_path / "001 - Disk_One (1).adf").write_bytes(b"existing")

    unique_path = output_paths._unique_output_path(output_path)

    assert unique_path == tmp_path / "001 - Disk_One (2).adf"


def test_unique_output_path_appends_counter_after_bad_sector_suffix(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One [b 15 sect].adf"
    output_path.write_bytes(b"existing")

    unique_path = output_paths._unique_output_path(output_path)

    assert unique_path == tmp_path / "001 - Disk_One [b 15 sect] (1).adf"


def test_output_path_with_bad_sector_suffix_preserves_extended_adf_suffix(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.extended.adf"

    suffixed = output_paths._output_path_with_bad_sector_suffix(output_path, 2)

    assert suffixed == tmp_path / "001 - Disk_One [b 2 sect].extended.adf"


def test_unique_output_path_preserves_extended_adf_suffix(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.extended.adf"
    output_path.write_bytes(b"existing")

    unique_path = output_paths._unique_output_path(output_path)

    assert unique_path == tmp_path / "001 - Disk_One (1).extended.adf"


def test_unique_output_dir_appends_counter_when_directory_exists(tmp_path: Path):
    output_dir = tmp_path / "split"
    output_dir.mkdir()
    (tmp_path / "split (1)").mkdir()

    unique_dir = output_paths._unique_output_dir(output_dir)

    assert unique_dir == tmp_path / "split (2)"


def test_unique_output_dir_adds_suffix_when_video_dir_exists(tmp_path: Path):
    output_dir = tmp_path / "capture"
    output_dir.mkdir()

    unique_dir = output_paths._unique_output_dir(output_dir)

    assert unique_dir == tmp_path / "capture (1)"


def test_split_output_dir_appends_normalized_dir_tag(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output_dir = output_paths._split_output_dir(video_path, "far,mix")

    assert output_dir == tmp_path / "capture [far.mix]"


def _split_output_dir_with_tags(input_path: Path, dir_tags: tuple[str, ...]) -> Path:
    normalized_tags = output_paths._normalize_dir_tags(dir_tags)
    return input_path.parent / output_paths._append_output_label_tag(input_path.stem, normalized_tags)


def test_split_output_dir_with_tags_appends_comma_joined_brackets(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output_dir = _split_output_dir_with_tags(video_path, ("id", "dos", "search-far"))

    assert output_dir == tmp_path / "capture [id,dos,search-far]"


def test_append_output_dir_tags_adds_second_bracket_group(tmp_path: Path):
    output_dir = tmp_path / "capture [id,dos]"

    tagged_dir = output_paths._append_output_dir_tags(output_dir, ("87.57%", "t=17", "ok=6", "bs=133"))

    assert tagged_dir == tmp_path / "capture [id,dos][87.57%,t=17,ok=6,bs=133]"


def test_append_output_dir_tags_separates_plain_name_with_space(tmp_path: Path):
    tagged_dir = output_paths._append_output_dir_tags(tmp_path / "capture", ("87.57%",))

    assert tagged_dir == tmp_path / "capture [87.57%]"


def test_auto_output_dir_uses_sanitized_label(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output = output_paths._auto_output_dir(video_path, 1, "ZeeWolf:Classes")

    assert output == tmp_path / "capture" / "001 - ZeeWolf_Classes"


def test_split_output_path_uses_sanitized_label(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output = output_paths._split_output_path(video_path, 2, "Workbench 1.3")

    assert output == tmp_path / "capture" / "002_Workbench_1.3.avi"


def test_split_output_path_collapses_ndos_prefix(tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    output = output_paths._split_output_path(video_path, 3, "NDOS #2")

    assert output == tmp_path / "capture" / "003_NDOS.avi"
