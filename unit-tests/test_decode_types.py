from __future__ import annotations

from io import StringIO

from vbsdecode import _decode_types as decode_types


def test_run_timings_print_summary_is_suppressed():
    timings = decode_types._RunTimings(
        sequence_scan=2.0,
        disk_decode=10.0,
        file_restore=1.5,
        output_write=0.5,
        sequences=2,
        disk_phase=decode_types._DiskPhaseTimings(
            load_frame=3.0,
            decode_frame_blocks=4.0,
            assemble_track=1.0,
            decode_track_sectors=1.5,
            merge_track_results=0.8,
            write_output=0.2,
            track_count=4,
        ),
    )
    stream = StringIO()

    timings.print_summary(16.5, stream=stream)

    output = stream.getvalue()
    assert output == ""
