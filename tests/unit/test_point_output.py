from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest

from openamundsen_da.methods.viz.fraction_series import (
    load_member_series,
    load_open_loop_fraction_series,
)
from openamundsen_da.util import point_output as point_output_mod
from openamundsen_da.util.point_output import (
    _read_point_csv,
    compact_point_filenames,
    load_compact_point_series,
    validate_project_ensemble_points,
    write_project_ensemble_points,
)


def test_point_csv_rejects_unknown_text_but_accepts_missing_tokens(tmp_path: Path) -> None:
    path = tmp_path / "point.csv"
    path.write_text("date,swe\n2023-01-01,NA\n2023-01-02,bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized nonnumeric"):
        _read_point_csv(path)
    path.write_text("date,swe\n2023-01-01,NA\n2023-01-02,\n", encoding="utf-8")
    _times, frame = _read_point_csv(path)
    assert frame["swe"].isna().all()


def test_point_csv_accepts_mixed_iso_date_and_datetime_rows(tmp_path: Path) -> None:
    path = tmp_path / "point.csv"
    path.write_text(
        "date,swe\n"
        "2017-10-01,100\n"
        "2017-10-01 03:00:00,101\n"
        "2017-10-01T06:00:00,102\n",
        encoding="utf-8",
    )

    times, frame = _read_point_csv(path)

    expected = pd.DatetimeIndex(
        [
            "2017-10-01 00:00:00",
            "2017-10-01 03:00:00",
            "2017-10-01 06:00:00",
        ],
        name="date",
    )
    pd.testing.assert_index_equal(times, expected)
    np.testing.assert_array_equal(frame["swe"].to_numpy(), [100, 101, 102])


def test_point_csv_normalizes_mixed_timezone_aware_rows_to_utc(tmp_path: Path) -> None:
    path = tmp_path / "point.csv"
    path.write_text(
        "time,swe\n"
        "2017-10-01T00:00:00+02:00,100\n"
        "2017-10-01 03:00:00+02:00,101\n",
        encoding="utf-8",
    )

    times, _frame = _read_point_csv(path)

    expected = pd.DatetimeIndex(
        ["2017-09-30 22:00:00", "2017-10-01 01:00:00"],
        name="time",
    )
    pd.testing.assert_index_equal(times, expected)


def test_point_csv_normalizes_different_utc_offsets(tmp_path: Path) -> None:
    path = tmp_path / "point.csv"
    path.write_text(
        "time,swe\n"
        "2017-10-01T00:00:00+02:00,100\n"
        "2017-10-01T00:00:00+01:00,101\n",
        encoding="utf-8",
    )

    times, _frame = _read_point_csv(path)

    expected = pd.DatetimeIndex(
        ["2017-09-30 22:00:00", "2017-09-30 23:00:00"],
        name="time",
    )
    pd.testing.assert_index_equal(times, expected)


@pytest.mark.parametrize(
    "rows, message",
    [
        ("2017-10-01,100\n2017-10-01T03:00:00+02:00,101\n", "mixes timezone"),
        ("01/02/2017,100\n", "invalid ISO timestamp"),
        ("2017-10-01X03:00:00,100\n", "invalid ISO timestamp"),
        ("2017-10-01T03:00:00.1,100\n", "invalid ISO timestamp"),
        ("2017-10-01T03:00:00.123456789,100\n", "invalid ISO timestamp"),
        ("2017-10-01T03:00:00+14:99,100\n", "invalid ISO timestamp"),
        ("2017-10-01T03:00:00+24:00,100\n", "invalid ISO timestamp"),
    ],
)
def test_point_csv_rejects_ambiguous_timestamp_columns(
    tmp_path: Path,
    rows: str,
    message: str,
) -> None:
    path = tmp_path / "point.csv"
    path.write_text("date,swe\n" + rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _read_point_csv(path)


def test_point_csv_rejects_malformed_timestamp_in_mixed_column(tmp_path: Path) -> None:
    path = tmp_path / "point.csv"
    path.write_text(
        "date,swe\n2017-10-01,100\nnot-a-timestamp,101\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid ISO timestamp"):
        _read_point_csv(path)


def _write_point(root: Path, rows: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "point_station.csv").write_text("date,snow_depth,swe\n" + rows, encoding="utf-8")


def test_compact_point_export_preserves_mixed_step_timestamps(tmp_path: Path) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    step = project / "steps" / "step_00"
    step.mkdir(parents=True)
    (project / "demo.yml").write_text("start_date: 2017-10-01\n", encoding="utf-8")
    (step / "step_00.yml").write_text(
        "start_date: 2017-10-01T00:00:00\nend_date: 2017-10-01T03:00:00\n",
        encoding="utf-8",
    )
    rows = "2017-10-01,1,100\n2017-10-01 03:00:00,2,101\n"
    for member in ("open_loop", "member_001"):
        _write_point(step / "ensembles" / "prior" / member / "results", rows)

    write_project_ensemble_points(project)
    compact = load_compact_point_series(
        project,
        point_filename="point_station.csv",
        member="member_001",
        variable="snow_depth",
    )

    assert compact is not None
    expected_index = pd.DatetimeIndex(
        ["2017-10-01 00:00:00", "2017-10-01 03:00:00"]
    )
    pd.testing.assert_index_equal(compact.index, expected_index)
    np.testing.assert_array_equal(compact.to_numpy(), [1.0, 2.0])


def test_compact_point_export_rejects_timezone_mode_changes_between_steps(
    tmp_path: Path,
) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    (project / "demo.yml").parent.mkdir(parents=True)
    (project / "demo.yml").write_text(
        "start_date: 2017-10-01\nend_date: 2017-10-02\n",
        encoding="utf-8",
    )
    for step_name, step_timestamp, point_timestamp in (
        ("step_00", "2017-10-01 00:00:00", "2017-10-01 00:00:00"),
        ("step_01", "2017-10-02 00:00:00", "2017-10-02T00:00:00+02:00"),
    ):
        step = project / "steps" / step_name
        step.mkdir(parents=True)
        (step / f"{step_name}.yml").write_text(
            f"start_date: {step_timestamp}\nend_date: {step_timestamp}\n",
            encoding="utf-8",
        )
        for member in ("open_loop", "member_001"):
            _write_point(
                step / "ensembles" / "prior" / member / "results",
                f"{point_timestamp},1,100\n",
            )

    with pytest.raises(ValueError, match="mixes timezone-aware and naive source files"):
        write_project_ensemble_points(project)


def test_compact_point_validation_rejects_member_timezone_mode_change(
    tmp_path: Path,
) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    step = project / "steps" / "step_00"
    step.mkdir(parents=True)
    (project / "demo.yml").write_text("start_date: 2017-10-01\n", encoding="utf-8")
    (step / "step_00.yml").write_text(
        "start_date: 2017-10-01T00:00:00\nend_date: 2017-10-01T00:00:00\n",
        encoding="utf-8",
    )
    rows = "2017-10-01 00:00:00,1,100\n"
    for member in ("open_loop", "member_001"):
        _write_point(step / "ensembles" / "prior" / member / "results", rows)
    output = write_project_ensemble_points(project)
    _write_point(
        step / "ensembles" / "prior" / "member_001" / "results",
        "2017-10-01T00:00:00+00:00,1,100\n",
    )

    with pytest.raises(ValueError, match="Point time/variable schema differs"):
        validate_project_ensemble_points(project, output_nc=output)


def test_point_output_retains_open_loop_and_all_members_losslessly(tmp_path: Path) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    (project / "demo.yml").parent.mkdir(parents=True)
    (project / "demo.yml").write_text("start_date: 2023-01-01\nend_date: 2023-01-02\n", encoding="utf-8")
    for step_name, date, offset in (("step_00", "2023-01-01", 0), ("step_01", "2023-01-02", 10)):
        step = project / "steps" / step_name
        (step / f"{step_name}.yml").parent.mkdir(parents=True)
        (step / f"{step_name}.yml").write_text(
            f"start_date: {date}T00:00:00\nend_date: {date}T21:00:00\n",
            encoding="utf-8",
        )
        _write_point(
            step / "ensembles" / "prior" / "open_loop" / "results",
            f"{date} 00:00:00,{1.0 + offset},{100.0 + offset}\n",
        )
        for member_idx in (1, 2):
            _write_point(
                step / "ensembles" / "prior" / f"member_{member_idx:03d}" / "results",
                f"{date} 00:00:00,{member_idx + offset},{100 + member_idx + offset}\n",
            )

    output = write_project_ensemble_points(project)

    assert output.is_file()
    assert compact_point_filenames(project) == ["point_station.csv"]
    member = load_compact_point_series(
        project,
        point_filename="point_station.csv",
        member="member_002",
        variable="snow_depth",
    )
    assert member is not None
    np.testing.assert_array_equal(member.to_numpy(), [2.0, 12.0])
    with netCDF4.Dataset(output) as dataset:
        assert dataset.dimensions.keys() == {"time", "member", "point"}
        assert dataset.variables["snow_depth"].units == "m"
        assert dataset.variables["swe"].units == "kg m-2"
        assert dataset.variables["snow_depth"].filters()["zlib"] is True

    for csv_path in project.glob("steps/step_*/ensembles/prior/*/results/point_*.csv"):
        csv_path.unlink()
    open_loop = load_open_loop_fraction_series(project, "point_station.csv", "snow_depth")
    members = load_member_series(project, "point_station.csv", "snow_depth")
    assert open_loop is not None
    np.testing.assert_array_equal(open_loop["snow_depth"].to_numpy(), [1.0, 11.0])
    assert len(members) == 2
    np.testing.assert_array_equal(members[1].to_numpy(), [2.0, 12.0])


def test_point_output_refuses_incomplete_member_schema(tmp_path: Path) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    step = project / "steps" / "step_00"
    (step / "step_00.yml").parent.mkdir(parents=True)
    (step / "step_00.yml").write_text(
        "start_date: 2023-01-01T00:00:00\nend_date: 2023-01-01T21:00:00\n",
        encoding="utf-8",
    )
    _write_point(step / "ensembles" / "prior" / "open_loop" / "results", "2023-01-01,1,100\n")
    member_results = step / "ensembles" / "prior" / "member_001" / "results"
    member_results.mkdir(parents=True)

    with pytest.raises(ValueError, match="Point files differ"):
        write_project_ensemble_points(project)


def test_point_output_mean_collapses_overlapping_step_boundaries(tmp_path: Path) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "demo.yml").write_text("start_date: 2023-01-01\n", encoding="utf-8")
    rows_by_step = {
        "step_00": "2023-01-01,1,100\n2023-01-02,10,110\n",
        "step_01": "2023-01-02,14,114\n2023-01-03,3,103\n",
    }
    for step_name, rows in rows_by_step.items():
        step = project / "steps" / step_name
        step.mkdir(parents=True)
        (step / f"{step_name}.yml").write_text(
            "start_date: 2023-01-01\nend_date: 2023-01-03\n",
            encoding="utf-8",
        )
        for member in ("open_loop", "member_001"):
            _write_point(step / "ensembles" / "prior" / member / "results", rows)

    output = write_project_ensemble_points(project)
    compact = load_compact_point_series(
        project,
        point_filename="point_station.csv",
        member="member_001",
        variable="snow_depth",
    )
    assert compact is not None
    np.testing.assert_array_equal(compact.to_numpy(), [1.0, 12.0, 3.0])

    with netCDF4.Dataset(output, "a") as dataset:
        dataset.variables["snow_depth"][1, 1, 0] = 99.0
    with pytest.raises(ValueError, match="values do not match mean-collapsed"):
        validate_project_ensemble_points(project, output_nc=output)


def test_point_temp_validation_failure_preserves_accepted_target(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "setup" / "projects" / "demo"
    step = project / "steps" / "step_00"
    step.mkdir(parents=True)
    (step / "step.yml").write_text("start_date: 2023-01-01\n", encoding="utf-8")
    for member in ("open_loop", "member_001"):
        _write_point(step / "ensembles" / "prior" / member / "results", "2023-01-01,1,100\n")
    target = project / "results" / "points" / "ensemble_points.nc"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"accepted")
    monkeypatch.setattr(
        point_output_mod,
        "validate_project_ensemble_points",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad temp")),
    )

    with pytest.raises(ValueError, match="bad temp"):
        write_project_ensemble_points(project)
    assert target.read_bytes() == b"accepted"


def test_wsla_gate_reason_survives_compaction(tmp_path: Path) -> None:
    project = tmp_path / "setup/projects/demo"
    step = project / "steps/step_00"
    step.mkdir(parents=True)
    (project / "demo.yml").write_text("start_date: 2023-01-01\n")
    (step / "step_00.yml").write_text("start_date: 2023-01-01\n")
    filename = "point_wet_snow_line_roi.csv"
    field = "wet_snow_line_gate_reason"
    for member in ("open_loop", "member_001"):
        root = step / "ensembles/prior" / member / "results"
        root.mkdir(parents=True)
        (root / filename).write_text(
            f"time,wet_snow_line,{field}\n2023-01-01,,no_wet_pixels\n2023-01-02,1500,\n"
        )
    output = write_project_ensemble_points(project)
    with netCDF4.Dataset(output) as ds:
        assert ds[field].flag_meanings == "accepted no_valid_pixels no_wet_pixels no_crossing_fraction"
        np.testing.assert_array_equal(ds[field][:, 0, 0], [2, 0])
    restored = load_compact_point_series(project, point_filename=filename, member="member_001", variable=field)
    assert restored.tolist() == ["no_wet_pixels", ""]

    later = project / "steps/step_01"
    later.mkdir()
    (later / "step_01.yml").write_text("start_date: 2023-01-02\n")
    for member in ("open_loop", "member_001"):
        root = later / "ensembles/prior" / member / "results"
        root.mkdir(parents=True)
        (root / filename).write_text(f"time,wet_snow_line,{field}\n2023-01-02,,no_crossing_fraction\n")
    with pytest.raises(ValueError, match="Conflicting WSLA gate reasons"):
        write_project_ensemble_points(project)
