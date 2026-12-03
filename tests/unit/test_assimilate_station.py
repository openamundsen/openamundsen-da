from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from ruamel.yaml import YAML

from openamundsen_da.methods.pf.assimilate_station import (
    assimilate_station_hs_for_date,
    assimilate_station_swe_for_date,
)


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = YAML()
    with path.open("w", encoding="utf-8") as f:
        y.dump(payload, f)


def _write_series(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_project_config(project_dir: Path, *, include_legacy_sigma_keys: bool = False) -> None:
    station_cfg: dict[str, object] = {
        "default_station_uncertainty_pct": 25,
        "min_station_uncertainty_pct": 10,
        "single_station_factor": 2.0,
    }
    if include_legacy_sigma_keys:
        station_cfg["hs_sigma_abs_min"] = 0.10
        station_cfg["swe_sigma_abs_min"] = 20.0

    _write_yaml(
        project_dir / f"{project_dir.name}.yml",
        {
            "obs": {"stations": {"dir": "obs/stations"}},
            "data_assimilation": {"station": station_cfg},
        },
    )
    setup_dir = project_dir.parent.parent
    _write_yaml(
        setup_dir / "demo.yml",
        {
            "timestep": "3h",
            "timezone": 1,
        },
    )


class AssimilateStationTests(unittest.TestCase):
    def test_symmetric_station_ties_are_interpolated_for_hs_and_swe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [
                    {
                        "station_id": "station_a",
                        "station_uncertainty_pct": 10,
                        "hs_sigma_abs_min": 0.20,
                        "swe_sigma_abs_min": 20.0,
                    }
                ],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [
                    {"time": "2024-01-31 23:00:00", "snow_depth": 1.0, "swe": 100.0},
                    {"time": "2024-02-01 01:00:00", "snow_depth": 3.0, "swe": 300.0},
                ],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 2.0, "swe": 200.0}],
            )

            for assimilate, variable, expected_value, expected_sigma_base in (
                (
                    assimilate_station_hs_for_date,
                    "station_hs",
                    2.0,
                    math.hypot(0.20, 0.20),
                ),
                (
                    assimilate_station_swe_for_date,
                    "station_swe",
                    200.0,
                    math.hypot(20.0, 20.0),
                ),
            ):
                with self.subTest(variable=variable):
                    with patch("openamundsen_da.methods.pf.assimilate_station.logger.info") as info:
                        result = assimilate(
                            setup_dir=setup_dir,
                            step_dir=step_dir,
                            ensemble="prior",
                            date=datetime(2024, 2, 1),
                        )

                    diagnostic = result.diagnostics.iloc[0]
                    self.assertEqual(float(diagnostic["obs_value"]), expected_value)
                    self.assertEqual(diagnostic["matched_obs_time"], "2024-02-01 00:00:00")
                    self.assertEqual(float(diagnostic["obs_time_offset_seconds"]), 0.0)
                    self.assertAlmostEqual(float(diagnostic["sigma_base"]), expected_sigma_base)
                    self.assertAlmostEqual(float(diagnostic["sigma"]), expected_sigma_base * 2.0)
                    raw = assimilate(
                        setup_dir=setup_dir, step_dir=step_dir, ensemble="prior",
                        date=datetime(2024, 2, 1), evidence_only=True,
                    ).diagnostics.iloc[0]
                    self.assertEqual(raw["obs_source_times"], "2024-01-31T23:00:00|2024-02-01T01:00:00")
                    interpolation_calls = [
                        call
                        for call in info.call_args_list
                        if str(call.args[0]).startswith("Interpolated station")
                    ]
                    self.assertEqual(len(interpolation_calls), 1)
                    self.assertIn("Interpolated station {} {}", interpolation_calls[0].args[0])
                    self.assertEqual(interpolation_calls[0].args[1:3], ("station_a", variable))

    def test_station_observation_must_be_within_half_model_timestep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10, "hs_sigma_abs_min": 0.20}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2023-02-01 00:00:00", "snow_depth": 1.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0}],
            )

            with self.assertRaisesRegex(ValueError, "No active station observations"):
                assimilate_station_hs_for_date(
                    setup_dir=setup_dir,
                    step_dir=step_dir,
                    ensemble="prior",
                    date=datetime(2024, 2, 1),
                )

            raw = assimilate_station_hs_for_date(
                setup_dir=setup_dir, step_dir=step_dir, ensemble="prior", date=datetime(2024, 2, 1),
                evidence_only=True,
            )
            self.assertTrue(raw.diagnostics.empty)
            self.assertEqual(raw.weights["reason"].tolist(), ["no_active_station"])
            self.assertTrue(raw.weights["log_likelihood"].isna().all())
            self.assertFalse(raw.weights["accepted"].any())

    def test_station_observation_records_match_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10, "hs_sigma_abs_min": 0.20}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-02-01 01:00:00", "snow_depth": 1.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0}],
            )

            result = assimilate_station_hs_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 2, 1),
            )

            self.assertEqual(float(result.diagnostics["obs_time_offset_seconds"].iloc[0]), 3600.0)
            self.assertEqual(float(result.diagnostics["model_time_offset_seconds"].iloc[0]), 0.0)

    def test_station_hs_assimilation_combines_multiple_stations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [
                    {"station_id": "station_a", "station_uncertainty_pct": 10, "hs_sigma_abs_min": 0.12},
                    {"station_id": "station_b", "station_uncertainty_pct": 50, "hs_sigma_abs_min": 0.20},
                    {"station_id": "station_c", "station_uncertainty_pct": "", "hs_sigma_abs_min": 0.08},
                ],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 1.0, "swe": 100.0}],
            )
            _write_series(
                obs_dir / "station_b.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.5, "swe": 40.0}],
            )
            _write_series(
                obs_dir / "station_c.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.2, "swe": 20.0}],
            )

            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 1.02, "swe": 101.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_b.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.55, "swe": 39.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_c.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.18, "swe": 18.0}],
            )
            _write_series(
                prior_root / "member_002" / "results" / "point_station_a.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 1.30, "swe": 130.0}],
            )
            _write_series(
                prior_root / "member_002" / "results" / "point_station_b.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.20, "swe": 10.0}],
            )
            _write_series(
                prior_root / "member_002" / "results" / "point_station_c.csv",
                [{"time": "2024-01-03 00:00:00", "snow_depth": 0.05, "swe": 5.0}],
            )

            result = assimilate_station_hs_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 1, 3),
            )

            self.assertEqual(set(result.weights["member_id"]), {"member_001", "member_002"})
            self.assertEqual(int(result.weights["n_stations"].iloc[0]), 3)
            self.assertAlmostEqual(float(result.weights["weight"].sum()), 1.0, places=6)
            weights = result.weights.set_index("member_id")["weight"]
            self.assertGreater(float(weights["member_001"]), float(weights["member_002"]))

            self.assertEqual(len(result.diagnostics), 6)
            self.assertIn("uncertainty_source", result.diagnostics.columns)
            self.assertIn("sigma_abs_floor", result.diagnostics.columns)
            reviewed = assimilate_station_hs_for_date(
                setup_dir=setup_dir, step_dir=step_dir, ensemble="prior",
                date=datetime(2024, 1, 3), station_ids=("station_a",),
            )
            self.assertEqual(set(reviewed.diagnostics["station_id"]), {"station_a"})
            with self.assertRaisesRegex(ValueError, "Reviewed station IDs unavailable"):
                assimilate_station_hs_for_date(
                    setup_dir=setup_dir, step_dir=step_dir, ensemble="prior",
                    date=datetime(2024, 1, 3), station_ids=("station_a", "missing"),
                )
            station_c = result.diagnostics[result.diagnostics["station_id"] == "station_c"]
            self.assertTrue((station_c["uncertainty_source"] == "default").all())
            self.assertTrue((pd.to_numeric(station_c["sigma_abs_floor"], errors="coerce") == 0.08).all())
            self.assertTrue((pd.to_numeric(station_c["sigma"], errors="coerce") >= 0.08).all())

    def test_single_station_case_inflates_sigma(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10, "hs_sigma_abs_min": 0.20}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0, "swe": 30.0}],
            )

            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.05, "swe": 28.0}],
            )
            _write_series(
                prior_root / "member_002" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 0.80, "swe": 20.0}],
            )

            result = assimilate_station_hs_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 2, 1),
            )

            diag = result.diagnostics
            self.assertTrue(diag["single_station_inflated"].all())
            self.assertTrue((diag["sigma_abs_floor"] == 0.20).all())
            sigma_base = float(diag["sigma_base"].iloc[0])
            sigma = float(diag["sigma"].iloc[0])
            self.assertAlmostEqual(sigma_base, math.hypot(0.10, 0.20), places=6)
            self.assertAlmostEqual(sigma, math.hypot(0.10, 0.20) * 2.0, places=6)

    def test_station_use_for_da_false_is_not_assimilated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [
                    {
                        "station_id": "station_a",
                        "station_uncertainty_pct": 10,
                        "hs_sigma_abs_min": 0.20,
                        "use_for_da": True,
                    },
                    {
                        "station_id": "station_b",
                        "station_uncertainty_pct": 10,
                        "hs_sigma_abs_min": 0.20,
                        "use_for_da": False,
                    },
                ],
            )
            for station_id in ("station_a", "station_b"):
                _write_series(
                    obs_dir / f"{station_id}.csv",
                    [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0, "swe": 30.0}],
                )
                _write_series(
                    prior_root / "member_001" / "results" / f"point_{station_id}.csv",
                    [{"time": "2024-02-01 00:00:00", "snow_depth": 1.05, "swe": 28.0}],
                )

            result = assimilate_station_hs_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 2, 1),
            )

            self.assertEqual(set(result.diagnostics["station_id"]), {"station_a"})
            self.assertTrue(result.diagnostics["single_station_inflated"].all())

    def test_station_hs_sigma_uses_metadata_abs_floor_combination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [
                    {"station_id": "tiny_snow", "station_uncertainty_pct": 500, "hs_sigma_abs_min": 0.02},
                    {"station_id": "deep_snow", "station_uncertainty_pct": 10, "hs_sigma_abs_min": 0.20},
                ],
            )
            _write_series(
                obs_dir / "tiny_snow.csv",
                [{"time": "2024-02-21 00:00:00", "snow_depth": 0.003, "swe": 1.0}],
            )
            _write_series(
                obs_dir / "deep_snow.csv",
                [{"time": "2024-02-21 00:00:00", "snow_depth": 0.431166, "swe": 10.0}],
            )

            _write_series(
                prior_root / "member_001" / "results" / "point_tiny_snow.csv",
                [{"time": "2024-02-21 00:00:00", "snow_depth": 0.003, "swe": 1.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_deep_snow.csv",
                [{"time": "2024-02-21 00:00:00", "snow_depth": 0.431166, "swe": 10.0}],
            )

            result = assimilate_station_hs_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 2, 21),
            )

            diag = result.diagnostics.set_index("station_id")
            tiny_sigma = float(diag.loc["tiny_snow", "sigma_base"])
            deep_sigma = float(diag.loc["deep_snow", "sigma_base"])

            self.assertAlmostEqual(float(diag.loc["tiny_snow", "sigma_abs_floor"]), 0.02, places=6)
            self.assertAlmostEqual(float(diag.loc["deep_snow", "sigma_abs_floor"]), 0.20, places=6)
            self.assertAlmostEqual(tiny_sigma, math.hypot(0.003 * 5.0, 0.02), places=6)
            self.assertAlmostEqual(deep_sigma, math.hypot(0.431166 * 0.10, 0.20), places=6)
            self.assertGreater(deep_sigma, tiny_sigma)
            self.assertGreater(tiny_sigma, 0.02)

    def test_station_swe_uses_metadata_abs_sigma_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10, "swe_sigma_abs_min": 8.0}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-03-01 00:00:00", "snow_depth": 0.1, "swe": 5.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-03-01 00:00:00", "snow_depth": 0.1, "swe": 6.0}],
            )
            _write_series(
                prior_root / "member_002" / "results" / "point_station_a.csv",
                [{"time": "2024-03-01 00:00:00", "snow_depth": 0.1, "swe": 20.0}],
            )

            result = assimilate_station_swe_for_date(
                setup_dir=setup_dir,
                step_dir=step_dir,
                ensemble="prior",
                date=datetime(2024, 3, 1),
            )

            sigma_base = float(result.diagnostics["sigma_base"].iloc[0])
            sigma_abs_floor = float(result.diagnostics["sigma_abs_floor"].iloc[0])
            self.assertAlmostEqual(sigma_abs_floor, 8.0, places=6)
            self.assertAlmostEqual(sigma_base, math.hypot(5.0 * 0.10, 8.0), places=6)

    def test_station_hs_missing_metadata_floor_is_hard_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0, "swe": 30.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.05, "swe": 28.0}],
            )

            with self.assertRaisesRegex(ValueError, "hs_sigma_abs_min"):
                assimilate_station_hs_for_date(
                    setup_dir=setup_dir,
                    step_dir=step_dir,
                    ensemble="prior",
                    date=datetime(2024, 2, 1),
                )

    def test_station_swe_missing_metadata_floor_is_hard_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-03-01 00:00:00", "snow_depth": 0.1, "swe": 5.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-03-01 00:00:00", "snow_depth": 0.1, "swe": 6.0}],
            )

            with self.assertRaisesRegex(ValueError, "swe_sigma_abs_min"):
                assimilate_station_swe_for_date(
                    setup_dir=setup_dir,
                    step_dir=step_dir,
                    ensemble="prior",
                    date=datetime(2024, 3, 1),
                )

    def test_invalid_metadata_sigma_values_fail_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir)
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0, "swe": 30.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.05, "swe": 28.0}],
            )

            for bad_value in ("not-a-number", 0):
                with self.subTest(bad_value=bad_value):
                    _write_series(
                        obs_dir / "stations_da_metadata.csv",
                        [{"station_id": "station_a", "station_uncertainty_pct": 10, "hs_sigma_abs_min": bad_value}],
                    )
                    with self.assertRaisesRegex(ValueError, "hs_sigma_abs_min"):
                        assimilate_station_hs_for_date(
                            setup_dir=setup_dir,
                            step_dir=step_dir,
                            ensemble="prior",
                            date=datetime(2024, 2, 1),
                        )

    def test_legacy_project_sigma_floor_keys_do_not_provide_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_dir = root / "setup_root"
            project_dir = setup_dir / "projects" / "project_2024_2025"
            step_dir = project_dir / "steps" / "step_00_init"
            obs_dir = setup_dir / "obs" / "stations"
            prior_root = step_dir / "ensembles" / "prior"

            _write_project_config(project_dir, include_legacy_sigma_keys=True)
            _write_series(
                obs_dir / "stations_da_metadata.csv",
                [{"station_id": "station_a", "station_uncertainty_pct": 10}],
            )
            _write_series(
                obs_dir / "station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.0, "swe": 30.0}],
            )
            _write_series(
                prior_root / "member_001" / "results" / "point_station_a.csv",
                [{"time": "2024-02-01 00:00:00", "snow_depth": 1.05, "swe": 28.0}],
            )

            with self.assertRaisesRegex(ValueError, "hs_sigma_abs_min"):
                assimilate_station_hs_for_date(
                    setup_dir=setup_dir,
                    step_dir=step_dir,
                    ensemble="prior",
                    date=datetime(2024, 2, 1),
                )


if __name__ == "__main__":
    unittest.main()
