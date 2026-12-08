"""Stationarity, member identity and shared controls for the PBS forcing comparison."""

import numpy as np
import pandas as pd
import pytest
import yaml

from openamundsen_da.core.forcing_persistence import StationaryForcing, validate_pbs_forcing
from openamundsen_da.core.prior_forcing import build_prior_ensemble, validate_prior_forcing_manifest
from openamundsen_da.core.terrain_forcing import read_unit_forcing


START = pd.Timestamp("2022-10-01")
PRIOR = dict(ensemble_size=2, random_seed=42, sigma_t=.5, mu_p=.18,
             sigma_p=.48, sigma_rh=.3, sigma_sw=.05)


def configuration(**variables):
    return {
        "method": "particle_batch_smoother",
        "prior_forcing": PRIOR,
        "particle_batch_smoother": {"forcing_persistence": variables},
    }


@pytest.mark.parametrize("setting", ["fixed", {"decorrelation_hours": 24}, {"decorrelation_hours": 1500}])
def test_precipitation_marginal_and_temporal_correlation(setting):
    rng = np.random.default_rng(42)
    initial = rng.lognormal(PRIOR["mu_p"], PRIOR["sigma_p"], 2500)
    da = configuration(precipitation=setting)
    final = []
    for i, factor in enumerate(initial):
        values = [[0.35, factor, -0.75, 0.9]]
        trajectory = StationaryForcing(da, 17, str(i), START, "24h", values)
        moved = trajectory.at(START + pd.Timedelta(days=2))[0]
        np.testing.assert_array_equal(moved[[0, 2, 3]], [0.35, -0.75, 0.9])
        final.append(moved[1])
    if setting == "fixed":
        np.testing.assert_array_equal(final, initial)
        return
    log_final = np.log(final)
    assert log_final.mean() == pytest.approx(PRIOR["mu_p"], abs=.03)
    assert log_final.std() == pytest.approx(PRIOR["sigma_p"], abs=.025)
    assert np.mean(final) == pytest.approx(np.exp(PRIOR["mu_p"] + PRIOR["sigma_p"]**2 / 2), abs=.035)
    assert np.corrcoef(np.log(initial), log_final)[0, 1] == pytest.approx(
        np.exp(-48 / setting["decorrelation_hours"]), abs=.04,
    )


def test_member_replay_and_common_innovations_at_model_times():
    duration = {"decorrelation_hours": 5}
    da = configuration(air_temperature=duration, precipitation=duration)
    start_values = [[-.25, .6, -.2, 1.1]]
    end = START + pd.Timedelta("9h")
    def trajectory(config=da, member="a", start=START):
        return StationaryForcing(config, 71, member, start, "3h", start_values)
    whole = trajectory()
    np.testing.assert_array_equal(whole.at(START), start_values)
    whole.at(START + pd.Timedelta("3h"))
    terminal = whole.at(end)
    np.testing.assert_array_equal(terminal, trajectory().at(end))
    np.testing.assert_array_equal(terminal, whole.at(end))
    precipitation_only = trajectory(configuration(precipitation=duration)).at(end)
    assert terminal[0, 1] == precipitation_only[0, 1]
    assert terminal[0, 0] != precipitation_only[0, 0]
    assert terminal[0, 1] != trajectory(member="b").at(end)[0, 1]
    later = START + pd.DateOffset(years=1)
    assert terminal[0, 1] != trajectory(start=later).at(later + pd.Timedelta("9h"))[0, 1]


def test_winter_initial_draws_shared_between_settings_independent_between_winters(tmp_path):
    setup = tmp_path / "setup"
    meteo = setup / "meteo"
    meteo.mkdir(parents=True)
    (setup / "domain.yml").write_text("timestep: h\n")
    (meteo / "station.csv").write_text(
        "date,temp,precip,rel_hum,sw_in\n"
        "2022-10-01,273.15,1,80,100\n2023-10-01,273.15,1,80,100\n"
    )
    def draw(project_name, start, da, workers, step_name="step_00_init"):
        project = setup / "projects" / project_name
        step = project / "steps" / step_name
        step.mkdir(parents=True)
        (project / f"{project_name}.yml").write_text(yaml.safe_dump({"data_assimilation": da}))
        (step / "step_00.yml").write_text(yaml.safe_dump({"start_date": start, "end_date": start}))
        build_prior_ensemble(meteo, project, step, max_workers=workers)
        manifest = validate_prior_forcing_manifest(input_meteo_dir=meteo, project_dir=project, step_dir=step)
        assert manifest["event_key"] == (step_name if step_name == "step_00_init" else pd.Timestamp(start).isoformat())
        root = step / "ensembles" / "prior"
        ol_csv = (root / "open_loop" / "meteo" / "station.csv").read_bytes()
        members = [root / name for name in ("member_001", "member_002")]
        keys = ("delta_T", "f_p", "delta_dew_point", "f_sw")
        draws = np.array([[row[key] for key in keys] for row in manifest["members"]])
        if da.get("method") == "particle_batch_smoother" or "forcing_persistence" in da:
            for i, member in enumerate(members):
                assert (member / "meteo" / "station.csv").read_bytes() == ol_csv
                np.testing.assert_array_equal(draws[i], read_unit_forcing(member, [1])[1])
        return draws
    fixed = draw("fixed", "2022-10-01", configuration(), 1)
    short = draw("short", "2022-10-01", configuration(precipitation={"decorrelation_hours": 24}), 2)
    np.testing.assert_array_equal(fixed, short)
    assert np.all(fixed[0] != fixed[1])
    matched_pf = draw("filter", "2022-10-01", {"prior_forcing": PRIOR}, 1)
    np.testing.assert_array_equal(fixed, matched_pf)
    stationary_pf = draw("stationary_filter", "2022-10-01", {
        "forcing_persistence": {"precipitation": {"decorrelation_hours": 24}}, "prior_forcing": PRIOR,
    }, 2)
    np.testing.assert_array_equal(short, stationary_pf)
    other_winter = draw("fixed", "2023-10-01", configuration(), 1, step_name="step_01_20231001")
    assert np.all(other_winter != fixed)


@pytest.mark.parametrize("entry", ["24h", {}, {"std_24h": .2}, {"decorrelation_hours": 0},
                                   {"decorrelation_hours": float("inf")}, {"decorrelation_hours": True}])
def test_reject_invalid_persistence(entry):
    with pytest.raises(ValueError, match="forcing_persistence.precipitation"):
        validate_pbs_forcing(configuration(precipitation=entry))


def test_reject_unrecognized_variable_and_random_walk():
    with pytest.raises(ValueError, match="forcing_persistence"):
        validate_pbs_forcing(configuration(rain="fixed"))
    with pytest.raises(ValueError, match="random_walk"):
        validate_pbs_forcing({"random_walk": {}, **configuration()})
