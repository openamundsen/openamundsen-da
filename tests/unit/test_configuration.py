from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from openamundsen_da.configuration import load_project_configuration
from openamundsen_da.exceptions import ProjectValidationError
from openamundsen_da.pipeline.project_skeleton import ProjectStepPlan, plan_project_steps
from openamundsen_da.planner.validation import validate_schedule
from openamundsen_da.util.da_events import load_assimilation_events


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_valid_project(tmp_path: Path) -> Path:
    setup_dir = tmp_path / "alpine"
    project_dir = setup_dir / "projects" / "winter"
    project_dir.mkdir(parents=True)
    (setup_dir / "alpine.yml").write_text(
        """
input_data:
  grids:
    dir: grids
  meteo:
    dir: meteo
output_data:
  grids:
    format: netcdf
""".lstrip(),
        encoding="utf-8",
    )
    (project_dir / "winter.yml").write_text(
        """
run_mode: single
start_date: '2022-10-01'
end_date: '2023-06-30'
obs:
  stations:
    dir: obs/stations
  snowcover:
    dir: obs/snowcover
    format: geotiff
    product_tag: SNOWCOVER
    summary_csv: obs/summaries/winter/scf_summary.csv
    classes:
      valid: [0, 1]
      cloud: [2]
      water: [3]
      nodata: [255]
data_assimilation:
  prior_forcing:
    ensemble_size: 3
    random_seed: 11
    sigma_t: 0.5
    mu_p: 0.0
    sigma_p: 0.2
    sigma_rh: 0.3
    sigma_sw: 0.05
  resampling:
    algorithm: systematic
    ess_threshold_ratio: 0.7
    seed: 12
  rejuvenation:
    seed: 13
  likelihood:
    scf:
      obs_sigma: 0.1
      use_binomial: false
      sigma_floor: 0.05
      sigma_cloud_scale: 0.1
      min_sigma: 0.03
      min_support_coverage_ratio: 0.0
  restart:
    dump_state: true
    state_pattern: model_state.pickle.gz
  uncertainty:
    scf:
      enabled: true
      input_dir: obs/snowcover
      ingest: {scf_variable: fsc}
      assimilation: {sigma_mode: formula}
  output:
    grids:
      format: netcdf
  assimilation_events:
    - date: '2023-04-26'
      variable: scf
      product: SNOWCOVER
""".lstrip(),
        encoding="utf-8",
    )
    return project_dir


@pytest.fixture
def reference_project(tmp_path: Path) -> Path:
    project = _write_valid_project(tmp_path)
    setup = project.parent.parent / "alpine.yml"
    setup.write_text("timestep: 3h\n" + setup.read_text())
    path = project / "winter.yml"
    yaml = YAML()
    config = yaml.load(path)
    config.pop("obs")
    stages = config["data_assimilation"]
    config["data_assimilation"] = {
        "method": "ensemble_open_loop",
        "prior_forcing": stages["prior_forcing"],
        "output": stages["output"],
    }
    yaml.dump(config, path)
    return project


@pytest.mark.parametrize("schedule", [None, [], "events.csv"])
def test_reference_plans_one_full_period_without_observations(reference_project, schedule):
    project = reference_project
    yaml = YAML()
    path = project / "winter.yml"
    config = yaml.load(path)
    if schedule is not None:
        config["data_assimilation"]["assimilation_events"] = schedule
        yaml.dump(config, path)
    if isinstance(schedule, str):
        (project / schedule).write_text("variable,date\n")

    validated = load_project_configuration(project)
    assert validated.planner_inputs == ((project / schedule,) if isinstance(schedule, str) else ())
    assert not validate_schedule(project).errors
    assert load_assimilation_events(project) == []
    assert plan_project_steps(validated.setup_dir, project) == (
        ProjectStepPlan("step_00_init", datetime(2022, 10, 1), datetime(2023, 6, 30)),
    )


@pytest.mark.parametrize("external", [False, True])
def test_reference_rejects_nonempty_schedule_before_observation_lookup(reference_project, external):
    project = reference_project
    path = project / "winter.yml"
    yaml = YAML()
    config = yaml.load(path)
    rows = [{"date": "2023-04-26", "variable": "station_hs"}]
    config["data_assimilation"]["assimilation_events"] = "events.yml" if external else rows
    if external:
        yaml.dump(rows, project / "events.yml")
    yaml.dump(config, path)

    message = "must be omitted or empty for ensemble_open_loop"
    with pytest.raises(ProjectValidationError, match=message):
        load_project_configuration(project)
    assert any(message in error for error in validate_schedule(project).errors)
    with pytest.raises(ValueError, match=message):
        plan_project_steps(project.parent.parent, project)
    with pytest.raises(ValueError, match=message):
        load_assimilation_events(project)


def test_empty_schedule_still_rejected_for_particle_filter(tmp_path):
    project = _write_valid_project(tmp_path)
    path = project / "winter.yml"
    yaml = YAML()
    config = yaml.load(path)
    config["data_assimilation"]["assimilation_events"] = []
    yaml.dump(config, path)
    with pytest.raises(ProjectValidationError, match="assimilation_events must be a non-empty list"):
        load_project_configuration(project)


@pytest.mark.parametrize("stage", ["resampling", "rejuvenation"])
def test_reference_rejects_particle_filter_stages(reference_project, stage):
    path = reference_project / "winter.yml"
    yaml = YAML()
    config = yaml.load(path)
    config["data_assimilation"][stage] = {}
    yaml.dump(config, path)
    with pytest.raises(ProjectValidationError, match=stage):
        load_project_configuration(reference_project)


def test_project_validation_rejects_misspelled_optical_reference_setting(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(path.read_text().replace(
        "  prior_forcing:", "  benchmark:\n    optical_reference: {min_snow_percent: 10}\n  prior_forcing:"
    ))
    with pytest.raises(ProjectValidationError, match="min_snow_percent"):
        load_project_configuration(project_dir)


def test_load_project_configuration_returns_canonical_absolute_paths(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)

    config = load_project_configuration(project_dir)

    assert config.project_dir == project_dir.resolve()
    assert config.setup_dir == project_dir.parent.parent.resolve()
    assert config.model_grid_format == "netcdf"


@pytest.mark.parametrize("with_legacy_block", [True, False])
def test_random_walk_configuration_uses_setup_clock(tmp_path: Path, with_legacy_block: bool) -> None:
    project_dir = _write_valid_project(tmp_path)
    setup = project_dir.parent.parent / "alpine.yml"
    setup.write_text("timestep: 3H\n" + setup.read_text())
    path = project_dir / "winter.yml"
    config = path.read_text().replace(
        "data_assimilation:\n",
        """data_assimilation:
  random_walk:
    interval: model
    air_temperature: {std_24h: 0.3}
    dew_point: {std_24h: 0}
    precipitation: {std_24h: 0.05, centering: mean}
    shortwave: {std_24h: 0}
""",
    )
    if not with_legacy_block:
        config = config.replace("  rejuvenation:\n    seed: 13\n", "")
    path.write_text(config)
    assert load_project_configuration(project_dir).project["data_assimilation"]["random_walk"]["interval"] == "model"

    path.write_text(config.replace(", centering: mean", ""))
    with pytest.raises(ProjectValidationError, match=r"random_walk.precipitation.centering"):
        load_project_configuration(project_dir)

    path.write_text(config)
    setup.write_text(setup.read_text().replace("3H", "0h"))
    with pytest.raises(ProjectValidationError, match="timestep must be positive"):
        load_project_configuration(project_dir)


def test_pf_accepts_stationary_forcing_without_rejuvenation(tmp_path: Path) -> None:
    project = _write_valid_project(tmp_path)
    path = project / "winter.yml"
    path.write_text(path.read_text().replace(
        "  rejuvenation:\n    seed: 13", "  forcing_persistence:\n    precipitation: {decorrelation_hours: 36}"
        "\n    shortwave: fixed",
    ))
    da = load_project_configuration(project).project["data_assimilation"]
    assert da["forcing_persistence"] == {"precipitation": {"decorrelation_hours": 36}, "shortwave": "fixed"}


@pytest.mark.parametrize(("extra", "message"), [
    ("  random_walk: {}", "incompatible with random_walk"),
    ("  method: particle_batch_smoother\n  particle_batch_smoother: {forcing_persistence: {}}", "once"),
    ("  forcing_region_id: ''", "forcing_region_id"),
])
def test_stationary_forcing_rejects_conflicting_options(tmp_path: Path, extra: str, message: str) -> None:
    project = _write_valid_project(tmp_path)
    path = project / "winter.yml"
    path.write_text(path.read_text().replace(
        "  prior_forcing:", f"  forcing_persistence: {{}}\n{extra}\n  prior_forcing:",
    ))
    with pytest.raises(ProjectValidationError, match=message):
        load_project_configuration(project)


@pytest.mark.parametrize("value", ["false", "{decorrelation_hours: -1}", "{decorrelation_hours: .nan}"])
def test_pf_rejects_invalid_stationary_forcing_duration(tmp_path: Path, value: str) -> None:
    project = _write_valid_project(tmp_path)
    path = project / "winter.yml"
    path.write_text(path.read_text().replace(
        "  prior_forcing:", f"  forcing_persistence:\n    dew_point: {value}\n  prior_forcing:",
    ))
    with pytest.raises(ProjectValidationError, match=r"forcing_persistence.dew_point"):
        load_project_configuration(project)


def test_terrain_filter_accepts_scf_and_rejects_wet_snow_line(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    text = path.read_text().replace(
        "data_assimilation:",
        "data_assimilation:\n  spatial_mode: semi_distributed"
        "\n  terrain_units: {elevation_band_m: 200, aspect_sectors: 4, slope_classes: true}",
    )
    path.write_text(text)
    assert load_project_configuration(project_dir).project["data_assimilation"]["spatial_mode"] == "semi_distributed"
    path.write_text(text.replace("variable: scf", "variable: wet_snow_line"))
    with pytest.raises(ProjectValidationError, match="wet_snow_line is unsupported in semi_distributed mode"):
        load_project_configuration(project_dir)


def test_single_domain_configuration_allows_runner_managed_meteo_dir(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    setup_yaml = project_dir.parent.parent / "alpine.yml"
    setup_yaml.write_text(
        setup_yaml.read_text(encoding="utf-8").replace("  meteo:\n    dir: meteo\n", "  meteo: {}\n"),
        encoding="utf-8",
    )

    config = load_project_configuration(project_dir)

    assert config.setup_dir == project_dir.parent.parent.resolve()


def test_subdomain_configuration_allows_preparation_owned_summary(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    project_yaml = project_dir / "winter.yml"
    project_yaml.write_text(
        project_yaml.read_text(encoding="utf-8")
        .replace("run_mode: single", "run_mode: subdomain")
        .replace("    summary_csv: obs/summaries/winter/scf_summary.csv\n", ""),
        encoding="utf-8",
    )

    config = load_project_configuration(project_dir)

    assert config.project["run_mode"] == "subdomain"


def test_shipped_rofental_project_configuration_matches_strict_schema() -> None:
    project_dir = (
        REPO_ROOT
        / "examples"
        / "rofental"
        / "projects"
        / "project_2022_2023"
    )

    config = load_project_configuration(project_dir)

    assert config.project_dir == project_dir.resolve()


def test_configuration_rejects_compact_grid_sources_missing_from_model_outputs(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    setup_yaml = project_dir.parent.parent / "alpine.yml"
    setup_yaml.write_text(
        setup_yaml.read_text(encoding="utf-8")
        + "  variables:\n"
        + "    - var: snow.depth\n"
        + "      name: snowdepth_daily\n",
        encoding="utf-8",
    )
    project_yaml = project_dir / "winter.yml"
    project_yaml.write_text(
        project_yaml.read_text(encoding="utf-8").replace(
            "    grids:\n      format: netcdf\n",
            "    grids:\n"
            "      format: netcdf\n"
            "      variables:\n"
            "        - var: snowdepth_daily\n"
            "          metrics: [open_loop, ens_mean]\n"
            "        - var: swe_daily\n"
            "          metrics: [open_loop, ens_mean]\n"
            "        - var: liquid_water_content\n"
            "          metrics: [ens_mean]\n",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ProjectValidationError) as exc_info:
        load_project_configuration(project_dir)

    message = str(exc_info.value)
    assert "project.data_assimilation.output.grids.variables" in message
    assert "setup.output_data.grids.variables" in message
    assert "swe_daily" in message
    assert "liquid_water_content" in message


def test_configuration_rejects_unknown_compact_grid_metrics(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    setup_yaml = project_dir.parent.parent / "alpine.yml"
    setup_yaml.write_text(
        setup_yaml.read_text(encoding="utf-8")
        + "  variables:\n"
        + "    - var: snow.depth\n"
        + "      name: snowdepth_daily\n",
        encoding="utf-8",
    )
    project_yaml = project_dir / "winter.yml"
    project_yaml.write_text(
        project_yaml.read_text(encoding="utf-8").replace(
            "    grids:\n      format: netcdf\n",
            "    grids:\n"
            "      format: netcdf\n"
            "      variables:\n"
            "        - var: snowdepth_daily\n"
            "          metrics: [ens_mean, mystery_metric]\n",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ProjectValidationError, match="mystery_metric"):
        load_project_configuration(project_dir)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("run_mode: single", "run_mode: single\nlegacy_mode: true", "Unknown configuration key"),
        ("run_mode: single", "run_mode: legacy", "project.run_mode"),
        ("dir: obs/snowcover", "dir: ../../outside", "escapes the setup directory"),
        ("format: geotiff", "format: ascii", "project.obs.snowcover.format"),
        ("format: netcdf", "format: memory", "setup.output_data.grids.format"),
        (
            "state_pattern: model_state.pickle.gz",
            "state_pattern: model_state.pickle.gz\n    cleanup_after_setup: false",
            "cleanup_after_setup",
        ),
        ("variable: scf", "variable: wet_snow_fraction", "removed alias"),
        ("data_assimilation:", "data_assimilation:\n  spatial_mode: invalid", "spatial_mode"),
        ("data_assimilation:", "data_assimilation:\n  spatial_mode: semi_distributed", "requires data_assimilation.terrain_units"),
    ],
)
def test_load_project_configuration_rejects_invalid_contract(
    tmp_path: Path,
    old: str,
    new: str,
    message: str,
) -> None:
    project_dir = _write_valid_project(tmp_path)
    target = project_dir / "winter.yml"
    if old == "format: netcdf" and new == "format: memory":
        target = project_dir.parent.parent / "alpine.yml"
    target.write_text(target.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")

    with pytest.raises(ProjectValidationError, match=message):
        load_project_configuration(project_dir)


def test_load_project_configuration_rejects_duplicate_event_dates(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "    - date: '2023-04-26'\n      variable: station_hs\n      product: STATION\n",
        encoding="utf-8",
    )

    with pytest.raises(ProjectValidationError, match="Duplicate assimilation event date"):
        load_project_configuration(project_dir)


def test_subdomain_event_filter_requires_external_final_selection(tmp_path: Path) -> None:
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "data_assimilation:\n",
            "data_assimilation:\n  subdomain_event_filter:\n    enabled: true\n",
            1,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ProjectValidationError, match="Finalize every project or leaf schedule"):
        load_project_configuration(project_dir)


def test_station_transfer_configured_project_and_station_operator_share_contract(tmp_path: Path) -> None:
    from openamundsen_da.util.station_da import load_station_assimilation_config

    project_dir = _write_valid_project(tmp_path)
    project_path = project_dir / "winter.yml"
    setup_dir = project_dir.parent.parent
    setup_path = setup_dir / "alpine.yml"
    content = (
        project_path.read_text()
        .replace("variable: scf", "variable: station_hs")
        .replace(
            "data_assimilation:\n",
            """data_assimilation:
  spatial_mode: semi_distributed
  terrain_units: {elevation_band_m: 200, aspect_sectors: 4, slope_classes: true}
  station:
    default_station_uncertainty_pct: 25
    min_station_uncertainty_pct: 10
    single_station_factor: 2
    transfer:
      selection: local_first
      min_abs_correlation: 0.3
      localization_radius_km: 8
      max_stations: 2
      ess_target_ratio: 0.6
      taper: {full_strength_abs_correlation: 0.65, max_error_sd_multiplier: 8}
""",
        )
    )
    project_path.write_text(content)
    with pytest.raises(ProjectValidationError, match="snowdepth_instantaneous"):
        load_project_configuration(project_dir)
    setup_path.write_text(
        setup_path.read_text() + "    variables: [{var: snow.depth, name: snowdepth_instantaneous}]\n"
    )
    load_project_configuration(project_dir)
    transfer = load_station_assimilation_config(setup_dir, project_dir).transfer
    assert transfer.selection == "local_first"
    assert (transfer.min_abs_correlation, transfer.localization_radius_km, transfer.max_stations) == (0.3, 8, 2)
    assert transfer.ess_target_ratio == 0.6
    assert (transfer.taper.full_strength_abs_correlation, transfer.taper.max_error_sd_multiplier) == (0.65, 8)
    project_path.write_text(content.replace("spatial_mode: semi_distributed", "spatial_mode: domain_wide"))
    with pytest.raises(ProjectValidationError, match="requires data_assimilation.spatial_mode: semi_distributed"):
        load_project_configuration(project_dir)


@pytest.mark.parametrize(
    "override, key",
    [
        ({"selection": "local"}, "selection"),
        ({"min_abs_correlation": None}, "min_abs_correlation"),
        ({"min_abs_correlation": 1}, "min_abs_correlation"),
        ({"min_abs_correlation": float("nan")}, "min_abs_correlation"),
        ({"ess_target_ratio": 0}, "ess_target_ratio"),
        ({"ess_target_ratio": True}, "ess_target_ratio"),
        ({"max_stations": 1.5}, "max_stations"),
        ({"max_stations": 0}, "max_stations"),
        ({"localization_radius_km": float("inf")}, "localization_radius_km"),
        ({"localization_radius_km": -1}, "localization_radius_km"),
        ({"ess_threshold_ratio": 0.6}, "Unknown configuration key"),
        ({"taper": {}}, "full_strength_abs_correlation"),
        ({"taper": {"full_strength_abs_correlation": 0.3}}, "must exceed"),
        ({"taper": {"full_strength_abs_correlation": 1, "max_error_sd_multiplier": 0.5}}, "max_error_sd_multiplier"),
    ],
)
def test_station_transfer_rejects_invalid_controls(override: dict, key: str) -> None:
    from openamundsen_da.util.station_transfer_config import station_transfer_config

    section = {"selection": "background_correlation", "min_abs_correlation": 0.3, **override}
    with pytest.raises(ValueError, match=key):
        station_transfer_config({"spatial_mode": "semi_distributed", "station": {"transfer": section}})


@pytest.mark.parametrize(("verification", "message"), [
    ("{unexpected: []}", "unexpected"),
    ("{snow_presence_probability: {dates: []}}", "dates"),
    ("{snow_presence_probability: {}}", "must be a list"),
    ("{snow_presence_probability: {times: ['2023-04-26']}}", "timezone"),
])
def test_optical_verification_rejects_malformed_requests(tmp_path, verification, message):
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(path.read_text().replace("  output:", f"  output:\n    verification: {verification}"))
    with pytest.raises(ProjectValidationError, match=message):
        load_project_configuration(project_dir)


def test_optical_verification_validates_depth_operator_and_source(tmp_path):
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(path.read_text().replace(
        "  output:",
        "  h_of_x: {method: depth_threshold, variable: hs, params: {h0: 0.03}}\n"
        "  output:\n    verification:\n      snow_presence_probability:\n"
        "        times: ['2023-04-26T10:05:59.024Z']",
    ))
    setup = project_dir.parent.parent / "alpine.yml"
    base = "timezone: 1\ntimestep: 3h\n" + setup.read_text()
    setup.write_text(base)
    with pytest.raises(ProjectValidationError, match="instantaneous"):
        load_project_configuration(project_dir)
    setup.write_text(base.replace("    format: netcdf", "    format: netcdf\n    variables:\n"
                                  "      - {name: snowdepth_instantaneous, var: snow.depth}"))
    assert load_project_configuration(project_dir).project_dir == project_dir
    path.write_text(path.read_text().replace("method: depth_threshold", "method: logistic"))
    with pytest.raises(ProjectValidationError, match="depth_threshold"):
        load_project_configuration(project_dir)


def test_wet_verification_requires_wet_operator_and_instantaneous_liquid_water(tmp_path):
    project_dir = _write_valid_project(tmp_path)
    path = project_dir / "winter.yml"
    path.write_text(path.read_text().replace(
        "  output:",
        "  output:\n    verification:\n      wet_snow_probability:\n"
        "        times: ['2023-04-26T10:05:59.024Z']",
    ))
    setup = project_dir.parent.parent / "alpine.yml"
    setup.write_text("timezone: 1\ntimestep: 3h\n" + setup.read_text().replace(
        "    format: netcdf", "    format: netcdf\n    variables:\n"
        "      - {name: snowdepth_instantaneous, var: snow.depth}"))
    with pytest.raises(ProjectValidationError, match="data_assimilation.wet_snow"):
        load_project_configuration(project_dir)
    path.write_text(path.read_text().replace("  output:", "  wet_snow: {classification_threshold_percent: 0.4}\n  output:"))
    with pytest.raises(ProjectValidationError, match="liquid_water_content_instantaneous"):
        load_project_configuration(project_dir)
    setup.write_text(setup.read_text() + "      - {name: liquid_water_content_instantaneous, var: snow.liquid_water_content}\n")
    assert load_project_configuration(project_dir).project_dir == project_dir


@pytest.mark.parametrize("setting,message", [
    ("'true'", "must be a boolean"), ("true", "requires semi_distributed mode"),
    ("true\n  method: particle_batch_smoother", "requires the particle filter"),
    ("true\n  method: ensemble_open_loop", "requires the particle filter"),
])
def test_ensemble_diversity_configuration(tmp_path, setting, message):
    project = _write_valid_project(tmp_path)
    path = project / "winter.yml"
    path.write_text(path.read_text().replace("data_assimilation:", f"data_assimilation:\n  ensemble_diversity: {setting}"))
    with pytest.raises(ProjectValidationError, match=message):
        load_project_configuration(project)
