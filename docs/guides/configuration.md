---
layout: default
title: Configuration
parent: Documentation
nav_order: 3
---

# Configuration
{: .no_toc }

Strict setup, project and step configuration ownership for openAMUNDSEN-DA.
{: .fs-6 .fw-300 }

## Hierarchy
1. `<setup-name>.yml` - setup-wide openAMUNDSEN config.
2. `<project-name>.yml` - project-specific data assimilation config and time span.
3. `step_XX.yml` - auto-generated step windows.

Generic `setup.yml` and `project.yml` aliases are not accepted.
The setup root must contain exactly one non-legacy `.yml` file. This keeps the
configuration unambiguous when Docker mounts a named setup directory as
`/data`; the logical setup filename does not change at the mount boundary.

![Setup, project and step configuration ownership in openAMUNDSEN-DA]({{ site.baseurl }}/assets/images/diagrams/setup-project-configuration.png)

*Configuration ownership from the shared openAMUNDSEN setup through one data
assimilation project to generated step windows.*

## `<setup-name>.yml` (setup level)
Use setup YAML for stable, shared settings that apply to all projects.

Typical keys:
- `domain`, `resolution`, `timestep`, `crs`, `timezone`
- openAMUNDSEN model and output settings
- environment block (`GDAL_DATA`, `PROJ_LIB`, ...)

Example:

```yaml
domain: rofental
resolution: 100
timestep: 3H
crs: epsg:32632
timezone: 1

output_data:
  grids:
    format: netcdf
    variables:
      - var: snow.swe
        name: swe
        freq: D
      - var: snow.depth
        name: hs
        freq: D
      - var: snow.lwc
        name: lwc
        freq: D
```

Do not place `obs` or `data_assimilation` in setup YAML.

`output_data.grids.format` is required and selects the one model-grid reader.
Use `netcdf` for grid-layout NetCDF or `geotiff` for deterministic,
georeferenced daily GeoTIFFs. Mixed artifacts and NetCDF `roi_pixel` layout are
rejected.

## `<project-name>.yml` (project level)
Use project YAML for data assimilation configuration for one project.

Required top-level keys:
- `start_date`
- `end_date`
- `run_mode`
- `obs`
- `data_assimilation`

Example:

```yaml
start_date: 2022-10-01
end_date: 2023-09-30
run_mode: single

obs:
  stations:
    dir: obs/stations
  snowcover:
    dir: obs/snowcover
    format: geotiff
    product_tag: SNOWCOVER
    acquisition_manifest: obs/satellite_acquisition_times.csv
    summary_csv: obs/summaries/project_2022_2023/scf_summary.csv
    classes:
      # Example only: use the class set required by your product
      valid: [0, 1, 2, 3, 4, 5]
      cloud: [205]
      water: [210]
      nodata: [255]
  wetsnow:
    dir: obs/wetsnow
    format: geotiff
    product_tag: WETSNOW
    acquisition_manifest: obs/satellite_acquisition_times.csv
    filename_time_parser: sentinel_1
    summary_csv: obs/summaries/project_2022_2023/wet_snow_summary.csv
    classes:
      wet: [110]
      valid: [110, 125, 200, 210]
      exclude: [200, 210]

data_assimilation:
  prior_forcing:
    ensemble_size: 20
    random_seed: 42
    sigma_t: 0.5
    mu_p: 0.0
    sigma_p: 0.5
    sigma_rh: 0.0 # dew-point temperature perturbation scale
    sigma_sw: 0.0

  h_of_x:
    method: depth_threshold
    variable: hs
    params:
      h0: 0.01
      k: 80

  station:
    default_station_uncertainty_pct: 25
    min_station_uncertainty_pct: 10
    single_station_factor: 2.0

  wet_snow:
    classification_method: liquid_water_fraction # or liquid_water_amount
    classification_threshold_percent: 0.4 # used by liquid_water_fraction
    liquid_water_amount_threshold_mm: 5.0 # used by liquid_water_amount

  likelihood:
    scf:
      obs_sigma: 0.10
      use_binomial: true
      sigma_floor: 0.05
      sigma_cloud_scale: 0.10
      min_sigma: 0.03
      min_support_coverage_ratio: 0.10
    wet_snow:
      obs_sigma: 0.15
      use_binomial: false
      sigma_floor: 0.03
      sigma_cloud_scale: 0.10
      min_sigma: 0.03
      min_support_coverage_ratio: 0.10
    wet_snow_line:
      obs_sigma: 150.0
      use_binomial: false
      sigma_floor: 25.0
      min_sigma: 25.0
      min_support_coverage_ratio: 0.10
      min_model_finite_fraction: 1.0 # set 0.90 for WSLA sensitivity experiments
      min_wet_pixels_total: 50
      min_wet_bands: 1

  resampling:
    algorithm: systematic
    ess_threshold_ratio: 0.5
    seed: 43

  rejuvenation:
    sigma_t: 0.2
    sigma_p: 0.2
    sigma_rh: 0.0 # dew-point temperature perturbation scale
    sigma_sw: 0.0
    seed: 44

  restart:
    dump_state: true
    state_pattern: model_state.pickle.gz

  benchmark:
    optical_reference:
      primary_fsc_percent: 10
      sensitivity_fsc_percent: [50, 90]
      min_valid_area_percent: 75
      sensitivity_valid_area_percent: [100]
    independent_variables:
      - station_swe
    score_station_sigma_threshold: 200
    plots: true
    output_dir: results/benchmark

  output:
    retention: compact
    grids:
      format: netcdf # compact DA output is always NetCDF

  landcover_mask:
    enabled: true
    classes_to_exclude: [2, 8, 9, 10, 11, 12, 13]

  uncertainty:
    scf:
      enabled: false # enable uncertainty-aware SCF preprocessing + assimilation
      ingest:
        # Required when uncertainty is enabled:
        scf_variable: fsc
        uncertainty_variable: uncertainty
        time_variable: time
      assimilation:
        sigma_mode: formula # formula | uncertainty_layer
        aggregate_metric: unc_mean # used when sigma_mode=uncertainty_layer
      input_dir: obs/snowcover
      u_min: 10.0
      u_max: 20.0
      nodata_value: 255.0
      penalties:
        - name: forest
          source: landcover # one of: fsc | landcover | shadow
          enabled: true
          classes: [8, 9, 10, 11, 12]
          penalty: 20.0
        - name: shadow
          source: shadow
          enabled: false
          input_dir: obs/shadow
          classes: [1]
          penalty: 20.0
    wet_snow:
      enabled: false # enable uncertainty-aware wet-snow preprocessing + assimilation
      ingest:
        # Required when uncertainty is enabled:
        wet_snow_variable: wet_snow
        uncertainty_variable: uncertainty
        time_variable: time
      assimilation:
        sigma_mode: formula # formula | uncertainty_layer
        aggregate_metric: unc_mean # used when sigma_mode=uncertainty_layer
      input_dir: obs/wetsnow
      base_uncertainty: 15.0
      nodata_value: 255.0
      penalties:
        - name: forest
          source: landcover # one of: wet_snow | landcover | shadow
          enabled: true
          classes: [8, 9, 10, 11, 12]
          penalty: 20.0
        - name: shadow
          source: shadow
          enabled: false
          input_dir: obs/shadow
          classes: [1]
          penalty: 20.0

  assimilation_events:
    - date: 2023-03-17
      # Optional when one scene exists on the date; required to disambiguate several scenes.
      observation_time: 2023-03-17T10:21:00Z
      variable: scf
      product: SNOWCOVER
    - date: 2023-03-24
      variable: station_hs
    - date: 2023-04-03
      variable: wet_snow
      product: S1
    - date: 2023-04-21
      variable: station_swe
```

Notes:
- `assimilation_events` defines which dates and variables are assimilated. Use an inline event list or a project-relative path to a reviewed YAML or CSV schedule. See the [Observation Planner guide]({{ site.baseurl }}{% link guides/observation-planner.md %}).
- `observation_time` is an optional full timezone-aware ISO-8601 selector.
  Date-only selection is valid when exactly one scene exists. Several scenes on
  one date require `observation_time`; the first row is never selected implicitly.
- Station observation assimilation uses `variable: station_hs` or `variable: station_swe` and does not require a product tag.
- Station observations live in `obs/stations/<station_id>.csv`; station DA metadata live in `obs/stations/stations_da_metadata.csv`.
- A station event runs at the event date combined with the active step's start
  time. The nearest same-ID, `use_for_da` observation must lie within half the
  setup timestep. Naive timestamps use the setup timezone. Exactly two
  equidistant values that symmetrically bracket the model time are averaged
  when they are no more than 24 hours apart; other ties and values farther away
  fail. The corresponding model point must exist exactly at the model-clock
  timestamp.
- `assimilation_events` is the final event selection. Discovery, quality
  filtering and date substitution must happen before project execution. The
  removed `subdomain_event_filter` key is rejected instead of mutating a project.
- Active DA and benchmark station IDs must resolve case-insensitively to both a same-ID observation CSV and a configured model output point. Explicit points are checked directly; default meteo points are resolved against the setup ROI.
- `data_assimilation.station` defines project-level percentage defaults and single-station inflation for ROI-based station assimilation.
- Station absolute sigma floors are configured per station in `stations_da_metadata.csv` via `hs_sigma_abs_min` and `swe_sigma_abs_min`.
- See [Station Assimilation]({{ site.baseurl }}{% link guides/station-assimilation.md %}) for the method logic, effective sigma definition, single-station handling, and diagnostics.
- Observation class mappings and product tags are configured under project YAML `obs.*`.
- `data_assimilation.benchmark` does not enable or disable benchmarking; the sequential PF pipeline always runs it. This block extends the benchmark scope and controls benchmark output location and plot writing. The benchmark presentation itself is fixed and lean: one assimilation-date skill plot plus two compact summary tables.
- `independent_variables` may currently list only the DA-supported families: `scf`, WSF (`wet_snow`), WSLA (`wet_snow_line`), `station_hs`, `station_swe`.
- `benchmark.optical_reference` enables a binary satellite reference for evaluating optical snow-cover updates. The two primary settings are required. The optional sensitivity lists add alternatives, in percent. Every combination is evaluated from the same model output. Each cell's FSC is the overlap-area-weighted mean over its valid observed area. Valid coverage is that area divided by the eligible model cell's area. A cell meeting the minimum coverage is classified as snow when its FSC reaches the configured threshold. Clouds, missing observations and fixed spatial exclusions contribute no observed snow or snow-free area.
- In the Rofental example, the generated optical update map uses 10% FSC on cells with at least 75% valid area. The sensitivity table also evaluates 50% and 90% FSC and a fully observed footprint. The modeled event is defined separately by the project's snow-depth threshold (3 cm in Rofental). On identical valid cells, the raw Brier score averages the squared difference between each model probability and the binary satellite class. Smaller values indicate closer agreement with the assimilated scene. The fractional SCF observation continues to drive the assimilation likelihood. [Aalstad et al., §§2.3.7 and 3.3](https://doi.org/10.1016/j.rse.2019.111618) · [Rottler et al., §3.2 and Figs. 8–9](https://doi.org/10.1002/hyp.15279)
- `score_station_sigma_threshold` optionally excludes high-uncertainty station rows from CRPS, both references for CRPSS, RMSE and NER. Mean error and sigma-aware `zSkill` use all available station cases. The threshold is compared against the resolved station uncertainty percent from `obs/stations/stations_da_metadata.csv`.
- For the sequential PF, `prior_forcing.random_seed` and `resampling.seed` are required non-negative
  seeds. The default forcing refresh also requires `rejuvenation.seed`. With
  `random_walk` or `forcing_persistence`, the prior seed drives both initialization and temporal
  innovations. The legacy `rejuvenation` block may be omitted. Random draws
  are reproducible across worker schedules and member orderings.
- Each fractional observable used by `assimilation_events` requires its own
  complete `data_assimilation.likelihood.<observable>` mapping. The values shown
  above are the full contracts; missing, unknown, nonfinite or out-of-range
  likelihood settings are errors and are never replaced by defaults.
- `prior_forcing.sigma_rh` samples an additive dew-point temperature perturbation. When station CSVs contain both `temp` and `rel_hum`, the forcing helper converts temperature and relative humidity to dew point, applies the sampled dew-point offset, caps dew point at the perturbed air temperature and recalculates `rel_hum` in `[0, 100]`. Temperature perturbations also update `rel_hum` through this dew-point transform when both columns are available.
- `prior_forcing.sigma_sw` adds a multiplicative `sw_in` perturbation using a positive factor; it is applied only for positive daytime shortwave values, so nighttime `sw_in` remains unchanged.
- In the default domain-wide mode, rejuvenation draws new forcing corrections
  at event boundaries and applies them to the setup station inputs. Omitted
  distribution parameters come from `prior_forcing`, including `mu_p`.
  See [Forcing random walks](#forcing-random-walks) for continuous propagation
  of inherited forcing corrections.
- For a station update, the benchmark identifies a reading by variable, station and observation time. An accepted likelihood contribution gives `assimilation_fit`; a deliberately reserved reading from the reviewed planner schedule gives `withheld`. Another valid reading excluded from the update gives `unused`. A modeled value at a withheld station can still change through transfer from another station.
- Enabling a station for benchmarking alone does not reserve its observations. If an older run lacks enough evidence to identify a contributing reading, its update role is `unknown`. Outside update dates, the existing `semi_independent` and `independent` streams still describe the timing of same-variable and related station updates; an explicit reservation retains the `withheld` role.
- Land-cover mask uses `grids/lc_<domain>_<resolution>.asc` from setup-level paths and data assimilation mask classes from project YAML.
- For SCF uncertainty:
  - `enabled: true` activates strict uncertainty checks (fail-fast on missing/invalid config or layers).
  - `sigma_mode: uncertainty_layer` uses `aggregate_metric / 100` (for example `unc_mean`) with `min_sigma` floor.
  - The aggregate is an effective, uncalibrated comparison-error sigma. The
    uncertainty layer must cover every valid observation pixel; missing,
    nonfinite, out-of-range or incomplete coverage is an error with no fixed
    sigma substitution.
  - NetCDF uses configured in-file variables; GeoTIFF requires `<stem>_uncertainty.tif`.
- Cloud pixels should be handled as data gaps (masked), not as uncertainty-penalty pixels.
- Wet-snow uncertainty uses the same pattern (`ingest` + `assimilation`) and the same file-type behavior.
- Uncertainty preprocessing keys:
  - `input_dir`, `u_min`, `u_max`, `base_uncertainty`, `nodata_value`, and `penalties[]` are used by `openamundsen-da observations snow-cover` and `openamundsen-da observations wet-snow`.
  - `penalties[].input_dir` is required only for `source: shadow`.
- `output.retention: compact` writes the configured grid summaries, compressed
  all-member point and consumed-forcing time series and satellite-event map
  support. Fresh runs route disposable member CSVs, grids, restart checkpoints
  and forcing plots through one generation-owned runtime tree. After
  benchmarking and rendering validate, that tree is quarantined and physically
  removed through retention-ledger schema v6 without a per-file raw inventory.
  Older member-local projects retain their schema-v5 batch cleanup path.
- `output.retention: full` preserves member forcing, points, grids and restart
  artifacts for reanalysis. `run_mode: subdomain` defaults to `full` when the
  key is omitted; single-domain projects default to `compact`.
- Retention values other than `compact` and `full` are configuration errors;
  they are never replaced silently.
- Perturbed forcing for every member covers only the exact inclusive
  `start_date` to `end_date` window in its consuming step YAML.
- Before admitting a step, the project filesystem must be below the fixed 80%
  soft limit and its remaining conservative plan plus the fixed 5% operational
  reserve must remain below 90%. Full planning occurs before execution and at
  lifecycle transitions. Ordinary step boundaries use durable producer
  accounting plus one filesystem usage check. A low-disk stop is recorded as
  resumable and never implies overwrite.
- Subdomain mode reserves accumulated forcing, point, raw-grid, compact-output
  (including satellite map support) and one retained restart-checkpoint growth
  for every unfinished leaf. It adds
  a second rolling checkpoint for the largest leaves allowed by outer
  concurrency and one full atomic parent-merge temporary. The reservation is
  reconciled from measured artifacts at every leaf-wave boundary; all selected
  projects must share the parent filesystem. This coordinator prevents leaves
  from exceeding the conservative reservation, but the deliberately broad
  first-run envelope can still refuse a workload that might fit in practice.
- First-run bounds use every configured grid variable and output timestamp,
  exact selected source rows and bytes in each forcing file, 8 bytes per grid
  cell/value, 4096 bytes per restart cell/member and the current 40 default
  point variables with conservative soil/snow layer expansion. Explicit
  variables and layers add to that bound. Atomic overwrite reserves the full
  point, forcing, grid and map-support replacement temporary. Observed point,
  grid and state artifacts can only refit these rates upward.
  The fixed 5% operational reserve remains separate from predicted model growth.
- Checks occur between steps and finalization stages; this increment does not
  terminate active openAMUNDSEN members mid-propagation.
- Compact point, forcing and grid cleanup occurs after successful project-level
  compaction, benchmarking and rendering. Predecessor restart checkpoints are
  removed incrementally between steps and deducted from the generation's
  producer accounting.
- Overlapping step-boundary timestamps in compact point and forcing NetCDFs use
  the same numeric mean as the raw-series plot and benchmark readers. Cleanup
  compares retained values, not only dimensions and identities, with the raw
  sources. Leaf `da_output_grids.nc` summaries remain available for rerendering
  leaf snow-depth and SWE maps after raw member-grid cleanup.
- Restart cleanup requires readable successor checkpoints for the open loop and
  exactly `member_001` through the configured ensemble size. A dump failure is
  fatal whenever another step follows. Grid and
  map-support cleanup also validates configured metric completeness, geometry,
  ROI/domain constraints and source values before deleting raw member grids.
- Compact and checkpoint temporaries are scientifically validated, flushed and
  atomically promoted before ledger-backed deletion. Schema v6 binds the whole
  contained runtime generation to byte-identical retained consumers and actual
  producer member manifests before same-filesystem quarantine; the legacy v5
  path retains its per-batch dependency and resumed-unlink checks.
- This boundary-based increment may conservatively refuse a full 100 m Euregio
  ES50 run on 3.6 TB. Immediate per-leaf finalization/cleanup and measured
  prepared-setup capacity validation remain required before claiming that
  production acceptance.
- `output.grids.variables[*]` controls both which compact grid variables are exported and which metrics are written for each variable. If this block is omitted, all grid variables and metrics are written for backward compatibility.
- Every explicit `output.grids.variables[*].var` or `name` must match a
  `setup.output_data.grids.variables[*].name`. This is validated before model
  propagation. Maintained snow setups request `snow.depth` as
  `snowdepth_daily` and `snow.swe` as `swe_daily` so both standard products are
  available to the compact exporter.
- Explicit compact output contracts are strict: every open-loop and member
  NetCDF must contain every requested source variable, and the completed
  `da_output_grids.nc` must contain every requested metric-variable pair.
  Validation reports all missing names together instead of writing a partial
  scientific result. Projects without an explicit compact-variable list keep
  the legacy all-available-output behavior.
- Compact DA summary NetCDFs use internal compressed storage encodings: snow depth at 0.001 m resolution and SWE/liquid-water content at integer millimeter resolution. This is not a YAML setting; CF-aware readers decode the variables back to physical values.
- Generated DA-event maps need `analysis_mean` and `analysis_increment` for `snowdepth_daily`, because their snow-depth response panels show the event-weighted posterior and posterior-minus-prior increment.
- `results/grids/da_output_grids.nc` is aggregated over all project steps (full project timeline).
- Compact projects additionally retain
  `results/points/ensemble_points.nc`,
  `results/forcing/ensemble_forcing.nc` and, when satellite observations are
  configured, `results/grids/da_map_support.nc`. These NetCDF files preserve
  open-loop and every ensemble member on explicit time/member/point or
  time/member/station dimensions and are readable with CF-aware tools such as
  xarray, netCDF4, R `ncdf4` and R `stars`.
- In `da_output_grids.nc`, `increment_<var>` is the open-loop departure: `ens_mean_<var> - open_loop_<var>`.
- Event analysis fields `analysis_mean_<var>` and `analysis_increment_<var>` are written where assimilation weights are available; `analysis_increment_<var>` is `analysis_mean_<var> - ens_mean_<var>`.
- Satellite operators require instantaneous `snowdepth_instantaneous`,
  `swe_instantaneous` and `liquid_water_content_instantaneous` model outputs.
  Observation time is matched to the unique nearest model timestep within half
  a timestep; ties and larger offsets are rejected.

### Snow-presence probabilities at verification times

A project can retain a snow-presence probability grid at a verification
time even when it assimilates no optical observation that day. For example,
these are three Sentinel-2 acquisitions reserved for evaluation in Rofental:

```yaml
data_assimilation:
  output:
    verification:
      snow_presence_probability:
        times:
          - '2023-04-18T10:05:59.024Z'
          - '2023-05-03T10:10:21.024Z'
          - '2023-06-25T10:16:01.025Z'
```

Supply the acquisition times with their UTC offsets. The framework matches
each request to the nearest model timestep. Requests that match the same
timestep share a grid. Omitting the option disables this output.

The probability in each cell is the sum of the weights of members whose
instantaneous snow depth exceeds the project's SCF depth threshold. The
particle filter uses the weights entering the propagation window containing
the model time. The particle batch smoother uses the final weights of the
smoothing window to reconstruct that date. The ensemble open loop assigns
equal weight to each member. For semi-distributed assimilation, the cell
uses the weights of its terrain unit.
The output uses model-eligible cells. Apply the satellite's valid footprint
when scoring the saved field. Verification times do not schedule DA updates.

The NetCDF files under `results/verification/snow_presence_probability/`
are retained in full and compact runs. The acquisition and model times allow
the same grid to be paired with different classifications of an optical scene.

### Wet-snow probabilities at verification times

Set `data_assimilation.output.verification.wet_snow_probability.times` to the
UTC acquisition times of the reserved radar scenes. This list is independent
of the optical verification times. Each member classifies wet snow using the
project’s wet-snow operator. Each output cell contains the sum of the weights
of members classified as wet. As for snow presence, the PF uses window-entry
weights, the PBS uses final smoothing-window weights and the ensemble open
loop uses uniform weights. Outputs are stored under
`results/verification/wet_snow_probability/`.

### Open-loop ensemble

Use `data_assimilation.method: ensemble_open_loop` in a separate single-domain
project to propagate an ensemble without assimilation. Each member starts
from the same initialization as its counterpart in the PF, receives its own
forcing perturbations and retains weight `1/N` for the whole project. Omit
the assimilation schedule, resampling and rejuvenation settings. The standard
`prepare` and `run` commands produce one propagation window. See the
[Rofental example](../../examples/rofental/projects/ensemble_open_loop.yml).

To assess the cumulative effect of assimilation, match the project period,
initial state, meteorological inputs, ensemble size, seed and forcing settings.
For a PF with stationary AR(1) forcing, copy the same project-level
`forcing_persistence` settings into the ensemble reference.
Observation schedules can share this reference when the forcing law evolves
on a clock independent of updates. A change to that law or to its settings
requires a new reference. Compare the station-file hashes recorded in each
project's `steps/step_00_init/assim/prior_forcing_manifest.json` before
reusing a reference. The legacy PF redraws corrections at update
boundaries and requires separate treatment for such a comparison.

The framework stages the station records needed to aggregate the first model
timestep at cold starts and restarts. For example, a three-hour step ending at
00:00 needs the hourly records at 22:00, 23:00 and 00:00. Corrected inputs can
change results at and after a restart. To continue an interrupted project
staged by an older version, prepare and run a fresh copy from its source
configuration. Completed results retain their original provenance.

The ensemble mean and spread are available in `results/grids/da_output_grids.nc`.
The `open_loop_<var>` field in that file is the separate deterministic control.
The optional verification grids use the fraction of ensemble members above
the configured depth threshold at each cell. Specify the same verification
times and model threshold in both projects. A reference can run without
observations. To score independent station series during the run, set
`obs.stations.dir` and `benchmark.independent_variables`. Use the same station
metadata, default and minimum uncertainty percentages as the paired project.
The PF's single-station likelihood adjustment does not enter these scores.

### Particle batch smoothing

Set `data_assimilation.method: particle_batch_smoother` in a `run_mode: single`
project for retrospective snow reanalysis. The default method is `particle_filter`. A smoother member runs
through the entire window with its own snow and forcing history. At the end,
the smoother sums that member's Gaussian log likelihoods from accepted
observation dates, assuming conditionally independent observation errors
across dates. It normalizes the resulting weights across members and applies
the same final weights to every date, including dates before the observations.
This is the basic particle batch smoother of [Margulis et al. (2015), Eq. 13](https://doi.org/10.1175/JHM-D-14-0177.1).

```yaml
data_assimilation:
  method: particle_batch_smoother
  spatial_mode: domain_wide
  particle_batch_smoother:
    water_year_start: {month: 10, day: 1}
    snow_at_boundary: carry
  forcing_persistence:
    air_temperature: fixed
    precipitation: {decorrelation_hours: 24}
```

By default one window spans the project. Set `water_year_start` to split a
continuous project at midnight on a recurring month and day. Project bounds
truncate the first and last windows. Each window starts with equal weights
and a fresh set of forcing corrections. Each member keeps its own physical
state at a boundary. Set `snow_at_boundary: reset` to initialize its snow
category to the model's snow-free values while preserving its soil state.
The first window uses the normal model initialization.

Forcing persistence can be set for `air_temperature`, `precipitation`,
`dew_point` and `shortwave`. Unspecified variables use one fixed draw per
member and window. With `decorrelation_hours`, the Gaussian offset or log
multiplier follows a stationary first-order autoregressive process with
correlation exp(−Δt/τ) at the model timestep. The prior spread and mean
parameters keep their original interpretation. The first window shares its
initial perturbation draws with a PF project using the same prior and seed.
Matching seeds across separate projects pairs their initial draws even when
their start dates differ. Use distinct seeds for independent replicates.
Subsequent windows use their start date to key the new draw. Remove PF resampling,
rejuvenation and random-walk settings when switching to the smoother.

In `domain_wide` each date contributes one likelihood per member. In
`semi_distributed`, configure `terrain_units`. Each unit uses its own final
weights for the cell trajectories it contains. Each station informs its
host unit. A unit with zero accepted dates keeps its equal-weight ensemble.
The usual satellite footprints, station observations and uncertainties apply.
Schedule a single observation variable per date. Aspect-wide wet snow line
altitude is supported in domain-wide mode.

Use the normal `prepare`, `run` and `render` commands. Configure daily,
unaggregated `snow.swe` and `snow.depth` grids named `swe_daily` and
`snowdepth_daily`. The smoother retains the complete member trajectories
(`output.retention: full`, the PBS default). `results/pbs/windows.json`
indexes the windows. Member manifests record the original grid and point file
hashes, which are checked when the run is reused. Within each window:

| File | Contents |
| --- | --- |
| `evidence.csv` | Dated observation likelihoods and acceptance status per member and spatial support |
| `weights.csv` | Terminal weights, accepted-date counts and effective sample size |
| `daily_grids.nc` | Daily prior and posterior means and 5th–95th percentiles for cell SWE and snow depth |
| `daily_summaries.csv` | Station and spatial-support summaries, computed from member trajectories |
| `station_observations.csv` | Station measurements used in the figures and their assimilation or evaluation role |
| `catchment_swe.csv` | Catchment-mean SWE in mm and corresponding snow water storage in m³ |
| `plots/summary.pdf` | Window figures including weight concentration and snow time series |

Terrain-unit percentiles summarize the ensemble of unit averages. Catchment
storage integrates local posterior means over the fixed active catchment area,
including snow-free cells. In domain-wide mode the common weights also define a
catchment uncertainty range. In terrain-unit mode the joint distribution across
units is unspecified, so the catchment figure shows a posterior mean.
For a station update, `obs_source_times` in the step station diagnostics identifies
the measurement timestamps used for interpolation.
The `smoother_manifest_path` field of the run result points to the window index.

### Stationary forcing perturbations

Both the particle filter and particle batch smoother accept the same project setting:

```yaml
data_assimilation:
  forcing_persistence:
    air_temperature: {decorrelation_hours: 48}
    precipitation: {decorrelation_hours: 24}
```

These timescales are examples. Each variable accepts a positive finite decorrelation
time in hours or `fixed`. Omitted variables keep their initial or inherited correction.
At each model timestep the correlation is exp(−Δt/τ). After one decorrelation time,
about 37% of the previous departure from the mean remains in expectation.
The stationary means and spreads come from `prior_forcing`, in kelvins for
temperature offsets and in natural-log units for positive multipliers. This
models temporal persistence of weather errors. Snow depth and SWE evolve
according to the snow model. Comparable snow PF applications estimated
persistence from forcing residuals or evaluated it using open-loop spread and
skill. [Magnusson et al., Eqs. 12–13](https://doi.org/10.1002/2016WR019092)
and [Cluzet et al., Sect. 2.2.2](https://doi.org/10.5194/tc-16-1281-2022).

At PF resampling, children inherit their parent's terminal forcing and snow state
per domain or terrain unit. From the next timestep each child receives its own
innovations, shared across its terrain units. With identity ancestry the member
continues on its existing trajectory. The PBS starts a fresh trajectory for each
smoothing window. Projects choose one evolution law: `forcing_persistence` and
`random_walk` are mutually exclusive. The previous PBS spelling,
`particle_batch_smoother.forcing_persistence`, is also accepted. Checkpoints
store physical multipliers. Using that same representation between model steps
preserves exact PF restart continuity. Prior PBS results can differ at
floating-point roundoff for multiplicative corrections.

### Forcing random walks

Add `random_walk` under `data_assimilation` to evolve corrections within
and across assimilation windows. The following values illustrate the YAML
syntax. Choose innovation strengths for the forcing data and experiment.

```yaml
data_assimilation:
  random_walk:
    interval: model
    air_temperature: {std_24h: 0.1}
    dew_point: {std_24h: 0}
    precipitation: {std_24h: 0.03, centering: mean}
    shortwave: {std_24h: 0}
```

Specify all four variables. `prior_forcing` supplies the initial ensemble
spread. Each `std_24h` sets the standard deviation of *subsequent*
innovations accumulated in 24 hours, in kelvins for additive air-temperature
and dew-point offsets or in natural-log units for positive precipitation
and shortwave multipliers. A zero holds that variable’s inherited correction
fixed. For each nonzero multiplicative walk, choose `centering: mean` to
give the incremental multiplier an arithmetic mean of one, or
`centering: median` to give it a median of one.

Set `interval: model` for one update per model timestep, or specify a fixed
physical duration such as `6h`. Each interval starts on the project clock
anchored at initialization. Its innovation standard deviation is
`std_24h × sqrt(interval / 24h)`. A model step includes all updates due by
that timestamp. An observation changes weights and ancestry while the walk
continues on its existing clock. Children inherit each selected parent’s
terminal correction, then use their own subsequent random draws. When
resampling is skipped, each member continues its own trajectory.

The domain-wide walk applies one correction per member and variable to the
model-timestep station inputs before spatial interpolation. Semi-distributed
members start with one draw per variable for all their terrain units. Each
member’s temporal innovation is shared across its units, whose inherited
corrections can differ after local resampling. Temperature, humidity and
precipitation corrections apply on the interpolated grid. Shortwave corrections
apply to the computed radiation field before the longwave calculation.
Subdomain preparation writes the leaf’s stable ID to `forcing_region_id`
in its generated project YAML. This gives each leaf its own reproducible draws.
The open loop always uses the original forcing.

### Terrain units

Add `terrain_units` under the existing `data_assimilation` block to group
active model cells with the same terrain characteristics. The Rofental example
uses the following settings when enabled.

```yaml
data_assimilation:
  terrain_units:
    elevation_band_m: 200
    aspect_sectors: 4
    slope_classes: true
```

All three settings are required when the block is present. Set
`elevation_band_m` to a positive integer. Elevation bands start at
multiples of this width in meters and include their lower
edge. For example, 2800 m belongs to the 2800–<3000 m band. Set
`aspect_sectors` to 4 for N, E, S and W or to 8 for the eight compass
directions. Sectors are centered on their compass bearings.

With `slope_classes: true`, all aspects share one class below 10° within
each elevation band. Slopes from 10° to <30° and slopes ≥30° each retain
their aspect sector. With `slope_classes: false`, the mapping uses elevation
and aspect alone. Exactly level cells have no physical aspect and share a
pooled class within their elevation band.

To choose the slope breaks and aspect pooling for your project, replace the
boolean with a list under the same key. For example:

```yaml
    slope_classes:
      - {min_deg: 0, pool_aspects: true}
      - {min_deg: 5, pool_aspects: false}
      - {min_deg: 20, pool_aspects: true}
      - {min_deg: 35, pool_aspects: false}
```

Each lower bound is inclusive. Start at 0 and list increasing angles below
90°. The final class covers all remaining slopes. In this example, slopes
from 20° to <35° share one unit per elevation band across all aspects.
Slopes at 35° enter the directional class. Each pooled slope interval remains
a distinct class. Exactly level cells are always pooled, including when the
first class has `pool_aspects: false`.

`openamundsen-da prepare PROJECT_DIR` creates the mapping and map before the
first model run. In subdomain mode, `openamundsen-da subdomains prepare PROJECT_DIR`
classifies each leaf separately. The setup DEM must use a projected CRS with
square, north-up cells in meters. openAMUNDSEN computes slope and aspect on
the full DEM so that these values retain their terrain context at leaf edges.
Within the same domain or leaf, disconnected cells can share an ID.
All active cells take part, including those excluded
from satellite observations by land cover. The default `spatial_mode: domain_wide`
updates each domain or leaf as a whole, including when a terrain map is present.

To use terrain-unit particle weights, add `spatial_mode: semi_distributed`
beside `terrain_units`. Each member runs on the full model grid. Each terrain
unit updates its incoming particle weights and applies the configured ESS
threshold separately. After resampling, a child inherits all state layers at
each cell and the forcing corrections for its unit from the selected parent.
A unit without an accepted observation carries its weights and states forward.

For the semi-distributed particle filter, set `data_assimilation.ensemble_diversity: true`
to record snow-state spread and parent retention for each terrain unit. The default is `false`. Enable instantaneous
setup grid outputs for `snow.swe` (named `swe_instantaneous`) and `snow.depth`
(named `snowdepth_instantaneous`) at every analysis time, without temporal
aggregation. Both GeoTIFF and NetCDF are supported.
[Diagnostic tables]({{ site.baseurl }}{% link output-data.md %}#terrain-ensemble-diversity)

Schedule one of `scf`, `wet_snow`, `station_hs` or `station_swe` per date.
Wet snow line altitude (`wet_snow_line`) currently requires the domain-wide
filter. For station observations, the simulation at the station cell informs
its terrain unit using the assigned uncertainty. The single-station inflation
factor applies to domain-wide updates. For station snow depth, configure
`data_assimilation.station.transfer` to select observations separately
for each receiving unit. [Station selection and transfer]({{ site.baseurl }}{% link guides/station-assimilation.md %}#snow-depth-transfer-between-terrain-units)

Both filter modes use the valid satellite area overlapping each modeled cell
to compute observed and modeled optical or wet snow fractions. The product’s
`likelihood.<variable>.min_support_coverage_ratio` applies to the eligible
area of the domain or terrain unit after fixed exclusions. Partly observed
cells contribute proportionally. This can change domain-wide fraction
likelihoods and scores compared with the earlier nearest-neighbor mask.

With fixed forcing corrections, the first window uses one draw per member
across its units. For subsequent windows, selected temperature, precipitation and humidity corrections apply
to the interpolated grid before the model derives meteorological quantities
and partitions rain and snow. The shortwave correction acts on terrain- and
cloud-adjusted radiation before the longwave and energy-balance calculations.

[Terrain unit outputs]({{ site.baseurl }}{% link output-data.md %}#terrain-units)

## `step_XX.yml` (step level)
Generated by `openamundsen-da prepare` and not edited manually.

```yaml
start_date: 2023-03-12 00:00:00
end_date: 2023-03-16 21:00:00
results_dir: results
```

## Validation behavior
Configuration is validated when running CLI commands such as:
- `openamundsen-da observations snow-cover PROJECT_DIR`
- `openamundsen-da observations wet-snow PROJECT_DIR`
- `openamundsen-da prepare PROJECT_DIR`
- `openamundsen-da run PROJECT_DIR`

Typical early failures:
- missing project YAML data assimilation keys
- missing ROI or land-cover grid
- missing required output variables for assimilation
- invalid dates/timestep alignment

## Best Practices
- Keep setup YAML stable and shared across projects.
- Keep data assimilation experimentation and observation mappings in project YAML.
- Use one project per experiment/time span.
- Keep `assimilation_events` explicit and versioned in each project.
