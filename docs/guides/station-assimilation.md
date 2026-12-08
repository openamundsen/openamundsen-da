---
layout: default
title: Station Assimilation
parent: Advanced
nav_order: 1
---

# Station Assimilation
{: .no_toc }

ROI-based assimilation of station snow depth and SWE observations.
{: .fs-6 .fw-300 }

<details markdown="block">
  <summary>
    Table of contents
  </summary>
  {: .text-delta }
1. TOC
{:toc}
</details>

---

## Overview

openAMUNDSEN-DA supports ROI-based assimilation of in situ station snow observations:

- `station_hs` for snow depth
- `station_swe` for snow water equivalent
- each active station contributes one likelihood term,
- stations with lower uncertainty influence the weights more strongly,
- stations with higher uncertainty influence the weights more weakly,
- all active stations on one assimilation date are combined into one ROI-level member weighting.

## Supported Variables

The following assimilation-event variables are supported:

```yaml
data_assimilation:
  assimilation_events:
    - date: 2023-01-10
      variable: station_hs
    - date: 2023-03-09
      variable: station_swe
```


## Required Inputs

### Station observation CSVs

Station observations live under:

```text
obs/stations/<station_id>.csv
```

Expected columns:

- `time`
- `snow_depth`
- `swe`

Typical layout:

```text
time,snow_depth,swe
2022-10-01 00:00:00,0.10,15.1
2022-10-01 01:00:00,0.10,14.8
...
```

Notes:

- `snow_depth` is expected in `m`
- `swe` is expected in `mm`
- a station file may exist even if only one variable is later assimilated
- missing values are allowed, but the requested variable must have either a
  unique nearest finite, nonnegative value within half the model timestep or
  one accepted symmetric interpolation for the station to become active

For a station event, the assimilation timestamp is the event date at the active
step's start time. Naive timestamps are interpreted in the setup timezone.
Exactly two equidistant values that lie on opposite sides of the model time are
averaged when both are inside the half-timestep window and their timestamps are
no more than 24 hours apart. The mean is treated as an interpolated scalar at
the model time without reducing its observation uncertainty. Duplicate,
same-side or larger ties remain invalid, as does a value farther than half a
timestep away. Model point output must exist at the exact model-clock
timestamp. The matcher uses same-ID metadata rows whose `use_for_da` role is
enabled; station IDs remain strings so leading zeros are preserved.

### Station DA metadata

Station DA metadata live in:

```text
obs/stations/stations_da_metadata.csv
```

Expected columns:

- `station_id`
- `station_uncertainty_pct`
- `hs_sigma_abs_min`
- `swe_sigma_abs_min`

Optional map metadata columns:

- `id` and `name`
- `x` and `y` in the setup CRS
- `alt`
- `use_for_da` and `use_for_benchmark`

For subdomain preparation, `station_id`, `x` and `y` in this table are also a
complete station-selection contract. When the legacy
`stations_snow_depth.csv` table exists it remains authoritative; otherwise the
preparer selects same-ID observation series from these coordinates and disables
both roles for stations that lie only in the configured station buffer.

Example:

```text
station_id,station_uncertainty_pct,hs_sigma_abs_min,swe_sigma_abs_min
proviantdepot,20,0.05,15
latschbloder,80,0.20,
```

Notes:

- `station_uncertainty_pct` still falls back to the project-level default when the metadata value is empty.
- `hs_sigma_abs_min` is required for every active `station_hs` station.
- `swe_sigma_abs_min` is required for every active `station_swe` station.
- Missing required absolute sigma metadata is a hard configuration error.
- Before propagation, every station enabled for DA or benchmarking must have a
  same-ID observation CSV and openAMUNDSEN time-series output point. Matching is
  case-insensitive while the configured IDs are preserved. Stations disabled
  for both roles are exempt.
- `data_assimilation.assimilation_events` is final. openAMUNDSEN-DA validates
  its time support but does not select, substitute or remove station events.
  Generate different leaf schedules before execution when local support differs.
- Classified project-map station markers require `station_id`, `x`, `y`,
  `use_for_da` and `use_for_benchmark`. A benchmark-enabled station is drawn
  as a holdout and must not also be DA-active.

## Configuration

Project-level station DA settings live under:

```yaml
data_assimilation:
  station:
    default_station_uncertainty_pct: 25
    min_station_uncertainty_pct: 10
    single_station_factor: 2.0
```

Meaning of the keys:

- `default_station_uncertainty_pct`: fallback when `station_uncertainty_pct` is empty in metadata
- `min_station_uncertainty_pct`: lower bound to avoid overconfident station influence
- `single_station_factor`: extra sigma inflation when only one active station is available for a date

The absolute sigma floor is configured per station in `stations_da_metadata.csv`:

- `hs_sigma_abs_min` in `m` for `station_hs`
- `swe_sigma_abs_min` in `mm` for `station_swe`

## Effective Station Uncertainty

The station uncertainty used in DA is an **effective uncertainty**, not only sensor error.

It can absorb:

- instrument uncertainty
- local station quality and maintenance confidence
- exposure, slope, aspect, wind redistribution and vegetation around the station
- flat-field or sheltered-location effects
- broad point-to-ROI representativeness concerns

Interpretation:

- lower station uncertainty -> narrower likelihood -> stronger update
- higher station uncertainty -> wider likelihood -> weaker update

Because percentage-only scaling can become unrealistically strict near zero snow, the implementation always combines the relative term with the station-wise absolute sigma floor from metadata.

## Likelihood

For one assimilation date, each active station contributes a Gaussian log-likelihood term for every ensemble member.

Definitions:

- `y_s` = observed station value
- `H_m,s` = modeled point value at the same station for member `m`
- `sigma_s` = effective station sigma for station `s`

Residual:

```text
residual_m,s = H_m,s - y_s
```

Station contribution:

```text
log L_m,s ∝ -0.5 * (residual_m,s / sigma_s)^2
```

ROI-level member likelihood:

```text
log L_m,total = sum over all active stations s of log L_m,s
```

The normalized particle-filter weights are then computed from these summed log-likelihoods.

## Single-Station Handling

If only one active station is available on a DA date, the observation is still used, but more cautiously.

Version 1 policy:

- write a warning
- inflate the station sigma by `single_station_factor`

Effective single-station sigma:

```text
sigma_eff = sigma_base * single_station_factor
```

This keeps a single station from speaking too loudly at ROI scale while still allowing it to contribute.

## What Counts as an Active Station

A station is active on a DA date when:

- the station belongs to the ROI / setup station set,
- the required observation variable exists,
- the observation value is finite,
- the observation value is nonnegative,
- a unique nearest timestamp or accepted symmetric interpolation can be resolved,
- model point output exists for the station for all members.

Stations failing these checks are skipped and logged.

## Outputs and Diagnostics

For station DA dates, the pipeline writes:

- `weights_station_hs_YYYYMMDD.csv` or `weights_station_swe_YYYYMMDD.csv`
- `station_diagnostics_station_hs_YYYYMMDD.csv` or `station_diagnostics_station_swe_YYYYMMDD.csv`
- one diagnostic PNG per station-DA date

The diagnostics CSV contains station-level details used for the update, such as:

- `station_id`
- `member_id`
- `obs_value`
- `model_value`
- `sigma`
- residual terms
- final member weights

The `obs_source_times` and `obs_source_values` columns identify the original station
readings. A symmetric interpolation records both endpoints in the same order,
separated by `|`. For terrain-unit updates, the benchmark also checks which
station contributed to the accepted likelihood. This distinguishes a reading
used by the filter from a station whose terrain unit received an update from a neighbor.

The fraction time-series plot also marks station DA dates with vertical lines:

- `HS` for `station_hs`
- `SWE` for `station_swe`

## Practical Interpretation

The station DA update does **not** force the ensemble mean directly to the station observation.

Instead, it reweights the members that already exist.

That means:

- if the ensemble already contains members close to the station observation, the posterior mean can move strongly toward the station
- if no ensemble member is close to the station observation, the DA can only move toward the best available members

This is standard particle-filter behavior and is especially important for strong, low-uncertainty station updates.

## Related Documentation

- [Configuration Reference]({{ site.baseurl }}{% link guides/configuration.md %})
- [Observation Processing]({{ site.baseurl }}{% link guides/observations.md %})
- [Running the model]({{ site.baseurl }}{% link running.md %})
- [Data Assimilation Methods]({{ site.baseurl }}{% link reference/da-methods.md %})

## Snow-depth transfer between terrain units

A semi-distributed project can use a snow-depth station to inform other terrain
units in its domain or subdomain. For each station update, the filter pairs
each member's predicted depth at the station with the same member's mean depth
over the receiving unit. The ordinary Pearson correlation across members
describes the background snow-depth relationship at that update. After
selection, the filter evaluates the observation against each member's
prediction **at the station** and updates weights in the receiving unit.
Station selection follows the geographically restricted *klocal* approach.
[Cluzet et al. (2021), §2.3.2](https://gmd.copernicus.org/articles/14/1595/2021/#section2.3.2)

Add the following block under `data_assimilation.station` for the
Rofental reference configuration. Omit it for host-unit-only assimilation.

```yaml
transfer:
  selection: background_correlation
  min_abs_correlation: 0.30
  ess_target_ratio: 0.60
```

| Selection | With an accepted station in the unit | Without one |
| --- | --- | --- |
| `local_only_if_available` | Use only the accepted local stations. | Rank external stations by absolute correlation. |
| `local_first` | Keep accepted local stations, then consider ranked external stations. | Rank external stations by absolute correlation. |
| `background_correlation` | Screen and rank all stations together. | Rank external stations by absolute correlation. |

A correlation-ranked station must exceed `min_abs_correlation` strictly.
Negative and positive correlations of the same magnitude have equal rank.
The instantaneous `snow.depth` grid (`snowdepth_instantaneous`) must match
the station update time for every member. The unit mean includes bare ground
at zero depth. An invalid depth anywhere on the active footprint for any
member, or zero ensemble spread at either end, precludes a correlation-based
update for that pair. Protected local observations use their point predictions.

Optional controls apply in this order.

1. `localization_radius_km` bounds external influence. Every active cell
   center in the receiving unit must lie within the radius, including
   disconnected patches. Omitting it leaves the project or leaf boundary.
2. `max_stations` limits the ranked set before checking weight concentration.
   Choose a cap large enough for all protected local stations at an update.
3. An optional `taper` weakens the likelihood of an external station near the
   correlation cutoff. Set `full_strength_abs_correlation` and
   `max_error_sd_multiplier` together. For example, 0.65 and 8 give nominal
   uncertainty at |r| ≥ 0.65. Between the thresholds the error standard
   deviation is multiplied by `max_error_sd_multiplier ** (u ** 2)`, where
   `u = (full_strength_abs_correlation - abs(r)) / (full_strength_abs_correlation - min_abs_correlation)`.
   This optional extension adapts a correlation taper tested in ensemble
   smoothing. [Vossepoel et al. (2025), Eqs. 7–10](https://doi.org/10.1175/MWR-D-24-0269.1)
4. `ess_target_ratio` sets the optional station-selection effective sample
   size (ESS) target as a fraction of ensemble size. Start each trial from the
   same incoming unit weights. Remove the weakest eligible station first.
   Protected local observations remain at their nominal strength. A last
   external observation can contribute at reduced strength if its update can
   reach the target. Otherwise the unit carries its prior. The separate
   `resampling.ess_threshold_ratio` controls subsequent particle resampling.

In each station step, inspect `assim/station_selection_YYYYMMDD.csv` for the
station choices, signed correlations, likelihood strengths and ESS by
receiving unit. Use `assim/terrain_analysis.csv` for posterior particle weights
and the ancestry propagated to the next window. Snow water equivalent
observations retain their existing station-unit footprint.

Independent subdomains select from the stations available inside each leaf.
Both full and compact retention preserve the selection CSV and terrain
analysis for each station update. The parent report lists ESS by terrain
unit and date so that units with and without accepted evidence can be
distinguished.
