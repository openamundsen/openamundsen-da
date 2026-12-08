---
layout: default
title: Data Assimilation Implementation
parent: Reference
nav_order: 4
---

# Data Assimilation Implementation

This page identifies the implemented software stages and artifacts. Detailed
scientific formulation and the Rofental application are described in the
[EGUsphere preprint by Wagner et al. (2026)](https://doi.org/10.5194/egusphere-2026-4575).

## Event sequence

For each configured event, the project runner:

1. propagates the open loop and prior members with openAMUNDSEN;
2. evaluates the configured observation operator;
3. adds the event log likelihood to the persisted prior log weight and
   normalizes the resulting posterior weights with log-sum-exp;
4. records effective sample size and the resampling decision;
5. materializes the posterior and prepares the forcing for the next window; and
6. carries the normalized weights into the next propagation when resampling is
   skipped, or initializes uniformly weighted children after actual resampling.

The event analysis is the weighted distribution before resampling. The
materialized posterior is the mirrored or resampled member collection used to
initialize propagation. Skipping resampling therefore does not skip data
assimilation: the observation changes the persistent particle weights and all
weighted diagnostics until a later resampling event resets them.

The domain-wide filter assigns one particle weight per member in each model
domain or subdomain. In semi-distributed mode, each terrain unit has its own
particle weights and ancestry. Subdomains execute independently.

With stationary forcing perturbations or a forcing random walk, particles inherit the selected parent's terminal
forcing corrections together with its snow state. Each child then evolves its
corrections on the project clock, including through windows without
resampling. In semi-distributed mode, the parent can differ by terrain unit.
[Stationary forcing perturbations]({{ site.baseurl }}{% link guides/configuration.md %}#stationary-forcing-perturbations) and
[forcing random walks]({{ site.baseurl }}{% link guides/configuration.md %}#forcing-random-walks)

## Observation families

The event schema supports fractional snow covered area (`scf`), wet snow fraction
(`wet_snow`), wet snow line altitude (`wet_snow_line`), station snow depth
(`station_hs`) and station snow water equivalent (`station_swe`). Each family has
an explicit operator and uncertainty configuration.

## Technical artifacts

- every step has `assim/prior_weights.csv` and a versioned ancestry manifest;
- per-event weight CSVs contain prior weight, event log likelihood, posterior
  weight, prior and posterior ESS, threshold and resampling status;
- versioned event, resampling and rejuvenation manifests bind resume behavior
  to inputs, configuration, ancestry and the `keyed-v1` RNG scheme;
- effective sample size plots record degeneracy and resampling decisions;
- `results/benchmark/` stores configured evaluation cases and scores;
- `results/grids/da_output_grids.nc` stores compact open-loop, ensemble and
  event-analysis fields. Ensemble summaries use persistent PF weights, while
  member minima and maxima describe the materialized member collection;
- compact retention stores all-member point and consumed-forcing time series
  in `results/points/ensemble_points.nc` and
  `results/forcing/ensemble_forcing.nc`, with satellite-event fields needed
  for rerendering in `results/grids/da_map_support.nc`;
- `results/retention_manifest.json` distinguishes deliberate, consumer-gated
  cleanup from unexpected missing artifacts; and
- `results/run_manifest.json` records hashes, stage state, provenance and outputs.

See [Output data]({{ site.baseurl }}{% link output-data.md %}) for paths and
[Configuration]({{ site.baseurl }}{% link guides/configuration.md %}) for the
event/uncertainty schema.
