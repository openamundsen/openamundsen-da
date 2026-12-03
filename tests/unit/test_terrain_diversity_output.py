from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.methods.pf import terrain_diversity_output as output


@pytest.mark.parametrize("variable,hour", [("station_hs", 0), ("station_swe", 0), ("scf", 12), ("wet_snow", 12)])
def test_output_uses_observation_operator_time(tmp_path, monkeypatch, variable, hour):
    (tmp_path / "assim").mkdir()
    event = datetime(2023, 5, 1)
    grid = np.array([[1]])
    analysis = pd.DataFrame({"unit_id": [1]})

    def read_means(step_dir, rows, *, analysis_time, unit_grid):
        assert step_dir == tmp_path and rows is analysis and unit_grid is grid
        assert analysis_time == event.replace(hour=hour)
        return pd.DataFrame()

    monkeypatch.setattr(output, "read_terrain_state_means", read_means)
    monkeypatch.setattr(output, "terrain_diversity", lambda *_: (analysis.copy(), pd.DataFrame({"accepted_units": [1]})))
    evidence = pd.DataFrame({"matched_model_time": ["2023-05-01T12:00:00"]})
    paths = output.write_terrain_diversity(tmp_path, analysis, evidence, event_time=event, variable=variable, unit_grid=grid)
    for path in paths:
        row = pd.read_csv(path).iloc[0]
        assert (row["event_date"], row["analysis_time"], row["variable"]) == (
            "2023-05-01", event.replace(hour=hour).isoformat(), variable,
        )


def test_ambiguous_satellite_time_fails_before_publication(tmp_path):
    evidence = pd.DataFrame({"matched_model_time": ["2023-05-01T12:00:00", "2023-05-01T15:00:00"]})
    with pytest.raises(ValueError, match="one matched model time"):
        output.write_terrain_diversity(tmp_path, pd.DataFrame(), evidence, event_time=datetime(2023, 5, 1),
                                     variable="scf", unit_grid=np.array([[1]]))
    assert not any(path.exists() for path in output.terrain_diversity_paths(tmp_path))
