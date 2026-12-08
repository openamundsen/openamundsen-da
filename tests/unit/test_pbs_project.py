"""Public project configuration, smoothing boundaries and physical member continuity."""

import gzip
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from openamundsen_da.configuration import load_project_configuration
from openamundsen_da.core.runner import _copy_state_vars_from_init_file
from openamundsen_da.exceptions import ProjectValidationError
from openamundsen_da.io.paths import read_step_config
from openamundsen_da.pipeline.batch_smoother import _link_previous_members
from openamundsen_da.pipeline.project_skeleton import create_project_skeleton, plan_project_steps
from openamundsen_da.util.da_output import output_retention_mode


@pytest.fixture
def project(tmp_path):
    source = Path(__file__).resolve().parents[2] / "examples/rofental"
    setup = tmp_path / "rofental"
    project_dir = setup / "projects" / "batch"
    project_dir.mkdir(parents=True)
    shutil.copyfile(source / "rofental.yml", setup / "rofental.yml")
    shutil.copyfile(source / "projects/particle_batch_smoother.yml", project_dir / "batch.yml")
    return project_dir


@pytest.mark.parametrize("shared_settings", [False, True])
def test_preparation_uses_project_or_recurring_water_year(project, shared_settings):
    setup = project.parent.parent
    load_project_configuration(project)
    assert len(plan_project_steps(setup, project)) == 1
    path = project / "batch.yml"
    cfg = yaml.safe_load(path.read_text())
    da = cfg["data_assimilation"]
    if shared_settings:
        da["forcing_persistence"] = da["particle_batch_smoother"].pop("forcing_persistence")
    da["particle_batch_smoother"]["water_year_start"] = {"month": 11, "day": 20}
    da["assimilation_events"] = []
    da.pop("output")
    path.write_text(yaml.safe_dump(cfg))
    load_project_configuration(project)
    assert output_retention_mode(project) == "full"
    plans = plan_project_steps(setup, project)
    assert [(w.start, w.end) for w in plans] == [
        (datetime(2022, 11, 15), datetime(2022, 11, 19, 21)),
        (datetime(2022, 11, 20), datetime(2022, 11, 23)),
    ]
    create_project_skeleton(setup, project)
    for window in plans:
        assert datetime.fromisoformat(str(read_step_config(project / "steps" / window.name)["start_date"])) == window.start


@pytest.mark.parametrize(("option", "value"), [
    ("water_year_start", {"month": 2, "day": 29}), ("snow_at_boundary", "discard_soil"),
    ("forcing_persistence", {"precipitation": {"decorrelation_hours": 0}}),
])
def test_bad_smoother_options_fail_before_propagation(project, option, value):
    path = project / "batch.yml"
    cfg = yaml.safe_load(path.read_text())
    cfg["data_assimilation"]["particle_batch_smoother"][option] = value
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ProjectValidationError):
        load_project_configuration(project)
    assert not (project / "steps").exists()


@pytest.mark.parametrize("reset_snow", [True, False])
def test_boundary_uses_own_checkpoint_and_retains_soil(tmp_path, reset_snow):
    class State(dict):
        categories = ("snow", "soil")

    class Category(dict):
        @property
        def _meta(self):
            return self

    previous = tmp_path / "step_00_init"
    current = tmp_path / "step_01_20221001"
    members = []
    for i, name in enumerate(("open_loop", "member_001", "member_002")):
        old = previous / "ensembles" / "prior" / name / "results"
        old.mkdir(parents=True)
        with gzip.open(old / "state.pickle.gz", "wb") as stream:
            pickle.dump({"snow": {"swe": np.array([3. + i])}, "soil": {"temperature": np.array([270. + i])}}, stream)
        member = current / "ensembles" / "prior" / name
        member.mkdir(parents=True)
        if i:
            members.append(member)
    _link_previous_members(previous, current, members, "state.pickle.gz")
    for i, member in enumerate(members, start=1):
        path = member / json.loads((member / "state_pointer.json").read_text())["path"]
        model = SimpleNamespace(state=State(snow=Category(swe=np.zeros(1)), soil=Category(temperature=np.zeros(1))))
        _copy_state_vars_from_init_file(path, model, reset_snow=reset_snow)
        assert model.state["soil"]["temperature"][0] == 270 + i
        assert model.state["snow"]["swe"][0] == (0 if reset_snow else 3 + i)
