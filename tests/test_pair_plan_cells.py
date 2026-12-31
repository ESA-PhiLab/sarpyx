"""Pair processing honors frozen cell/subswath bindings before SNAP starts."""
import pytest

from sarpyx.pipelines import runner


def test_pair_uses_only_cells_assigned_to_its_subswath(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    edge = {"master_product_name": "master", "slave_product_name": "slave"}
    payload = {"plans": [
        {"cell_id": "a", "swath": "IW1", "edges": [edge]},
        {"cell_id": "b", "swath": "IW2", "edges": [edge]},
    ]}
    monkeypatch.setattr("sarpyx.utils.timeseries_grid.read_plan_grid",
                        lambda path: (payload, {"a": object(), "b": object()}))
    monkeypatch.setattr(runner, "_configure_snap", lambda *args: None)
    selected = []
    monkeypatch.setattr(runner, "_run_double",
                        lambda *args: selected.append(set(args[-1])) or tmp_path / "pair.dim")
    runner.run_pipeline_target(
        "s1_insar", master="master.SAFE", slave="slave.SAFE",
        output_dir=tmp_path / "out", sequence_plan=plan,
        params={"timeseries_output": True, "subswath": "IW2"},
    )
    assert selected == [{"b"}]
    with pytest.raises(ValueError, match="no cells"):
        runner.run_pipeline_target(
            "s1_insar", master="master.SAFE", slave="slave.SAFE",
            output_dir=tmp_path / "unused", sequence_plan=plan,
            params={"timeseries_output": True, "subswath": "IW3"},
        )
    assert not (tmp_path / "unused").exists()
