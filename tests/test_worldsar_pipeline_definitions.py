import inspect
from pathlib import Path

import pytest

from sarpyx.pipelines.double_product import s1_insar, snap2stamps
from sarpyx.pipelines.single_product import biomass, csg, nisar, s1_strip, s1_tops, tsx
from sarpyx.snapflow.insar import run_insar_pipeline


def test_sentinel_tops_pipeline_lists_explicit_operations():
    steps = s1_tops.steps()
    assert [step.name for step in steps] == [
        "TopsarSplit",
        "ApplyOrbitFile",
        "Calibration",
        "TopsarDerampDemod",
        "Deburst",
        "do_subaps",
        "polarimetric_decomposition",
        "merge_iq_into_pdec",
        "TerrainCorrection",
        "WorldSARTiling",
    ]
    assert steps[0].params["subswath"] == (s1_tops.DEFAULT_SWATH or "IW*")
    assert steps[0].params["first_burst_index"] == s1_tops.DEFAULT_FIRST_BURST
    assert steps[0].params["last_burst_index"] == s1_tops.DEFAULT_LAST_BURST
    assert steps[5].params["n_decompositions"] == [3]
    assert steps[6].params["window_size"] == 5
    assert steps[8].params["source_bands"] is None


def test_tops_aoi_crops_only_after_full_aperture_features_before_tc():
    aoi = "POLYGON ((12 40, 13 40, 13 41, 12 41, 12 40))"
    recipe = s1_tops.steps(aoi_wkt=aoi)
    names = [step.name for step in recipe]
    crop = names.index("Subset")
    assert crop == names.index("merge_iq_into_pdec") + 1
    assert crop + 1 == names.index("TerrainCorrection")
    assert names.index("do_subaps") < crop
    assert names.index("polarimetric_decomposition") < crop
    assert recipe[crop].params == {"geo_region": aoi, "copy_metadata": True}
    assert recipe[-1].params["intermediate_ref"] == "tc"


@pytest.mark.parametrize("aoi", [
    "POLYGON EMPTY", "POINT (12 40)", "POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0))",
])
def test_tops_rejects_empty_nonpolygon_or_invalid_aoi(aoi):
    with pytest.raises(ValueError, match="valid, non-empty"):
        s1_tops.steps(aoi_wkt=aoi)


def test_sentinel_recipes_apply_custom_pdec_window():
    from shapely.geometry import box
    from sarpyx.utils.timeseries_grid import OfficialCellGrid
    grid = OfficialCellGrid.from_record({
        "grid_cell": "cell", "utm_crs": "EPSG:32633",
        "utm_footprint": box(500000, 4599970, 500040, 4600000),
        "geotransform": [500000, 10, 0, 4600000, 0, -10],
    })
    for module in (s1_tops, s1_strip):
        for timeseries_output in (False, True):
            (pdec,) = [step for step in module.steps(
                sentinel_pdec_window_size=3, timeseries_output=timeseries_output,
                official_cells=[grid],
            ) if step.save_as == "pdec"]
            assert pdec.params["window_size"] == 3


def test_recipe_cli_shares_polarimetry_and_feature_window(monkeypatch, tmp_path):
    from dataclasses import replace
    from sarpyx.pipelines import runner

    for target in ("s1_tops", "s1_strip"):
        captured = {}

        def fake_runner(*args, **kwargs):
            captured.update(kwargs)

        spec = replace(runner.BUILTIN_PIPELINES[target], runner=fake_runner)
        monkeypatch.setitem(runner.BUILTIN_PIPELINES, target, spec)
        runner.run_pipeline_target(
            target, input_path=tmp_path / "input.SAFE", output_dir=tmp_path / target,
            params={"sentinel_pdec_window_size": 3, "timeseries_output": True},
        )
        hook = captured["pre_write_hook"]
        assert captured["sentinel_pdec_window_size"] == hook.subap_features.window_size == 3
        assert hook.subap_features.enabled
        assert hook.feature_halo == 1

    pair_hook = runner._pre_write_hook(runner.BUILTIN_PIPELINES["s1_insar"], "input", "zarr")
    assert not pair_hook.subap_features.enabled


def test_sentinel_strip_pipeline_lists_fallback_bandmerge():
    steps = s1_strip.steps(sentinel_subap_decompositions=[5])
    assert [step.name for step in steps] == [
        "ApplyOrbitFile",
        "Calibration",
        "do_subaps",
        "polarimetric_decomposition",
        "merge_iq_into_pdec",
        "TerrainCorrection",
        "WorldSARTiling",
    ]
    assert steps[2].params["n_decompositions"] == [5]
    assert steps[5].params["source_bands"] is None
    assert [step.name for step in steps[4].params["fallback_steps"]] == [
        "update_dim_add_bands_from_data_dir",
        "BandMerge",
    ]


def test_tsx_pipeline_steps_branch_on_resolved_recipe_inputs(tmp_path: Path):
    assert [step.name for step in tsx.steps(geocoded=True, output_file=tmp_path / "out.dim")] == ["Write", "WorldSARTiling"]
    detected_steps = tsx.steps(output_complex=False)
    assert [step.name for step in detected_steps] == ["Calibration", "TerrainCorrection", "WorldSARTiling"]
    assert detected_steps[0].params["output_complex"] is False
    assert detected_steps[1].params["pixel_spacing_in_meter"] == 5.0


def test_simple_pipeline_definition_shapes():
    assert [step.name for step in biomass.steps()] == ["Write", "WorldSARTiling"]
    assert [step.name for step in csg.steps(geocoded=True)] == ["Write", "WorldSARTiling"]
    assert [step.name for step in nisar.steps()] == ["WorldSARTiling"]


def test_pipeline_modules_are_recipe_only():
    for module in (biomass, csg, s1_insar, snap2stamps, nisar, s1_strip, s1_tops, tsx):
        public_functions = [
            name
            for name, value in inspect.getmembers(module, inspect.isfunction)
            if value.__module__ == module.__name__ and not name.startswith("_")
        ]
        assert public_functions == ["steps"]


def test_no_duplicate_root_pipeline_directory():
    assert not (Path(__file__).resolve().parents[1] / "pipelines").exists()


def test_insar_burst_limits_apply_to_both_endpoints_and_default_to_full():
    for params, expected in (
        ({}, (1, 9999)),
        ({"first_burst_index": 3, "last_burst_index": 7}, (3, 7)),
    ):
        splits = [step for step in s1_insar.steps(**params) if step.name == "TopsarSplit"]
        assert len(splits) == 2
        assert {step.params["source_ref"] for step in splits} == {"master", "slave"}
        for step in splits:
            assert (step.params["first_burst_index"], step.params["last_burst_index"]) == expected


@pytest.mark.parametrize("first,last", [(0, 7), (-1, 7), (7, 3), (1.5, 7), (True, 7)])
def test_insar_rejects_invalid_burst_limits(first, last):
    with pytest.raises(ValueError, match="Burst indices"):
        s1_insar.steps(first_burst_index=first, last_burst_index=last)


def test_insar_pipeline_declares_snapflow_v2_steps():
    recipe = s1_insar.steps(
        subswath="IW2",
        selected_polarisations=["VV"],
        use_esd=False,
        orbit_continue_on_fail=True,
    )
    assert [step.name for step in recipe] == [
        "TopsarSplit",
        "ApplyOrbitFile",
        "Calibration",
        "TopsarSplit",
        "ApplyOrbitFile",
        "Calibration",
        "TopsarCoregistration",
        "Deburst",
        "Interferogram",
        "TopoPhaseRemoval",
        "SnaphuUnwrap",
        "TerrainCorrection",
        "WorldSARTiling",
    ]
    assert recipe[0].params["subswath"] == "IW2"
    assert recipe[1].params["continue_on_fail"] is True
    assert recipe[4].params["continue_on_fail"] is True
    coreg = next(step for step in recipe if step.name == "TopsarCoregistration")
    assert coreg.params["use_esd"] is False
    unwrap = next(step for step in recipe if step.name == "SnaphuUnwrap")
    assert unwrap.params["topographic_ref"] == "ifg"
    assert unwrap.params["source_ref"] == "topo"
    assert next(step for step in recipe if step.name == "TerrainCorrection").params["source_ref"] == "topo_with_unwrapped"
    assert recipe[-1].params["intermediate_ref"] == "terrain_corrected"


def test_insar_aoi_applies_same_polygon_to_both_phase_inputs():
    aoi = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
    recipe = s1_insar.steps(aoi_wkt=aoi)
    ifg, topo, unwrap = recipe[-5:-2]
    assert ifg.params["geo_region"] == topo.params["geo_region"] == aoi
    assert unwrap.params["topographic_ref"] == ifg.save_as
    assert unwrap.params["source_ref"] == topo.save_as


def test_snaphu_uses_one_tile_for_small_aois_and_limits_large_tiles():
    from sarpyx.snapflow.snaphu import solver_grid

    options = dict(single_tile=False, tile_size=3000, tile_overlap=160, max_single_tile_pixels=6_000_000)
    assert solver_grid(1093, 4212, **options) == (1, 1)
    assert solver_grid(1106, 4629, **options) == (1, 1)
    assert solver_grid(2000, 3000, **options) == (1, 1)
    assert solver_grid(2700, 2700, **options) == (2, 1)
    for height, width in ((5000, 5000), (12_000, 24_000)):
        rows, cols = solver_grid(height, width, **options)
        tile_height = (height + (rows - 1) * 160 + rows - 1) // rows
        tile_width = (width + (cols - 1) * 160 + cols - 1) // cols
        assert max(tile_height, tile_width) <= 3000
        assert tile_height * tile_width <= 6_000_000


def test_declared_insar_runtime_executes_recipe(monkeypatch, tmp_path: Path):
    calls = []

    class FakeGPT:
        def __init__(self, product, outdir, **kwargs):
            self.product = Path(product)
            self.outdir = Path(outdir)
            self.outdir.mkdir(parents=True, exist_ok=True)

        def _out(self, label):
            calls.append((label, self.product, self.outdir))
            path = self.outdir / f"{label}.dim"
            path.write_text(label, encoding="utf-8")
            return path

        def topsar_split(self, **kwargs):
            return self._out("split")

        def apply_orbit_file(self, **kwargs):
            return self._out("orbit")

        def calibration(self, **kwargs):
            calls.append(("calibration_kwargs", self.product, kwargs))
            return self._out("cal")

        def topsar_coregistration(self, **kwargs):
            calls.append(("coreg_kwargs", kwargs["master_product"], kwargs["slave_product"], kwargs["use_esd"]))
            return self._out("coreg")

        def deburst(self, **kwargs):
            return self._out("deburst")

        def interferogram(self, **kwargs):
            return self._out("ifg")

        def add_elevation(self, **kwargs):
            return self._out("elev")

        def topo_phase_removal(self, **kwargs):
            return self._out("topo")

        def terrain_correction(self, output_name, **kwargs):
            assert self.product.name == "unwrapped.dim"
            assert output_name == "topo_TC"
            assert kwargs["img_resampling_method"] == "BILINEAR_INTERPOLATION"
            return self._out("tc")

        def last_error_summary(self):
            return "failed"

    monkeypatch.setattr("sarpyx.snapflow.insar.GPT", FakeGPT)

    def unwrap(gpt, source, mode, workdir, *, single_tile, tile_overlap, tile_size,
               max_single_tile_pixels, min_region_size, coherence_floor):
        assert not single_tile
        assert coherence_floor is None
        assert tile_overlap == 160
        assert tile_size == 3000
        assert max_single_tile_pixels == 6_000_000
        assert min_region_size == 1000
        calls.append((mode, source.name))
        return {mode: workdir / f"{mode}.hdr"}

    def merge(gpt, source, phases, workdir):
        assert source.name == "topo.dim"
        assert set(phases) == {"TOPO", "DEFO"}
        return gpt._out("unwrapped")

    def terrain_correct(gpt, source, params, create_gpt, *, phase_kernel):
        assert phase_kernel == "BISINC_21_POINT_INTERPOLATION"
        return gpt.terrain_correction(**params)

    monkeypatch.setattr("sarpyx.snapflow.snaphu.snaphu_executable", lambda: "/fake/snaphu")
    monkeypatch.setattr("sarpyx.snapflow.snaphu.unwrap", unwrap)
    monkeypatch.setattr("sarpyx.snapflow.snaphu.merge_unwrapped", merge)
    monkeypatch.setattr("sarpyx.snapflow.snaphu.terrain_correct_unwrapped", terrain_correct)
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()

    result = run_insar_pipeline(
        master,
        slave,
        tmp_path / "out",
        recipe=s1_insar.steps(subswath="IW2", selected_polarisations=["VV"], use_esd=False,
                              unwrapped_resampling_method="BISINC_21_POINT_INTERPOLATION"),
        gpt_path="/fake/gpt",
    )

    assert Path(result).name == "tc.dim"
    assert [call[0] for call in calls if call[0] not in {"coreg_kwargs", "calibration_kwargs"}] == [
        "split",
        "orbit",
        "cal",
        "split",
        "orbit",
        "cal",
        "coreg",
        "deburst",
        "ifg",
        "topo",
        "TOPO",
        "DEFO",
        "unwrapped",
        "tc",
    ]
    assert ("TOPO", "ifg.dim") in calls
    assert ("DEFO", "topo.dim") in calls
    assert ("coreg_kwargs", tmp_path / "out" / "master" / "cal.dim", tmp_path / "out" / "slave" / "cal.dim", False) in calls
    calibration_calls = [call for call in calls if call[0] == "calibration_kwargs"]
    assert [(call[1], call[2]["output_complex"]) for call in calibration_calls] == [
        (tmp_path / "out" / "master" / "orbit.dim", True),
        (tmp_path / "out" / "slave" / "orbit.dim", True),
    ]


def test_insar_calibration_failure_stops_recipe(monkeypatch, tmp_path):
    from sarpyx.snapflow import insar

    calls = []

    class FakeGPT:
        def __init__(self, product, outdir, **kwargs):
            self.product, self.outdir = Path(product), Path(outdir)
            self.outdir.mkdir(parents=True, exist_ok=True)

        def topsar_split(self, **kwargs):
            calls.append("split")
            return self.outdir / "split.dim"

        def apply_orbit_file(self, **kwargs):
            calls.append("orbit")
            return self.outdir / "orbit.dim"

        def calibration(self, **kwargs):
            calls.append("calibration")
            return None

        def last_error_summary(self):
            return "fake calibration error"

    monkeypatch.setattr(insar, "GPT", FakeGPT)
    monkeypatch.setattr("sarpyx.snapflow.snaphu.snaphu_executable", lambda: "/fake/snaphu")
    with pytest.raises(RuntimeError, match="Calibration failed: fake calibration error"):
        insar.run_insar_pipeline(
            tmp_path / "master.SAFE", tmp_path / "slave.SAFE", tmp_path / "out",
            recipe=s1_insar.steps(),
        )
    assert calls == ["split", "orbit", "calibration"]
