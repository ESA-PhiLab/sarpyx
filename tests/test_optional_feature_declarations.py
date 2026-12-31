"""Shared optional features have estimator semantics, not one global swath."""
import pytest

from sarpyx.utils.timeseries_shared import create_shared_store, register_optional_array

VARIABLE = "features/subaperture/subap_adjacent_phase_variance_VH"


def test_swaths_share_one_optional_declaration(tmp_path):
    group = create_shared_store(tmp_path / "acq.zarr", "acquisitions", 3, 4)
    for swath in ("IW1", "IW2", "IW3"):
        register_optional_array(
            group, VARIABLE, dtype="float32",
            attributes={"subap_group": f"{swath}_VH", "window_size": 5},
        )
    assert dict(group[VARIABLE].attrs) == {"subap_group": "VH", "window_size": 5}
    assert group[VARIABLE].shape == (0, 0, 3, 4)


def test_existing_noncanonical_declaration_fails_without_migration(tmp_path):
    group = create_shared_store(tmp_path / "acq.zarr", "acquisitions", 3, 4)
    register_optional_array(
        group, VARIABLE, dtype="float32", attributes={"subap_group": "IW2_VH"},
    )
    array = group[VARIABLE]
    array.attrs["subap_group"] = "IW2_VH"
    with pytest.raises(ValueError, match="Conflicting optional field declaration"):
        register_optional_array(
            group, VARIABLE, dtype="float32", attributes={"subap_group": "IW3_VH"},
        )
    assert dict(array.attrs) == {"subap_group": "IW2_VH"}


@pytest.mark.parametrize("attributes,dtype", [
    ({"subap_group": "IW1_VH", "window_size": 7}, "float32"),
    ({"subap_group": "IW1_VV", "window_size": 5}, "float32"),
    ({"subap_group": "IW1_VH", "window_size": 5}, "float64"),
])
def test_science_and_dtype_conflicts_still_fail(tmp_path, attributes, dtype):
    group = create_shared_store(tmp_path / "acq.zarr", "acquisitions", 3, 4)
    register_optional_array(
        group, VARIABLE, dtype="float32",
        attributes={"subap_group": "IW2_VH", "window_size": 5},
    )
    with pytest.raises(ValueError, match="Conflicting optional field"):
        register_optional_array(group, VARIABLE, dtype=dtype, attributes=attributes)
