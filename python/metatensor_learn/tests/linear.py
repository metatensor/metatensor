import os

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels


torch = pytest.importorskip("torch")

from metatensor.learn.nn import EquivariantLinear, Linear  # noqa: E402

from ._rotation_utils import WignerDReal  # noqa: E402
from ._tests_utils import (  # noqa: E402
    check_labels_state_dict,
    equivariant_tensor_map,
    random_single_block_no_components_tensor_map,
)


DATA_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "metatensor_operations", "tests", "data"
)


@pytest.fixture
def tensor():
    tensor = mts.load(
        os.path.join(DATA_ROOT, "qm7-spherical-expansion.mts"),
        array_backend="torch",
    )
    tensor = mts.remove_gradients(tensor)
    return tensor


@pytest.fixture
def single_block_tensor():
    return random_single_block_no_components_tensor_map(use_torch=True)


@pytest.fixture
def equivariant_tensor():
    return equivariant_tensor_map()


@pytest.mark.parametrize("bias", [True, False])
def test_equivariance(tensor, bias):
    """
    Tests that application of an EquivariantLinear layer is equivariant to O3
    transformation of the input.
    """
    wigner_d_real = WignerDReal(lmax=4, angles=(0.87641, 1.8729, 0.9187))

    # Define input and rotated input
    x = tensor
    Rx = wigner_d_real.transform_tensormap_o3(x)

    # Define the EquivariantLinear module
    f = EquivariantLinear(
        in_keys=x.keys,
        in_features=[len(x.block(key).properties) for key in x.keys],
        out_features=[len(x.block(key).properties) - 3 for key in x.keys],
        invariant_keys=Labels(
            ["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1)
        ),
        bias=bias,  # this should only bias the invariant blocks
        dtype=torch.float64,
    )

    # Pass both through the linear layer
    Rfx = wigner_d_real.transform_tensormap_o3(f(x))  # R . f(x)
    fRx = f(Rx)  # f(R . x)

    assert mts.allclose(fRx, Rfx, atol=1e-10, rtol=1e-10)


def test_default_invariant_keys(equivariant_tensor):
    """
    Tests the default value of ``invariant_keys`` in EquivariantLinear.
    The module should be equivariant if applying a bias correctly to the
    default-identified invariant blocks.
    """
    wigner_d_real = WignerDReal(lmax=4, angles=(0.87641, 1.8729, 0.9187))

    # Define input and rotated input
    x = equivariant_tensor
    Rx = wigner_d_real.transform_tensormap_o3(x)

    f = EquivariantLinear(
        in_keys=x.keys,
        in_features=[len(x.block(key).properties) for key in x.keys],
        out_features=[len(x.block(key).properties) + 3 for key in x.keys],
        bias=True,  # this should only bias the invariant blocks
        dtype=torch.float64,
    )

    # Pass both through the linear layer
    Rfx = wigner_d_real.transform_tensormap_o3(f(x))  # R . f(x)
    fRx = f(Rx)  # f(R . x)

    assert mts.allclose(fRx, Rfx, atol=1e-10, rtol=1e-10)


def test_state_dict_structure():
    """
    Checks the exact structure (keys + metatensor tags) of ``Linear`` and
    ``EquivariantLinear`` state_dicts to guard against regressions.
    """
    keys = Labels(
        names=["o3_lambda", "o3_sigma"],
        values=np.array([[0, 1], [1, 1]]),
    )
    invariant_keys = Labels(["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1))

    # --- Linear with bias=True ---
    module = Linear(in_keys=keys, in_features=[3, 3], out_features=2, bias=True)
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0.bias",
        "module_map.module_list.0.weight",
        "module_map.module_list.1.bias",
        "module_map.module_list.1.weight",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])

    # --- Linear with bias=False ---
    module = Linear(in_keys=keys, in_features=[3, 3], out_features=2, bias=False)
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0.weight",
        "module_map.module_list.1.weight",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])

    # --- Linear with out_properties ---
    out_props = [
        Labels(["p"], np.array([[0], [1]])),
        Labels(["p"], np.array([[0], [1]])),
    ]
    module = Linear(
        in_keys=keys, in_features=[3, 3], out_features=2, out_properties=out_props
    )
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0.bias",
        "module_map.module_list.0.weight",
        "module_map.module_list.1.bias",
        "module_map.module_list.1.weight",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {
        "_in_keys",
        "_out_properties",
    }
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])
    out_properties = state_dict["module_map._extra_state"]["_out_properties"]
    assert isinstance(out_properties, list)
    assert len(out_properties) == 2
    for entry in out_properties:
        check_labels_state_dict(entry)

    # --- EquivariantLinear: bias only on invariant (key 0) ---
    module = EquivariantLinear(
        in_keys=keys,
        in_features=[3, 3],
        out_features=2,
        invariant_keys=invariant_keys,
        bias=True,
    )
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0.bias",
        "module_map.module_list.0.weight",
        "module_map.module_list.1.weight",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])


def test_linear(single_block_tensor):
    module = Linear(in_keys=single_block_tensor.keys, in_features=2, out_features=3)
    output = module(single_block_tensor)

    linear = module.module_map.module_list[0]
    block = single_block_tensor.block(0)
    assert torch.allclose(output.block(0).values, linear(block.values))
    for parameter, gradient in block.gradients():
        output_gradient = output.block(0).gradient(parameter)
        assert torch.allclose(output_gradient.values, linear(gradient.values))


@pytest.mark.parametrize("cls", [Linear, EquivariantLinear])
def test_out_features_from_out_properties(equivariant_tensor, cls):
    out_properties = [
        Labels(["out"], torch.tensor([[0], [1], [2], [3]])),
        Labels(["out"], torch.tensor([[0], [1]])),
    ]
    module = cls(
        in_keys=equivariant_tensor.keys,
        in_features=3,
        out_properties=out_properties,
        dtype=torch.float64,
    )
    output = module(equivariant_tensor)
    assert output.block(0).properties == out_properties[0]
    assert output.block(1).properties == out_properties[1]
    assert output.block(0).values.shape == (2, 1, 4)
    assert output.block(1).values.shape == (2, 3, 2)

    message = "If `out_features` is not provided, `out_properties` must be provided."
    with pytest.raises(ValueError, match=message):
        cls(in_keys=equivariant_tensor.keys, in_features=3)


def test_parameters_validation(equivariant_tensor):
    keys = equivariant_tensor.keys

    message = (
        "`in_features` must have same length as `in_keys`, but "
        "len\\(in_features\\) != len\\(in_keys\\) \\[3 != 2\\]"
    )
    with pytest.raises(ValueError, match=message):
        Linear(in_keys=keys, in_features=[3, 3, 3], out_features=3)

    message = (
        "`in_features` must be of type <class 'int'> or List of <class 'int'>, "
        "but not <class 'float'>."
    )
    with pytest.raises(TypeError, match=message):
        Linear(in_keys=keys, in_features=[3, 3.0], out_features=3)

    message = (
        "`in_features` must be type <class 'int'> or List of <class 'int'>, "
        "but not <class 'str'>."
    )
    with pytest.raises(TypeError, match=message):
        Linear(in_keys=keys, in_features="3", out_features=3)
