import os

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels


torch = pytest.importorskip("torch")

from metatensor.learn.nn import InvariantLayerNorm, LayerNorm  # noqa: E402
from metatensor.learn.nn._layer_norm import _LayerNorm  # noqa: E402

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
def wigner_d_real():
    return WignerDReal(lmax=4, angles=(0.87641, 1.8729, 0.9187))


def test_layer_norm_torch_mts_equivalence(tensor):
    """
    Tests that in the case of equivalent reduction dimensions that the native torch
    :py:class:`torch.nn.LayerNorm` and the re-implemented version in metatensor, i.e.
    :py:class:`_LayerNorm` are equivalent.

    This involves specifying the parameter `normlaized_shape` over the samples and
    components of each block, such that it is equivalent to specifying the `in_features`
    parameter in the metatensor version.
    """
    for block in tensor:
        # Apply the backend metatensor layer norm
        array = block.values
        norm_mts = _LayerNorm(
            in_features=array.shape[-1],  # i.e. properties
            elementwise_affine=True,
            dtype=torch.float64,
        )(array)

        # Apply the native torch.nn.LayerNorm. `normalized_shape` is defined over the
        # last D dimensions of the array, and we want to reduce over components and
        # properties
        norm_torch = torch.nn.LayerNorm(
            normalized_shape=array.shape[1:],
            elementwise_affine=True,
            dtype=torch.float64,
        )(array)
        assert torch.allclose(norm_mts, norm_torch, atol=1e-10, rtol=1e-10)


def test_equivariance(tensor, wigner_d_real):
    """
    Tests that application of an EquiLayerNorm layer is equivariant to O3
    transformation of the input.
    """
    # Define input and rotated input
    x = tensor
    Rx = wigner_d_real.transform_tensormap_o3(x)

    # Define the EquiLayerNorm module
    f = InvariantLayerNorm(
        in_keys=x.keys,
        in_features=[
            len(x.block(key).properties) for key in x.keys if key["o3_lambda"] == 0
        ],
        invariant_keys=Labels(
            ["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1)
        ),
        bias=True,  # should only bias the invariants
        dtype=torch.float64,
    )

    # Pass both through the linear layer
    Rfx = wigner_d_real.transform_tensormap_o3(f(x))  # R . f(x)
    fRx = f(Rx)  # f(R . x)

    assert mts.allclose(fRx, Rfx, atol=1e-10, rtol=1e-10)


def test_layer_norm_independent_samples():
    """
    Tests that the LayerNorm is applied to each sample independently.
    """
    layer_norm_module = _LayerNorm(
        in_features=10, elementwise_affine=True, dtype=torch.float64
    )
    tensor = torch.randn(5, 3, 10)
    norm = layer_norm_module(tensor)

    # Apply to each sample independently and check consistency
    for i in range(tensor.shape[0]):
        norm_i = layer_norm_module(tensor[i : i + 1])
        assert torch.allclose(norm[i], norm_i, atol=1e-10, rtol=1e-10)


def test_state_dict_structure():
    """
    Checks the exact structure (keys + metatensor tags) of ``LayerNorm`` and
    ``InvariantLayerNorm`` state_dicts to guard against regressions.
    """
    keys = Labels(
        names=["o3_lambda", "o3_sigma"],
        values=np.array([[0, 1], [1, 1]]),
    )
    invariant_keys = Labels(["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1))

    # --- LayerNorm with elementwise_affine=True, bias=True ---
    module = LayerNorm(
        in_keys=keys, in_features=[3, 3], elementwise_affine=True, bias=True
    )
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0._mts_helper",
        "module_map.module_list.0.bias",
        "module_map.module_list.0.weight",
        "module_map.module_list.1._mts_helper",
        "module_map.module_list.1.bias",
        "module_map.module_list.1.weight",
        "_extra_state",
        "module_map._extra_state",
        "module_map.module_list.0._extra_state",
        "module_map.module_list.1._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])
    assert set(state_dict["module_map.module_list.0._extra_state"].keys()) == set()
    assert set(state_dict["module_map.module_list.1._extra_state"].keys()) == set()

    # --- LayerNorm with elementwise_affine=False, bias=False ---
    module = LayerNorm(
        in_keys=keys, in_features=[3, 3], elementwise_affine=False, bias=False
    )
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0._mts_helper",
        "module_map.module_list.1._mts_helper",
        "_extra_state",
        "module_map._extra_state",
        "module_map.module_list.0._extra_state",
        "module_map.module_list.1._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])
    assert set(state_dict["module_map.module_list.0._extra_state"].keys()) == set()
    assert set(state_dict["module_map.module_list.1._extra_state"].keys()) == set()

    # --- InvariantLayerNorm: _LayerNorm on key 0, Identity on key 1 ---
    module = InvariantLayerNorm(
        in_keys=keys,
        in_features=[3],
        invariant_keys=invariant_keys,
        elementwise_affine=True,
        bias=True,
    )
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "module_map.module_list.0._mts_helper",
        "module_map.module_list.0.bias",
        "module_map.module_list.0.weight",
        "_extra_state",
        "module_map._extra_state",
        "module_map.module_list.0._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])
    assert set(state_dict["module_map.module_list.0._extra_state"].keys()) == set()


def test_layer_norm_no_mean_no_bias():
    tensor = equivariant_tensor_map()
    expected = []
    for block in tensor.blocks():
        values = block.values
        variance = torch.var(values, dim=[1, 2], correction=0, keepdim=True)
        expected.append(values / torch.sqrt(variance + 1e-5))

    module = LayerNorm(
        in_keys=tensor.keys,
        in_features=[len(block.properties) for block in tensor.blocks()],
        mean=False,
        bias=False,
        dtype=torch.float64,
    )
    for layer_norm in module.module_map.module_list:
        assert layer_norm.weight is not None
        assert layer_norm.bias is None

    original = [block.values.clone() for block in tensor.blocks()]
    output = module(tensor)

    # the input should not be modified
    for block, values in zip(tensor.blocks(), original, strict=True):
        assert torch.equal(block.values, values)

    for output_block, expected_values in zip(output.blocks(), expected, strict=True):
        assert torch.allclose(output_block.values, expected_values)


def test_default_invariant_keys():
    tensor = equivariant_tensor_map()
    module = InvariantLayerNorm(in_keys=tensor.keys, in_features=3, dtype=torch.float64)
    output = module(tensor)

    # the first block is invariant, the second one is covariant
    reference = _LayerNorm(in_features=3, dtype=torch.float64)
    assert torch.allclose(output.block(0).values, reference(tensor.block(0).values))
    assert torch.allclose(output.block(1).values, tensor.block(1).values)


def test_extra_repr():
    module = _LayerNorm(in_features=3, eps=1e-3, elementwise_affine=False)
    assert repr(module) == "_LayerNorm(eps=0.001, elementwise_affine=False)"


def test_gradients_error():
    tensor = random_single_block_no_components_tensor_map(use_torch=True)

    message = (
        "Gradients not supported. Please use metatensor.remove_gradients\\(\\) "
        "before using this module"
    )
    module = LayerNorm(in_keys=tensor.keys, in_features=2)
    with pytest.raises(ValueError, match=message):
        module(tensor)

    module = InvariantLayerNorm(
        in_keys=tensor.keys, in_features=2, invariant_keys=tensor.keys
    )
    with pytest.raises(ValueError, match=message):
        module(tensor)
