import os

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels


torch = pytest.importorskip("torch")

from metatensor.learn.nn import InvariantSiLU, SiLU  # noqa: E402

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


def test_equivariance(tensor, wigner_d_real):
    """
    Tests that application of an invariant ReLU layer is equivariant to O3
    transformation of the input.
    """
    # Define input and rotated input
    x = tensor
    Rx = wigner_d_real.transform_tensormap_o3(x)

    # Define the EquiLayerNorm module
    f = InvariantSiLU(
        in_keys=x.keys,
        invariant_keys=Labels(
            ["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1)
        ),
    )

    # Pass both through the linear layer
    Rfx = wigner_d_real.transform_tensormap_o3(f(x))  # R . f(x)
    fRx = f(Rx)  # f(R . x)

    assert mts.allclose(fRx, Rfx, atol=1e-10, rtol=1e-10)


def test_state_dict_structure():
    """
    Checks the exact structure (keys + metatensor tags) of ``SiLU`` and
    ``InvariantSiLU`` state_dicts to guard against regressions.
    """
    keys = Labels(
        names=["o3_lambda", "o3_sigma"],
        values=np.array([[0, 1], [1, 1]]),
    )
    invariant_keys = Labels(["o3_lambda"], np.array([0], dtype=np.int64).reshape(-1, 1))

    # --- SiLU ---
    module = SiLU(in_keys=keys)
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])

    # --- InvariantSiLU ---
    module = InvariantSiLU(in_keys=keys, invariant_keys=invariant_keys)
    state_dict = module.state_dict()
    assert set(state_dict.keys()) == {
        "_mts_helper",
        "module_map._mts_helper",
        "_extra_state",
        "module_map._extra_state",
    }
    assert set(state_dict["_extra_state"].keys()) == set()
    assert set(state_dict["module_map._extra_state"].keys()) == {"_in_keys"}
    check_labels_state_dict(state_dict["module_map._extra_state"]["_in_keys"])


def test_forward():
    tensor = equivariant_tensor_map()
    module = SiLU(in_keys=tensor.keys)
    output = module(tensor)

    for block, output_block in zip(tensor.blocks(), output.blocks(), strict=True):
        assert torch.allclose(
            output_block.values, torch.nn.functional.silu(block.values)
        )


def test_default_invariant_keys():
    tensor = equivariant_tensor_map()
    module = InvariantSiLU(in_keys=tensor.keys)
    output = module(tensor)

    # the first block is invariant, the second one is covariant
    assert torch.allclose(
        output.block(0).values, torch.nn.functional.silu(tensor.block(0).values)
    )
    assert torch.allclose(output.block(1).values, tensor.block(1).values)


def test_gradients_error():
    tensor = random_single_block_no_components_tensor_map(use_torch=True)

    message = (
        "Gradients not supported. Please use metatensor.remove_gradients\\(\\) "
        "before using this module"
    )
    with pytest.raises(ValueError, match=message):
        SiLU(in_keys=tensor.keys)(tensor)

    module = InvariantSiLU(in_keys=tensor.keys, invariant_keys=tensor.keys)
    with pytest.raises(ValueError, match=message):
        module(tensor)
