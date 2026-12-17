import os

import numpy as np
import pytest

import metatensor
import metatensor.torch as mts


TENSOR_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "metatensor_operations",
    "tests",
    "data",
    "qm7-power-spectrum.mts",
)


@pytest.mark.parametrize("reduction", ["sum", "mean", "std", "var"])
def test_reduce_over_properties(reduction):
    tensor = mts.load(TENSOR_PATH)
    assert tensor.property_names == ["l", "n_1", "n_2"]

    reduced = getattr(mts, f"{reduction}_over_properties")(tensor, "n_1")
    assert reduced.property_names == ["l", "n_2"]

    # compare with the results of metatensor-operations using numpy arrays
    reference = metatensor.load(TENSOR_PATH)
    reference = getattr(metatensor, f"{reduction}_over_properties")(reference, "n_1")

    for i in range(len(reference)):
        block = reduced.block_by_id(i)
        expected = reference.block_by_id(i)
        np.testing.assert_allclose(block.values.numpy(), expected.values)

        assert sorted(block.gradients_list()) == sorted(expected.gradients_list())
        for parameter in expected.gradients_list():
            np.testing.assert_allclose(
                block.gradient(parameter).values.numpy(),
                expected.gradient(parameter).values,
            )
