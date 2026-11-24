"""
Check that operations give the same results with numpy and torch arrays.

The other tests in this directory check the results of the operations with numpy
arrays. Here, we run the same operations on torch arrays, and check that the results
are the same as with numpy, and that they are stored in torch arrays.
"""

import os

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels, TensorBlock, TensorMap

from . import _tests_utils


torch = pytest.importorskip("torch")

DATA_ROOT = os.path.join(os.path.dirname(__file__), "data")


def create_inputs(array_backend):
    """Create all the inputs used by the operations below with the given backend"""

    def labels(names, values):
        return Labels(names, np.array(values)).to(array_backend=array_backend)

    def tensor_map(values):
        blocks = []
        for block_values in values:
            block_values = np.array(block_values, dtype=np.float64)
            blocks.append(
                TensorBlock(
                    values=block_values,
                    samples=Labels.range("s", block_values.shape[0]),
                    components=[],
                    properties=Labels.range("p", block_values.shape[1]),
                )
            )
        keys = Labels.range("key", len(blocks))
        return TensorMap(keys, blocks).to(array_backend=array_backend)

    return {
        "labels": labels,
        "tensor": _tests_utils.tensor().to(array_backend=array_backend),
        "power_spectrum": mts.load(
            os.path.join(DATA_ROOT, "qm7-power-spectrum.mts"),
            array_backend=array_backend,
        ),
        "spherical_expansion": mts.load(
            os.path.join(DATA_ROOT, "qm7-spherical-expansion.mts"),
            array_backend=array_backend,
        ),
        # inputs for solve & lstsq
        "X_square": tensor_map([[[1, 2], [3, 5]], [[2, 1], [1, 3]]]),
        "Y_square": tensor_map([[[1], [2]], [[3], [1]]]),
        "X": tensor_map([[[1, 2], [3, 4], [5, 6]]]),
        "Y": tensor_map([[[23], [53], [83]]]),
    }


def assert_same(expected, result):
    """
    Check that ``result`` (computed with torch arrays) is the same as ``expected``
    (computed with numpy arrays)
    """
    if isinstance(expected, TensorMap):
        assert isinstance(result.keys.values, torch.Tensor)
        for block in result:
            assert isinstance(block.values, torch.Tensor)

        result = result.to(array_backend="numpy")
        mts.allclose_raise(result, expected, rtol=1e-10, atol=1e-10)
    elif isinstance(expected, TensorBlock):
        assert isinstance(result.values, torch.Tensor)
        result = result.to(array_backend="numpy")
        mts.allclose_block_raise(result, expected, rtol=1e-10, atol=1e-10)
    elif isinstance(expected, Labels):
        assert isinstance(result.values, torch.Tensor)
        assert result.to(array_backend="numpy") == expected
    elif isinstance(expected, np.ndarray):
        assert isinstance(result, torch.Tensor)
        np.testing.assert_allclose(result.numpy(), expected)
    elif isinstance(expected, (list, tuple)):
        assert len(result) == len(expected)
        for expected_item, result_item in zip(expected, result, strict=True):
            assert_same(expected_item, result_item)
    else:
        assert result == expected


OPERATIONS = {
    # arithmetic
    "abs": lambda d: mts.abs(mts.subtract(d["tensor"], 2.5)),
    "add": lambda d: mts.add(d["tensor"], mts.multiply(d["tensor"], 3.0)),
    "add-scalar": lambda d: mts.add(d["tensor"], 3.0),
    "subtract": lambda d: mts.subtract(d["tensor"], mts.multiply(d["tensor"], 3.0)),
    "subtract-scalar": lambda d: mts.subtract(d["tensor"], 3.0),
    "multiply": lambda d: mts.multiply(d["tensor"], mts.add(d["tensor"], 1.0)),
    "multiply-scalar": lambda d: mts.multiply(d["tensor"], 3.0),
    "divide": lambda d: mts.divide(d["tensor"], mts.add(d["tensor"], 1.0)),
    "divide-scalar": lambda d: mts.divide(d["tensor"], 3.0),
    "pow": lambda d: mts.pow(d["tensor"], 3),
    # linear algebra
    "dot": lambda d: mts.dot(
        d["power_spectrum"], mts.remove_gradients(d["power_spectrum"])
    ),
    "solve": lambda d: mts.solve(d["X_square"], d["Y_square"]),
    "lstsq": lambda d: mts.lstsq(d["X"], d["Y"], rcond=1e-13),
    # creation
    "zeros_like": lambda d: mts.zeros_like(d["tensor"]),
    "ones_like": lambda d: mts.ones_like(d["tensor"], gradients="g"),
    "empty_like": lambda d: mts.equal_metadata(
        mts.empty_like(d["tensor"]), d["tensor"]
    ),
    "random_uniform_like": lambda d: mts.equal_metadata(
        mts.random_uniform_like(d["tensor"]), d["tensor"]
    ),
    "block_from_array": lambda d: mts.block_from_array(
        d["power_spectrum"].block(0).values, sample_names=["a"], property_names=["b"]
    ),
    "block_from_array-default-names": lambda d: mts.block_from_array(
        d["spherical_expansion"].block(0).values
    ),
    "one_hot": lambda d: mts.one_hot(
        d["labels"](["a"], [[0], [2], [1]]),
        d["labels"](["a"], [[0], [1], [2]]),
    ),
    # utilities
    "detach": lambda d: mts.detach(d["tensor"]),
    "remove_gradients": lambda d: mts.remove_gradients(d["tensor"]),
    "make_contiguous": lambda d: mts.make_contiguous(d["tensor"]),
    "is_contiguous": lambda d: mts.is_contiguous(d["tensor"]),
    "allclose": lambda d: mts.allclose(d["tensor"], mts.add(d["tensor"], 1e-14)),
    "equal": lambda d: mts.equal(d["tensor"], d["tensor"]),
    "equal_metadata": lambda d: mts.equal_metadata(d["tensor"], d["tensor"]),
    # blocks manipulation
    "drop_blocks": lambda d: mts.drop_blocks(
        d["tensor"], d["labels"](["key_1", "key_2"], [[0, 0], [2, 3]])
    ),
    "drop_empty_blocks": lambda d: mts.drop_empty_blocks(
        mts.slice(d["tensor"], "samples", d["labels"](["s"], [[0]]))
    ),
    "filter_blocks": lambda d: mts.filter_blocks(
        d["tensor"], d["labels"](["key_1", "key_2"], [[0, 0], [2, 3]])
    ),
    "join-samples": lambda d: mts.join(
        [d["tensor"], d["tensor"]], "samples", add_dimension="tensor"
    ),
    "join-properties": lambda d: mts.join(
        [d["tensor"], d["tensor"]], "properties", add_dimension="tensor"
    ),
    "join_blocks": lambda d: mts.join_blocks(
        [d["tensor"].block(0), d["tensor"].block(0)], "samples", add_dimension="block"
    ),
    "slice-samples": lambda d: mts.slice(
        d["tensor"], "samples", d["labels"](["s"], [[0], [2], [5]])
    ),
    "slice-properties": lambda d: mts.slice(
        d["tensor"], "properties", d["labels"](["p"], [[0], [5]])
    ),
    "split": lambda d: mts.split(
        d["tensor"],
        "samples",
        [d["labels"](["s"], [[0], [2]]), d["labels"](["s"], [[1], [3], [5]])],
    ),
    "sort": lambda d: mts.sort(d["tensor"]),
    "sort-descending": lambda d: mts.sort(d["tensor"], descending=True),
    "sort-qm7": lambda d: mts.sort(d["spherical_expansion"], descending=True),
    # reductions
    "sum_over_samples": lambda d: mts.sum_over_samples(
        d["spherical_expansion"], "atom"
    ),
    "mean_over_samples": lambda d: mts.mean_over_samples(d["power_spectrum"], "atom"),
    "std_over_samples": lambda d: mts.std_over_samples(d["power_spectrum"], "atom"),
    "var_over_samples": lambda d: mts.var_over_samples(d["power_spectrum"], "atom"),
    "sum_over_properties": lambda d: mts.sum_over_properties(
        d["power_spectrum"], "n_1"
    ),
    "mean_over_properties": lambda d: mts.mean_over_properties(
        d["power_spectrum"], "n_1"
    ),
    "std_over_properties": lambda d: mts.std_over_properties(
        d["power_spectrum"], "n_1"
    ),
    "var_over_properties": lambda d: mts.var_over_properties(
        d["power_spectrum"], "n_1"
    ),
    # metadata
    "unique_metadata": lambda d: mts.unique_metadata(
        d["power_spectrum"], "samples", "system"
    ),
    "unique_metadata-gradient": lambda d: mts.unique_metadata(
        d["power_spectrum"], "samples", ["atom"], gradient="positions"
    ),
    "insert_dimension": lambda d: mts.insert_dimension(
        d["tensor"], "samples", 0, "new", 3
    ),
    "append_dimension": lambda d: mts.append_dimension(
        d["tensor"], "keys", "new", d["tensor"].keys.column("key_1")
    ),
    "permute_dimensions": lambda d: mts.permute_dimensions(d["tensor"], "keys", [1, 0]),
    "remove_dimension": lambda d: mts.remove_dimension(
        mts.append_dimension(d["tensor"], "properties", "new", 1), "properties", "new"
    ),
    "rename_dimension": lambda d: mts.rename_dimension(
        d["tensor"], "keys", "key_1", "new"
    ),
}


@pytest.mark.parametrize("operation", OPERATIONS.keys())
def test_same_results(operation):
    function = OPERATIONS[operation]

    expected = function(create_inputs("numpy"))
    result = function(create_inputs("torch"))

    assert_same(expected, result)


def test_requires_grad():
    tensor = _tests_utils.tensor().to(array_backend="torch")

    result = mts.requires_grad(tensor)
    for block in result:
        assert block.values.requires_grad

    message = "setting `requires_grad=True` again on a Tensor will detach the Tensor"
    with pytest.warns(UserWarning, match=message):
        mts.requires_grad(result)

    result = mts.detach(result)
    for block in result:
        assert not block.values.requires_grad

    message = "`requires_grad=True` does nothing for numpy arrays"
    with pytest.warns(UserWarning, match=message):
        mts.requires_grad(_tests_utils.tensor())


@pytest.mark.parametrize("n_dimensions", range(1, 10))
@pytest.mark.parametrize("descending", [False, True])
def test_sort_many_dimensions(n_dimensions, descending):
    # the torch implementation of sorting has different code paths depending on the
    # number of dimensions in the labels
    rng = np.random.default_rng(n_dimensions)
    samples = np.unique(rng.integers(0, 3, size=(20, n_dimensions)), axis=0)
    rng.shuffle(samples)

    block = TensorBlock(
        values=rng.random((len(samples), 2)),
        samples=Labels([f"s_{i}" for i in range(n_dimensions)], samples),
        components=[],
        properties=Labels.range("p", 2),
    )

    expected = mts.sort_block(block, descending=descending)
    result = mts.sort_block(block.to(array_backend="torch"), descending=descending)
    assert_same(expected, result)
