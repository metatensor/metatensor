import os

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels, TensorBlock, TensorMap


DATA_ROOT = os.path.join(os.path.dirname(__file__), "data")


def test_self_solve_no_gradients():
    block_1 = TensorBlock(
        values=np.array([[1, 2], [3, 5]]),
        samples=Labels(["s"], np.array([[0], [2]])),
        components=[],
        properties=Labels.range("p", 2),
    )
    block_2 = TensorBlock(
        values=np.array([[1, 2], [3, 5]]),
        samples=Labels(["s"], np.array([[0], [2]])),
        components=[],
        properties=Labels.range("p", 2),
    )
    block_3 = TensorBlock(
        values=np.array([[1], [2]]),
        samples=Labels(["s"], np.array([[0], [2]])),
        components=[],
        properties=Labels(["p"], np.array([[0]])),
    )
    block_4 = TensorBlock(
        values=np.array([[2], [4]]),
        samples=Labels(["s"], np.array([[0], [2]])),
        components=[],
        properties=Labels(["p"], np.array([[0]])),
    )
    keys = Labels(names=["key_1", "key_2"], values=np.array([[0, 0], [1, 0]]))
    X = TensorMap(keys, [block_1, block_2])
    Y = TensorMap(keys, [block_3, block_4])
    w = mts.solve(X, Y)

    assert w.keys == X.keys
    assert np.allclose(w.block(0).values, np.array([-1.0, 1.0]), rtol=1e-13)
    assert np.allclose(w.block(1).values, np.array([-2.0, 2.0]), rtol=1e-7)
    for key, block_w in w.items():
        assert block_w.samples == Y.block(key).properties
        assert block_w.properties == X.block(key).properties

    Ydot = mts.dot(X, w)
    assert mts.allclose(Ydot, Y)


def test_errors():
    X = TensorBlock(
        values=np.array([[1.0, 2.0], [3.0, 5.0]]),
        samples=Labels.range("s", 2),
        components=[],
        properties=Labels.range("p", 2),
    )
    Y = TensorBlock(
        values=np.array([[1.0], [2.0]]),
        samples=Labels(["s"], np.array([[1], [0]])),
        components=[],
        properties=Labels.range("y", 1),
    )
    keys = Labels.range("key", 1)

    message = "X and Y blocks in `solve` should have the same samples in the same order"
    with pytest.raises(ValueError, match=message):
        mts.solve(TensorMap(keys, [X.copy()]), TensorMap(keys, [Y]))

    Y = TensorBlock(
        values=np.array([[1.0], [2.0]]),
        samples=Labels.range("s", 2),
        components=[],
        properties=Labels.range("y", 1),
    )
    X.add_gradient(
        "g",
        TensorBlock(
            values=np.array([[1.0, 1.0]]),
            samples=Labels.range("sample", 1),
            components=[],
            properties=Labels.range("p", 2),
        ),
    )
    message = "`solve` does not support gradients"
    with pytest.raises(ValueError, match=message):
        mts.solve(TensorMap(keys, [X]), TensorMap(keys, [Y]))
