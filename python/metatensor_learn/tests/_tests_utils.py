"""Utilities for testing metatensor-learn."""

import os
from functools import partial

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels, TensorBlock, TensorMap


torch = pytest.importorskip("torch")

from metatensor.learn.data import Dataset, IndexedDataset  # noqa E402


def random_single_block_no_components_tensor_map(use_torch):
    """Create a dummy tensor map to be used in tests."""

    if use_torch:
        create_random_array = partial(torch.rand, device="cpu", dtype=torch.float32)
        create_array = torch.tensor
    else:
        create_random_array = np.random.rand
        create_array = np.array

    block = TensorBlock(
        values=create_random_array(4, 2),
        samples=Labels(
            ["sample", "system"],
            create_array([[0, 0], [1, 1], [2, 2], [3, 3]]),
        ),
        components=[],
        properties=Labels(["properties"], create_array([[0], [1]])),
    )
    positions_gradient = TensorBlock(
        values=create_random_array(7, 3, 2),
        samples=Labels(
            ["sample", "system", "atom"],
            create_array(
                [
                    [0, 0, 1],
                    [0, 0, 2],
                    [1, 1, 0],
                    [1, 1, 1],
                    [1, 1, 2],
                    [2, 2, 0],
                    [3, 3, 0],
                ]
            ),
        ),
        components=[Labels(["direction"], create_array([[0], [1], [2]]))],
        properties=block.properties,
    )
    block.add_gradient("positions", positions_gradient)

    cell_gradient = TensorBlock(
        values=create_random_array(4, 6, 2),
        samples=Labels(
            ["sample", "system"],
            create_array([[0, 0], [1, 1], [2, 2], [3, 3]]),
        ),
        components=[
            Labels(
                ["voigt_index"],
                create_array([[0], [1], [2], [3], [4], [5]]),
            )
        ],
        properties=block.properties,
    )
    block.add_gradient("cell", cell_gradient)

    return TensorMap(Labels(["_"], create_array([[0]])), [block])


def equivariant_tensor_map():
    """
    Create a tensor map with one invariant (``o3_lambda=0, o3_sigma=1``) and one
    covariant (``o3_lambda=1, o3_sigma=1``) block, using torch arrays.
    """
    block_1 = TensorBlock(
        values=torch.randn(2, 1, 3, dtype=torch.float64),
        samples=Labels(["system", "atom"], torch.tensor([[0, 0], [0, 1]])),
        components=[Labels(["o3_mu"], torch.tensor([[0]]))],
        properties=Labels(["properties"], torch.tensor([[0], [1], [2]])),
    )

    block_2 = TensorBlock(
        values=torch.randn(2, 3, 3, dtype=torch.float64),
        samples=Labels(["system", "atom"], torch.tensor([[0, 0], [0, 1]])),
        components=[Labels(["o3_mu"], torch.tensor([[-1], [0], [1]]))],
        properties=Labels(["properties"], torch.tensor([[3], [4], [5]])),
    )

    keys = Labels(
        names=["o3_lambda", "o3_sigma"],
        values=torch.tensor([[0, 1], [1, 1]]),
    )

    return TensorMap(keys, [block_1, block_2])


def tensor(sample_indices):
    """A dummy tensor map to be used in tests"""
    n_blocks = 20
    blocks = []
    for _ in range(n_blocks):
        block = TensorBlock(
            values=np.full((len(sample_indices), 1, 1), 1.0),
            samples=Labels(
                ["sample_index", "foo"], np.array([[s, 0] for s in sample_indices])
            ),
            components=[Labels(["c"], np.array([[0]]))],
            properties=Labels(["p"], np.array([[0]])),
        )
        block.add_gradient(
            parameter="g",
            gradient=TensorBlock(
                samples=Labels(["sample", "g"], np.array([[0, -2], [2, 3]])),
                values=np.full((2, 1, 1), 11.0),
                components=block.components,
                properties=block.properties,
            ),
        )
        blocks.append(block)

    keys = Labels(
        names=["key_1", "key_2"],
        values=np.array([[0, 2 * b] for b in range(n_blocks)]),
    )

    return TensorMap(keys, blocks)


def generate_data(sample_indices):
    """
    Generates data sliced according to sample index "sample". Saves them to disk
    and returns them in memory along with the sample indices.

    The data items are: input (featomic SphericalExpansion), output (ones like
    input), and auxiliary (zeros like input). Each is sliced to a structure
    index A = {0, ..., 99}
    """
    input = tensor(sample_indices)
    output = mts.ones_like(input)
    auxiliary = mts.zeros_like(input)

    # Slice to per-structure TensorMaps
    inputs, outputs, auxiliaries = [], [], []
    for A in sample_indices:
        input_A = mts.slice(
            input,
            "samples",
            selection=Labels(
                names=["sample_index"], values=np.array([A]).reshape(-1, 1)
            ),
        )
        output_A = mts.slice(
            output,
            "samples",
            selection=Labels(
                names=["sample_index"], values=np.array([A]).reshape(-1, 1)
            ),
        )
        auxiliary_A = mts.slice(
            auxiliary,
            "samples",
            selection=Labels(
                names=["sample_index"], values=np.array([A]).reshape(-1, 1)
            ),
        )
        # Store in memory
        inputs.append(input_A)
        outputs.append(output_A)
        auxiliaries.append(auxiliary_A)

        # Save to disk
        if not os.path.exists(f"{A}"):
            os.mkdir(f"{A}")
        mts.save(f"{A}/input.mts", input_A)
        mts.save(f"{A}/output.mts", output_A)
        mts.save(f"{A}/auxiliary.mts", auxiliary_A)

    return inputs, outputs, auxiliaries


def load_tensor_map(sample_index: int, filename: str):
    """
    Loads a TensorMap for a given sample indexed by `sample_index` from disk and
    converts it to a torch tensor.
    """
    path = os.path.join(f"{sample_index}/{filename}.mts")

    tensor = mts.io.load_custom_array(path, create_array=mts.io.create_torch_array)
    return tensor


def dataset_in_mem(sample_indices):
    """Create a dataset with everything in memory"""
    inputs, outputs, auxiliaries = generate_data(range(len(sample_indices)))
    return Dataset(
        size=len(sample_indices),
        input=inputs,
        output=outputs,
        auxiliary=auxiliaries,
    )


def dataset_on_disk(sample_indices):
    """Create a dataset with everything on disk"""
    _ = generate_data(range(len(sample_indices)))
    return Dataset(
        size=len(sample_indices),
        input=partial(load_tensor_map, filename="input"),
        output=partial(load_tensor_map, filename="output"),
        auxiliary=partial(load_tensor_map, filename="auxiliary"),
    )


def dataset_mixed_mem_disk(sample_indices):
    """Create a dataset with the inputs and outputs in memory, but auxiliaries
    on disk"""
    inputs, outputs, _ = generate_data(range(len(sample_indices)))
    return Dataset(
        size=len(sample_indices),
        input=inputs,
        output=outputs,
        auxiliary=partial(load_tensor_map, filename="auxiliary"),
    )


def indexed_dataset_in_mem(sample_indices):
    """Create an indexed dataset with everything in memory"""
    inputs, outputs, auxiliaries = generate_data(sample_indices)
    return IndexedDataset(
        sample_id=sample_indices,
        input=inputs,
        output=outputs,
        auxiliary=auxiliaries,
    )


def indexed_dataset_on_disk(sample_indices):
    """Create an indexed dataset with everything on disk"""
    _ = generate_data(sample_indices)
    return IndexedDataset(
        sample_id=sample_indices,
        input=partial(load_tensor_map, filename="input"),
        output=partial(load_tensor_map, filename="output"),
        auxiliary=partial(load_tensor_map, filename="auxiliary"),
    )


def indexed_dataset_mixed_mem_disk(sample_indices):
    """
    Create an indexed dataset with the inputs and outputs in memory, but auxiliaries
    on disk
    """
    inputs, outputs, _ = generate_data(sample_indices)
    return IndexedDataset(
        sample_id=sample_indices,
        input=inputs,
        output=outputs,
        auxiliary=partial(load_tensor_map, filename="auxiliary"),
    )


def check_labels_state_dict(entry):
    """
    Check that a serialized :py:class:`metatensor.Labels` entry in ``_extra_state`` has
    the expected structure: a 3-tuple of ``("metatensor.Labels", data: bytes,
    device_marker: Tensor)``.

    :param entry: the value stored under a sub-key of ``_extra_state``
    """
    assert isinstance(entry, tuple), f"expected tuple, got {type(entry).__name__}"
    assert len(entry) == 3, f"expected 3-tuple, got {len(entry)}"
    assert entry[0] == "metatensor.Labels"
    assert isinstance(entry[1], bytes)
    assert isinstance(entry[2], torch.Tensor)
    assert len(entry[2]) == 0


def can_use_mps_backend():
    return (
        # Github Actions M1 runners don't have a GPU accessible
        os.environ.get("GITHUB_ACTIONS") is None
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
        and torch.__version__ >= "2.8.0"
    )
