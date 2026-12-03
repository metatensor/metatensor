import copy
import sys

import numpy as np
import pytest
import torch
from numpy.testing import assert_equal

from metatensor import Labels, MetatensorError, TensorBlock, TensorMap

from . import _tests_utils


AVAILABLE_DEVICES = [("cpu", "numpy")]
AVAILABLE_DEVICES.append(("cpu", "torch"))
if torch.cuda.is_available():
    AVAILABLE_DEVICES.append(("cuda:0", "torch"))
if _tests_utils.can_use_mps_backend():
    AVAILABLE_DEVICES.append(("mps", "torch"))


@pytest.fixture
def tensor():
    return _tests_utils.tensor()


@pytest.fixture
def large_tensor():
    return _tests_utils.large_tensor()


@pytest.fixture
def tensor_different_properties():
    tensor = _tests_utils.tensor()
    # modify the existing tensor fixture to create a situation where the blocks to merge
    # will have different properties

    block_4 = tensor.block(3)

    assert len(block_4.properties) == 1
    new_properties = Labels(
        names=block_4.properties.names,
        values=np.array([[1], [2], [3], [4], [5]]),
    )

    new_values = np.zeros((4, 3, 5))
    new_values[:, :, 0] = block_4.values[:, :, 0]
    new_values[:, :, 1:] = 5.0

    new_block_4 = TensorBlock(
        values=new_values,
        samples=block_4.samples,
        components=block_4.components,
        properties=new_properties,
    )

    gradient = block_4.gradient("g")
    new_grad_values = np.zeros((gradient.values.shape[0], 3, 5))
    new_grad_values[:, :, 0] = gradient.values[:, :, 0]
    new_grad_values[:, :, 1:] = 6.0

    new_gradient = TensorBlock(
        values=new_grad_values,
        samples=gradient.samples,
        components=gradient.components,
        properties=new_properties,
    )
    new_block_4.add_gradient("g", new_gradient)

    blocks = [b.copy() for b in tensor.blocks()]
    blocks[3] = new_block_4

    return TensorMap(tensor.keys, blocks)


def test_constructor_errors():
    block = TensorBlock(
        values=np.full((3, 1, 1), 1.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[Labels(["c"], np.array([[0]]))],
        properties=Labels(["p"], np.array([[0]])),
    )
    keys = Labels.single()

    # this works
    _ = TensorMap(keys, [block])

    message = "`keys` must be metatensor Labels, not <class 'str'>"
    with pytest.raises(TypeError, match=message):
        TensorMap("keys", [block])

    message = "`blocks` elements must be metatensor TensorBlock, not <class 'str'>"
    with pytest.raises(TypeError, match=message):
        TensorMap(keys, ["block"])


def test_deep_copy():
    # Do not use a fixture here because we want exactly one reference in the copy test.
    tensor = _tests_utils.tensor()
    tensor.set_info("creator", "unit test")
    # Using TensorMap.copy
    clone = tensor.copy()
    block_1_values_id = id(tensor.block(0).values)

    # We should have exactly 2 references to the object: one in this function,
    # and one passed to `sys.getrefcount`
    if sys.version_info >= (3, 14):
        # Python 3.14 has an optimization to avoid temporary references
        assert sys.getrefcount(tensor) == 1
    else:
        assert sys.getrefcount(tensor) == 2

    del tensor

    assert id(clone.block(0).values) != block_1_values_id
    assert_equal(clone.block(0).values, np.full((3, 1, 1), 1.0))

    assert clone.info() == {"creator": "unit test"}

    # Using copy.deepcopy
    other_clone = copy.deepcopy(clone)
    block_1_values_id = id(clone.block(0).values)

    del clone

    assert id(other_clone.block(0).values) != block_1_values_id
    assert_equal(other_clone.block(0).values, np.full((3, 1, 1), 1.0))
    assert other_clone.info() == {"creator": "unit test"}


def test_shallow_copy():
    # Do not use a fixture here because we want exactly on reference in the copy test.
    tensor = _tests_utils.tensor()
    tensor.set_info("creator", "unit test")
    # Using TensorMap.copy
    clone = tensor.copy(deep=False)
    block_1_values_id = id(tensor.block(0).values)

    # We should have exactly 2 references to the object: one in this function,
    # and one passed to `sys.getrefcount`
    if sys.version_info >= (3, 14):
        # Python 3.14 has an optimization to avoid temporary references
        assert sys.getrefcount(tensor) == 1
    else:
        assert sys.getrefcount(tensor) == 2

    del tensor

    # The values should have the same id
    assert id(clone.block(0).values) == block_1_values_id
    assert_equal(clone.block(0).values, np.full((3, 1, 1), 1.0))

    assert clone.info() == {"creator": "unit test"}

    # Using copy.copy
    other_clone = copy.copy(clone)

    del clone

    assert id(other_clone.block(0).values) == block_1_values_id
    assert_equal(other_clone.block(0).values, np.full((3, 1, 1), 1.0))
    assert other_clone.info() == {"creator": "unit test"}


def test_keys(tensor):
    assert tensor.keys.names == ["key_1", "key_2"]
    assert len(tensor.keys) == 4
    assert len(tensor) == 4
    assert tuple(tensor.keys[0]) == (0, 0)
    assert tuple(tensor.keys[1]) == (1, 0)
    assert tuple(tensor.keys[2]) == (2, 2)
    assert tuple(tensor.keys[3]) == (2, 3)


def test_print(tensor):
    """
    Test routine for the print function of the TensorBlock.
    It compare the results with those in a file.
    """
    expected = """TensorMap with 4 blocks
    keys: [key_1, key_2]
    blocks:
       0  0   => TensorBlock with shape (3, 1, 1)
       1  0   => TensorBlock with shape (3, 1, 3)
       2  2   => TensorBlock with shape (4, 3, 1)
       2  3   => TensorBlock with shape (4, 3, 1)"""
    assert expected == repr(tensor)
    assert expected == str(tensor)


def test_print_large(large_tensor):
    expected = """TensorMap with 12 blocks
    keys: [key_1, key_2]
    blocks:
       0  0   => TensorBlock with shape (3, 1, 1)
       1  0   => TensorBlock with shape (3, 1, 3)
       2  2   => TensorBlock with shape (4, 3, 1)
       2  3   => TensorBlock with shape (4, 3, 1)
       0  4   => TensorBlock with shape (4, 3, 1)
       1  4   => TensorBlock with shape (4, 3, 1)
       2  4   => TensorBlock with shape (4, 3, 1)
             ..."""
    assert expected == str(large_tensor)

    expected = """TensorMap with 12 blocks
    keys: [key_1, key_2]
    blocks:
       0  0   => TensorBlock with shape (3, 1, 1)
       1  0   => TensorBlock with shape (3, 1, 3)
       2  2   => TensorBlock with shape (4, 3, 1)
       2  3   => TensorBlock with shape (4, 3, 1)
       0  4   => TensorBlock with shape (4, 3, 1)
       1  4   => TensorBlock with shape (4, 3, 1)
       2  4   => TensorBlock with shape (4, 3, 1)
       3  4   => TensorBlock with shape (4, 3, 1)
       0  5   => TensorBlock with shape (4, 3, 1)
       1  5   => TensorBlock with shape (4, 3, 1)
       2  5   => TensorBlock with shape (4, 3, 1)
       3  5   => TensorBlock with shape (4, 3, 1)"""
    assert expected == repr(large_tensor)

    expected = """TensorMap with 12 blocks
    keys: [key_1, key_2]
    blocks:
       0  0   => TensorBlock with shape (3, 1, 1)
       1  0   => TensorBlock with shape (3, 1, 3)
       2  2   => TensorBlock with shape (4, 3, 1)
       2  3   => TensorBlock with shape (4, 3, 1)
       0  4   => TensorBlock with shape (4, 3, 1)
       1  4   => TensorBlock with shape (4, 3, 1)
       2  4   => TensorBlock with shape (4, 3, 1)
       3  4   => TensorBlock with shape (4, 3, 1)
             ..."""
    assert expected == large_tensor.print(8)


def test_labels_names(tensor):
    assert tensor.sample_names == ["s"]
    assert tensor.component_names == ["c"]
    assert tensor.property_names == ["p"]


def test_block(tensor):
    base_tensor = tensor.to(dtype=np.float32)
    for device, arrays in AVAILABLE_DEVICES:
        tensor = base_tensor.to(device=device, array_backend=arrays)

        def _values(block):
            values = block.values
            if torch is not None and isinstance(values, torch.Tensor):
                return values.cpu().numpy()
            return values

        # block by index
        block = tensor.block(2)
        assert_equal(_values(block), np.full((4, 3, 1), 3.0, dtype=np.float32))

        # block by index with __getitem__
        block = tensor[2]
        assert_equal(_values(block), np.full((4, 3, 1), 3.0, dtype=np.float32))

        # block by kwargs
        block = tensor.block(key_1=1, key_2=0)
        assert_equal(_values(block), np.full((3, 1, 3), 2.0, dtype=np.float32))

        # block by Label entry
        block = tensor.block(tensor.keys[0])
        assert_equal(_values(block), np.full((3, 1, 1), 1.0, dtype=np.float32))

        # block by Label entry with __getitem__
        block = tensor[tensor.keys[0]]
        assert_equal(_values(block), np.full((3, 1, 1), 1.0, dtype=np.float32))

        # block by Labels (single entry)
        if arrays == "torch":
            labels = Labels(
                names=["key_1", "key_2"],
                values=torch.tensor([[1, 0]], device=device),
            )
        else:
            labels = Labels(
                names=["key_1", "key_2"],
                values=np.array([[1, 0]]),
            )
        block = tensor.block(labels)
        assert_equal(_values(block), np.full((3, 1, 3), 2.0, dtype=np.float32))

        # block by dict
        block = tensor.block({"key_1": 2, "key_2": 3})
        assert_equal(_values(block), np.full((4, 3, 1), 4.0, dtype=np.float32))

        # 0 blocks matching criteria
        msg = r"couldn't find any block matching \(key_1=3\)"
        with pytest.raises(ValueError, match=msg):
            tensor.block(key_1=3)

        # more than one block matching criteria
        msg = (
            r"more than one block matched \(key_2=0\), use `TensorMap.blocks` "
            "to get all of them"
        )
        with pytest.raises(ValueError, match=msg):
            tensor.block(key_2=0)


def test_blocks(tensor):
    base_tensor = tensor.to(dtype=np.float32)
    for device, arrays in AVAILABLE_DEVICES:
        tensor = base_tensor.to(device=device, array_backend=arrays)

        def _values(block):
            values = block.values
            if torch is not None and isinstance(values, torch.Tensor):
                return values.cpu().numpy()
            return values

        # block by index
        blocks = tensor.blocks(2)
        assert len(blocks) == 1
        assert_equal(_values(blocks[0]), np.full((4, 3, 1), 3.0, dtype=np.float32))

        # block by kwargs
        blocks = tensor.blocks(key_1=1, key_2=0)
        assert len(blocks) == 1
        assert_equal(_values(blocks[0]), np.full((3, 1, 3), 2.0, dtype=np.float32))

        # more than one block
        blocks = tensor.blocks(key_2=0)
        assert len(blocks) == 2

        assert_equal(_values(blocks[0]), np.full((3, 1, 1), 1.0, dtype=np.float32))
        assert_equal(_values(blocks[1]), np.full((3, 1, 3), 2.0, dtype=np.float32))

        # 0 blocks matching criteria
        msg = "Couldn't find any block matching '\\(key_1=3\\)'"
        with pytest.raises(ValueError, match=msg):
            tensor.blocks(key_1=3)


def test_block_selection_errors(tensor):
    # numpy integers are accepted in addition to Python integers
    block = tensor.block({"key_1": np.int64(1), "key_2": np.int32(0)})
    assert_equal(block.values, np.full((3, 1, 3), 2.0))

    msg = "expected integer values in selection, got key_1=1.0 of type <class 'float'>"
    with pytest.raises(TypeError, match=msg):
        tensor.block({"key_1": 1.0})

    msg = (
        "expected integer values in selection, got key_1=1.0 of type "
        "<class 'numpy.float32'>"
    )
    with pytest.raises(TypeError, match=msg):
        tensor.block({"key_1": np.float32(1.0)})

    msg = "expected integer values in selection, got key_1=a of type <class 'str'>"
    with pytest.raises(TypeError, match=msg):
        tensor.block(key_1="a")

    msg = (
        "expected integer values in selection, got key_1=None of type "
        "<class 'NoneType'>"
    )
    with pytest.raises(TypeError, match=msg):
        tensor.block({"key_1": None})

    msg = "invalid type for block selection: <class 'list'>"
    with pytest.raises(TypeError, match=msg):
        tensor.block([1, 0])


def test_iter(tensor):
    expected = [
        ((0, 0), np.full((3, 1, 1), 1.0)),
        ((1, 0), np.full((3, 1, 3), 2.0)),
        ((2, 2), np.full((4, 3, 1), 3.0)),
        ((2, 3), np.full((4, 3, 1), 4.0)),
    ]

    for i, (key, block) in enumerate(tensor.items()):
        expected_key, expected_values = expected[i]

        assert tuple(key) == expected_key
        assert_equal(block.values, expected_values)

    for i, block in enumerate(tensor):
        _, expected_values = expected[i]

        assert_equal(block.values, expected_values)


def test_keys_to_properties(tensor):
    tensor = tensor.keys_to_properties("key_1")

    assert tensor.keys.names == ["key_2"]
    assert tuple(tensor.keys[0]) == (0,)
    assert tuple(tensor.keys[1]) == (2,)
    assert tuple(tensor.keys[2]) == (3,)

    # The new first block contains the old first two blocks merged
    block = tensor.block(0)
    assert tuple(block.samples[0]) == (0,)
    assert tuple(block.samples[1]) == (1,)
    assert tuple(block.samples[2]) == (2,)
    assert tuple(block.samples[3]) == (3,)
    assert tuple(block.samples[4]) == (4,)

    assert len(block.components), 1
    assert tuple(block.components[0][0]), (0,)

    assert block.properties.names == ["key_1", "p"]
    assert tuple(block.properties[0]) == (0, 0)
    assert tuple(block.properties[1]) == (1, 3)
    assert tuple(block.properties[2]) == (1, 4)
    assert tuple(block.properties[3]) == (1, 5)

    expected = np.array(
        [
            [[1.0, 2.0, 2.0, 2.0]],
            [[0.0, 2.0, 2.0, 2.0]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 2.0, 2.0, 2.0]],
            [[1.0, 0.0, 0.0, 0.0]],
        ]
    )
    assert_equal(block.values, expected)

    gradient = block.gradient("g")
    assert tuple(gradient.samples[0]) == (0, -2)
    assert tuple(gradient.samples[1]) == (0, 3)
    assert tuple(gradient.samples[2]) == (3, -2)
    assert tuple(gradient.samples[3]) == (4, 3)

    expected = np.array(
        [
            [[11.0, 12.0, 12.0, 12.0]],
            [[0.0, 12.0, 12.0, 12.0]],
            [[0.0, 12.0, 12.0, 12.0]],
            [[11.0, 0.0, 0.0, 0.0]],
        ]
    )
    assert_equal(gradient.values, expected)

    # The new second block contains the old third block
    block = tensor.block(1)
    assert block.properties.names == ["key_1", "p"]
    assert tuple(block.properties[0]) == (2, 0)

    assert_equal(block.values, np.full((4, 3, 1), 3.0))

    # The new third block contains the old fourth block
    block = tensor.block(2)
    assert block.properties.names == ["key_1", "p"]
    assert tuple(block.properties[0]) == (2, 0)

    assert_equal(block.values, np.full((4, 3, 1), 4.0))


def test_keys_to_samples(tensor):
    tensor = tensor.keys_to_samples("key_2", sort_samples=True)

    assert tensor.keys.names == ["key_1"]
    assert tuple(tensor.keys[0]) == (0,)
    assert tuple(tensor.keys[1]) == (1,)
    assert tuple(tensor.keys[2]) == (2,)

    # The first two blocks are not modified
    block = tensor.block(0)
    assert block.samples.names, ("s", "key_2")
    assert tuple(block.samples[0]) == (0, 0)
    assert tuple(block.samples[1]) == (2, 0)
    assert tuple(block.samples[2]) == (4, 0)

    assert_equal(block.values, np.full((3, 1, 1), 1.0))

    block = tensor.block(1)
    assert block.samples.names == ["s", "key_2"]
    assert tuple(block.samples[0]) == (0, 0)
    assert tuple(block.samples[1]) == (1, 0)
    assert tuple(block.samples[2]) == (3, 0)

    assert_equal(block.values, np.full((3, 1, 3), 2.0))

    # The new third block contains the old third and fourth blocks merged
    block = tensor.block(2)

    assert block.samples.names == ["s", "key_2"]
    assert tuple(block.samples[0]) == (0, 2)
    assert tuple(block.samples[1]) == (0, 3)
    assert tuple(block.samples[2]) == (1, 3)
    assert tuple(block.samples[3]) == (2, 3)
    assert tuple(block.samples[4]) == (3, 2)
    assert tuple(block.samples[5]) == (5, 3)
    assert tuple(block.samples[6]) == (6, 2)
    assert tuple(block.samples[7]) == (8, 2)

    expected = np.array(
        [
            [[3.0], [3.0], [3.0]],
            [[4.0], [4.0], [4.0]],
            [[4.0], [4.0], [4.0]],
            [[4.0], [4.0], [4.0]],
            [[3.0], [3.0], [3.0]],
            [[4.0], [4.0], [4.0]],
            [[3.0], [3.0], [3.0]],
            [[3.0], [3.0], [3.0]],
        ]
    )
    assert_equal(block.values, expected)

    gradient = block.gradient("g")
    assert gradient.samples.names == ["sample", "g"]
    assert tuple(gradient.samples[0]) == (1, 1)
    assert tuple(gradient.samples[1]) == (4, -2)
    assert tuple(gradient.samples[2]) == (5, 3)

    expected = np.array(
        [
            [[14.0], [14.0], [14.0]],
            [[13.0], [13.0], [13.0]],
            [[14.0], [14.0], [14.0]],
        ]
    )
    assert_equal(gradient.values, expected)


def test_keys_to_samples_unsorted(tensor):
    tensor = tensor.keys_to_samples("key_2", sort_samples=False)

    block = tensor.block(2)
    assert block.samples.names, ("s", "key_2")
    assert tuple(block.samples[0]) == (0, 2)
    assert tuple(block.samples[1]) == (3, 2)
    assert tuple(block.samples[2]) == (6, 2)
    assert tuple(block.samples[3]) == (8, 2)
    assert tuple(block.samples[4]) == (0, 3)
    assert tuple(block.samples[5]) == (1, 3)
    assert tuple(block.samples[6]) == (2, 3)
    assert tuple(block.samples[7]) == (5, 3)


def test_keys_to_samples_different_properties(tensor_different_properties):
    tensor = tensor_different_properties.keys_to_samples("key_2")

    block = tensor.block(key_1=2)
    assert block.properties == Labels(["p"], np.array([[0], [1], [2], [3], [4], [5]]))

    key_2_idx = block.samples.names.index("key_2")
    for i in range(len(block.samples)):
        key_2_val = block.samples[i][key_2_idx]

        if key_2_val == 2:
            # From block 2: should have value at p=0, and 0 at others
            assert np.allclose(block.values[i, :, 0], 3.0)
            assert np.allclose(block.values[i, :, 1], 0.0)
            assert np.allclose(block.values[i, :, 2], 0.0)
        elif key_2_val == 3:
            # From block 3: should have 0 at p=0, and values at others
            assert np.allclose(block.values[i, :, 0], 0.0)
            # Original values were 4.0 for the first property
            assert np.allclose(block.values[i, :, 1], 4.0)
            # We set 5.0 for the new property
            assert np.allclose(block.values[i, :, 2:], 5.0)

    # Check gradients
    gradient = block.gradient("g")
    assert gradient.properties.names == ["p"]
    assert len(gradient.properties) == 6

    for i in range(len(gradient.samples)):
        sample_id = gradient.samples[i][0]
        # check key_2 of the corresponding sample
        key_2_val = block.samples[sample_id][key_2_idx]

        if key_2_val == 2:
            # From block 2: gradient non-zero at p=0
            assert not np.allclose(gradient.values[i, :, 0], 0.0)
            assert np.allclose(gradient.values[i, :, 1], 0.0)
            assert np.allclose(gradient.values[i, :, 2:], 0.0)
        elif key_2_val == 3:
            # From block 3: gradient non-zero at p=1 and p=5
            assert np.allclose(gradient.values[i, :, 0], 0.0)
            assert not np.allclose(gradient.values[i, :, 1], 0.0)
            assert not np.allclose(gradient.values[i, :, 2:], 0.0)


def test_components_to_properties(tensor):
    tensor = tensor.components_to_properties("c")

    block = tensor.block(0)
    assert block.samples.names == ["s"]
    assert tuple(block.samples[0]) == (0,)
    assert tuple(block.samples[1]) == (2,)
    assert tuple(block.samples[2]) == (4,)

    assert block.components == []

    assert block.properties.names == ["c", "p"]
    assert tuple(block.properties[0]) == (0, 0)

    block = tensor.block(3)
    assert block.samples.names, ("s",)
    assert tuple(block.samples[0]) == (0,)
    assert tuple(block.samples[1]) == (1,)
    assert tuple(block.samples[2]) == (2,)
    assert tuple(block.samples[3]) == (5,)

    assert block.components == []

    assert block.properties.names == ["c", "p"]
    assert tuple(block.properties[0]) == (0, 0)
    assert tuple(block.properties[1]) == (1, 0)
    assert tuple(block.properties[2]) == (2, 0)

    # tensor with more than one component
    block = TensorBlock(
        values=np.full((3, 1, 4, 2, 1), 1.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[
            Labels(["c1"], np.array([[42]])),
            Labels(["c2"], np.array([[0], [1], [2], [3]])),
            Labels(["c3"], np.array([[-2], [-1]])),
        ],
        properties=Labels(["p"], np.array([[0]])),
    )

    tensor = TensorMap(Labels.single(), [block])

    one_c = tensor.components_to_properties("c2")
    assert one_c.block().properties == Labels(
        ["c2", "p"], np.array([(0, 0), (1, 0), (2, 0), (3, 0)])
    )

    two_c = one_c.components_to_properties("c1")
    assert two_c.block().properties == Labels(
        ["c1", "c2", "p"], np.array([(42, 0, 0), (42, 1, 0), (42, 2, 0), (42, 3, 0)])
    )

    two_c_direct = tensor.components_to_properties(["c2", "c1"])
    assert two_c.block().properties == two_c_direct.block().properties


def test_empty_tensor():
    empty_tensor = TensorMap(keys=Labels.empty(["key"]), blocks=[])

    assert empty_tensor.keys.names == ["key"]

    assert empty_tensor.sample_names == []
    assert empty_tensor.component_names == []
    assert empty_tensor.property_names == []

    # check the `blocks` function
    assert empty_tensor.blocks() == []

    assert empty_tensor.blocks(key=3) == []
    message = "invalid parameter: 'not_a_key' in selection is not part of these Labels"
    with pytest.raises(MetatensorError, match=message):
        empty_tensor.blocks(not_a_key=3)

    # check the `block` function
    message = "there are no blocks in this TensorMap"
    with pytest.raises(ValueError, match=message):
        assert empty_tensor.block()

    with pytest.raises(ValueError, match=message):
        empty_tensor.block(key=3)

    message = "invalid parameter: 'not_a_key' in selection is not part of these Labels"
    with pytest.raises(MetatensorError, match=message):
        empty_tensor.block(not_a_key=3)

    message = "block index out of bounds: we have 0 blocks but the index is 3"
    with pytest.raises(IndexError, match=message):
        empty_tensor.block(3)

    # check the `keys_to_xxx` function
    message = "invalid parameter: there are no keys to move in an empty TensorMap"
    with pytest.raises(MetatensorError, match=message):
        empty_tensor.keys_to_samples("key")

    with pytest.raises(MetatensorError, match=message):
        empty_tensor.keys_to_properties("key")


def test_different_device():
    block_meta = TensorBlock(
        values=torch.tensor([[3.0, 4.0]], device="meta"),
        samples=Labels("s", torch.tensor([[0]], device="meta"), assume_unique=True),
        components=[],
        properties=Labels(
            "p", torch.tensor([[0], [1]], device="meta"), assume_unique=True
        ),
    )

    message = (
        "invalid parameter: tried to build a TensorMap from keys and blocks on "
        "different devices: the keys are on 'CPU:0' while the blocks are on 'ExtDev:0'"
    )
    with pytest.raises(MetatensorError, match=message):
        _ = TensorMap(Labels.range("k", 1, array_backend="torch"), [block_meta.copy()])

    block_cpu = TensorBlock(
        values=torch.tensor([[3.0, 4.0]]),
        samples=Labels("s", torch.tensor([[0]])),
        components=[],
        properties=Labels("p", torch.tensor([[0], [1]])),
    )

    message = (
        "invalid parameter: invalid tensor map: got blocks on different "
        "devices, at least 'CPU:0' and 'ExtDev:0' were detected"
    )

    with pytest.raises(MetatensorError, match=message):
        _ = TensorMap(
            Labels.range("k", 2, array_backend="torch"), [block_cpu, block_meta]
        )


def test_different_origin():
    block_numpy = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    block_torch = TensorBlock(
        values=torch.tensor([[3.0, 4.0]]),
        samples=Labels.range("s", 1, array_backend="torch"),
        components=[],
        properties=Labels.range("p", 2, array_backend="torch"),
    )

    message = (
        "all blocks must have the same array backend as the keys, "
        "got 'torch' and 'numpy'"
    )

    with pytest.raises(ValueError, match=message):
        _ = TensorMap(Labels.range("k", 2), [block_numpy.copy(), block_torch.copy()])


def test_different_dtype():
    block_1 = TensorBlock(
        values=np.array([[3.0, 4.0]], dtype=np.float64),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )
    block_2 = TensorBlock(
        values=np.array([[3.0, 4.0]], dtype=np.float32),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    message = (
        "invalid parameter: invalid tensor map: got blocks with different "
        "dtypes, at least 'f64' and 'f32' were detected"
    )
    with pytest.raises(MetatensorError, match=message):
        _ = TensorMap(Labels.range("k", 2), [block_1, block_2])

    # dtypes that can not be represented with DLPack
    blocks = [
        TensorBlock(
            values=np.array([["a"]]),
            samples=Labels.range("s", 1),
            components=[],
            properties=Labels.range("p", 1),
        )
        for _ in range(2)
    ]

    message = "unsupported numpy dtype kind: 'U' \\(<U1\\)"
    with pytest.raises(ValueError, match=message):
        _ = TensorMap(Labels.range("k", 2), blocks)


def test_to():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )
    tensor = TensorMap(Labels.range("k", 1), [block])

    assert tensor.device == "cpu"
    assert tensor.dtype == np.float64

    # we use non_blocking=True for some of the calls to `.to` below as a smoke test,
    # making sure the parameter is accepted by this function
    converted = tensor.to(dtype=np.float32, non_blocking=True)
    assert converted.dtype == np.float32

    # check that the code handles both positional and keyword arguments
    device = "cpu"
    _ = tensor.to(device, dtype=np.float32)
    _ = tensor.to(np.float32, device)
    _ = tensor.to(np.float32, device=device)
    _ = tensor.to(device, np.float32)

    message = "can not give a device twice in `TensorMap.to`"
    with pytest.raises(ValueError, match=message):
        _ = tensor.to("cpu", device="cpu")

    message = "can not give a dtype twice in `TensorMap.to`"
    with pytest.raises(ValueError, match=message):
        _ = tensor.to(np.float32, dtype=np.float32)

    # string positional arguments are assumed to be devices
    message = "can not move numpy array to non-cpu device: test"
    with pytest.raises(ValueError, match=message):
        _ = tensor.to("test")

    message = "unexpected type in `TensorMap.to`: <class 'numpy.ndarray'>"
    with pytest.raises(TypeError, match=message):
        _ = tensor.to(np.array([0]))

    tensor = converted.to(array_backend="torch")
    assert isinstance(tensor.block(0).values, torch.Tensor)

    devices = ["meta", torch.device("meta")]
    if _tests_utils.can_use_mps_backend():
        devices.append("mps")
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append("cuda")
        devices.append("cuda:0")
        devices.append(torch.device("cuda"))

        for device in devices:
            moved = tensor.to(device=device, non_blocking=True)
            assert moved.device.type == torch.device(device).type


def test_info(tensor):
    assert tensor.info() == {}

    tensor.set_info("creator", "unit test")
    tensor.set_info("description", "a test tensor map")

    assert tensor.get_info("creator") == "unit test"
    assert tensor.get_info("description") == "a test tensor map"

    expected_info = {"creator": "unit test", "description": "a test tensor map"}
    assert tensor.info() == expected_info

    tensor.set_info("description", "an updated description")
    assert tensor.get_info("description") == "an updated description"

    expected_info = {"creator": "unit test", "description": "an updated description"}
    assert tensor.info() == expected_info

    moved_tensor = tensor.to("cpu")
    assert moved_tensor.info() == expected_info

    k2p_tensor = tensor.keys_to_properties("key_1")
    assert k2p_tensor.info() == expected_info

    k2s_tensor = tensor.keys_to_samples("key_2", sort_samples=True)
    assert k2s_tensor.info() == expected_info

    c2p_tensor = tensor.components_to_properties("c")
    assert c2p_tensor.info() == expected_info

    assert tensor.get_info("missing") is None


def test_keys_to_properties_fill_value_nan(tensor):
    tensor = tensor.keys_to_properties("key_1", fill_value=float("nan"))

    # The first block merges blocks with different key_1 values.
    # Missing entries should be NaN instead of 0.0
    block = tensor.block(0)

    expected = np.array(
        [
            [[1.0, 2.0, 2.0, 2.0]],
            [[float("nan"), 2.0, 2.0, 2.0]],
            [[1.0, float("nan"), float("nan"), float("nan")]],
            [[float("nan"), 2.0, 2.0, 2.0]],
            [[1.0, float("nan"), float("nan"), float("nan")]],
        ]
    )

    # Can not use assert_equal for NaN, use element-wise checks
    values = block.values
    assert values.shape == expected.shape

    for idx in np.ndindex(values.shape):
        if np.isnan(expected[idx]):
            assert np.isnan(values[idx]), f"Expected NaN at {idx}, got {values[idx]}"
        else:
            assert values[idx] == expected[idx], f"Mismatch at {idx}"


def test_keys_to_properties_fill_value_default_zero(tensor):
    # Verify that default fill_value=0.0 matches existing behavior
    tensor_default = tensor.keys_to_properties("key_1")
    tensor_explicit = tensor.keys_to_properties("key_1", fill_value=0.0)

    for i in range(len(tensor_default)):
        assert_equal(tensor_default.block(i).values, tensor_explicit.block(i).values)


def test_keys_to_samples_fill_value_default(tensor):
    # keys_to_samples also supports fill_value
    tensor_default = tensor.keys_to_samples("key_2", sort_samples=True)
    tensor_explicit = tensor.keys_to_samples("key_2", sort_samples=True, fill_value=0.0)

    for i in range(len(tensor_default)):
        assert_equal(tensor_default.block(i).values, tensor_explicit.block(i).values)


def test_ownership_transfer(tensor):
    """Test releasing and recovering a TensorMap via ``unsafe_from_ptr``"""
    assert not tensor.is_view
    keys = tensor.keys
    raw = tensor.release()

    message = "this TensorMap has been released and can no longer be used"
    with pytest.raises(ValueError, match=message):
        tensor.as_mts_tensormap_t()

    recovered = TensorMap.unsafe_from_ptr(raw)
    assert recovered.keys == keys

    raw = recovered.release()
    with pytest.raises(ValueError, match=message):
        recovered.as_mts_tensormap_t()

    TensorMap.unsafe_from_ptr(raw)


def test_block_view_ownership(tensor):
    """Test that block views from a TensorMap keep the TensorMap alive"""
    block = tensor.block(0)
    assert block.is_view

    message = (
        "can not release this TensorBlock, it is a view inside another TensorBlock "
        "or a TensorMap"
    )
    with pytest.raises(RuntimeError, match=message):
        block.release()

    block.samples
    block.values

    # The tensor map should still be usable
    assert tensor.keys.names == ["key_1", "key_2"]


def test_unsafe_view(tensor):
    """Test creating a non-owning view of a TensorMap"""
    assert not tensor.is_view

    raw = tensor.as_mts_tensormap_t()
    view = TensorMap.unsafe_view_from_ptr(raw, parent=tensor)

    assert view.is_view
    assert view.keys == tensor.keys

    # creating a view should not prevent using the original
    assert tensor.keys.names == ["key_1", "key_2"]

    message = (
        "can not release this TensorMap, it is already a view inside "
        "another TensorMap or TensorBlock"
    )
    with pytest.raises(RuntimeError, match=message):
        view.release()


def test_free():
    """TensorMap free their memory when garbage-collected, unless released or views"""

    tensor = _tests_utils.tensor()
    ptr = _tests_utils.address(tensor.as_mts_tensormap_t())
    with _tests_utils.record_free("mts_tensormap_free") as freed:
        del tensor
    assert ptr in freed

    # TensorMap created by metatensor-core
    tensor = _tests_utils.tensor()
    copied = tensor.copy()
    ptr = _tests_utils.address(copied.as_mts_tensormap_t())
    with _tests_utils.record_free("mts_tensormap_free") as freed:
        del copied
    assert ptr in freed

    view = TensorMap.unsafe_view_from_ptr(tensor.as_mts_tensormap_t(), tensor)
    ptr = _tests_utils.address(view.as_mts_tensormap_t())
    with _tests_utils.record_free("mts_tensormap_free") as freed:
        del view
    assert ptr not in freed

    raw = tensor.release()
    with _tests_utils.record_free("mts_tensormap_free") as freed:
        del tensor
    assert _tests_utils.address(raw) not in freed
    TensorMap.unsafe_from_ptr(raw)


def test_keys_to_unknown_key(tensor):
    message = (
        "invalid parameter: 'not_a_key' is not part of the keys for this tensor map"
    )
    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_samples("not_a_key")

    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_properties("not_a_key")


def test_keys_to_errors():
    def create_block(components):
        return TensorBlock(
            values=np.zeros((1, len(components), 1)),
            samples=Labels(["s"], np.array([[0]])),
            components=[components],
            properties=Labels(["p"], np.array([[0]])),
        )

    # blocks with different components
    keys = Labels(["key"], np.array([[0], [1]]))
    tensor = TensorMap(
        keys,
        [
            create_block(Labels(["c"], np.array([[0], [1], [2]]))),
            create_block(Labels(["c"], np.array([[0], [1], [3]]))),
        ],
    )

    message = (
        "invalid parameter: can not move keys to samples if the blocks have "
        "different components labels, call components_to_properties first"
    )
    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_samples("key")

    message = (
        "invalid parameter: can not move keys to properties if the blocks have "
        "different components labels, call components_to_properties first"
    )
    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_properties("key")

    # blocks with gradients of gradients
    gradient_gradient = TensorBlock(
        values=np.zeros((1, 1)),
        samples=Labels(["sample"], np.array([[0]])),
        components=[],
        properties=Labels(["p"], np.array([[0]])),
    )
    gradient = TensorBlock(
        values=np.zeros((1, 1)),
        samples=Labels(["sample"], np.array([[0]])),
        components=[],
        properties=Labels(["p"], np.array([[0]])),
    )
    gradient.add_gradient("h", gradient_gradient)

    block = TensorBlock(
        values=np.zeros((1, 1)),
        samples=Labels(["s"], np.array([[0]])),
        components=[],
        properties=Labels(["p"], np.array([[0]])),
    )
    block.add_gradient("g", gradient)
    tensor = TensorMap(Labels(["key"], np.array([[0]])), [block])

    message = (
        "invalid parameter: gradient of gradients are not supported yet in "
        "keys_to_samples"
    )
    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_samples("key")

    message = (
        "invalid parameter: gradient of gradients are not supported yet in "
        "keys_to_properties"
    )
    with pytest.raises(MetatensorError, match=message):
        tensor.keys_to_properties("key")


def test_keys_to_samples_non_contiguous_properties():
    # the properties of the second block end up in a different order in the
    # merged properties, so the data has to be moved in multiple chunks
    block_1 = TensorBlock(
        values=np.array([[1.0, 2.0]]),
        samples=Labels(["s"], np.array([[0]])),
        components=[],
        properties=Labels(["p"], np.array([[0], [1]])),
    )
    block_2 = TensorBlock(
        values=np.array([[3.0, 4.0, 5.0]]),
        samples=Labels(["s"], np.array([[0]])),
        components=[],
        properties=Labels(["p"], np.array([[0], [2], [1]])),
    )
    tensor = TensorMap(Labels(["key"], np.array([[0], [1]])), [block_1, block_2])

    tensor = tensor.keys_to_samples("key")
    block = tensor.block()

    assert block.samples == Labels(["s", "key"], np.array([[0, 0], [0, 1]]))
    assert block.properties == Labels(["p"], np.array([[0], [1], [2]]))
    assert_equal(block.values, np.array([[1.0, 2.0, 0.0], [3.0, 5.0, 4.0]]))
