import copy

import numpy as np
import pytest
import torch
from numpy.testing import assert_equal

from metatensor import Labels, MetatensorError, TensorBlock

from . import _tests_utils


@pytest.fixture
def block():
    return TensorBlock(
        values=np.full((3, 2), -1.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[],
        properties=Labels(["p"], np.array([[5], [3]])),
    )


@pytest.fixture
def block_components():
    return TensorBlock(
        values=np.full((3, 3, 2, 2), -1.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[
            Labels(["c_1"], np.array([[-1], [0], [1]])),
            Labels(["c_2"], np.array([[-4], [1]])),
        ],
        properties=Labels(["p"], np.array([[5], [3]])),
    )


def test_len(block):
    assert len(block) == len(block.values)


def test_shape(block):
    assert block.shape == block.values.shape


def test_constructor_errors():
    values = np.full((3, 3, 2, 2), -1.0)
    samples = Labels(["s"], np.array([[0], [2], [4]]))
    components = [
        Labels(["c_1"], np.array([[-1], [0], [1]])),
        Labels(["c_2"], np.array([[-4], [1]])),
    ]
    properties = Labels(["p"], np.array([[5], [3]]))

    # this works
    _ = TensorBlock(values, samples, components, properties)

    message = "`samples` must be metatensor Labels, not <class 'str'>"
    with pytest.raises(TypeError, match=message):
        TensorBlock(values, "samples", components, properties)

    message = "`components` elements must be metatensor Labels, not <class 'str'>"
    with pytest.raises(TypeError, match=message):
        TensorBlock(values, samples, ["c"], properties)

    message = "`properties` must be metatensor Labels, not <class 'str'>"
    with pytest.raises(TypeError, match=message):
        TensorBlock(values, samples, components, "properties")

    # labels with a different array backend than the values
    torch_values = torch.tensor(values)
    torch_samples = samples.to(array_backend="torch")
    torch_components = [c.to(array_backend="torch") for c in components]
    torch_properties = properties.to(array_backend="torch")

    message = (
        "the samples must have the same array backend as the values, "
        "got 'numpy' and 'torch'"
    )
    with pytest.raises(ValueError, match=message):
        TensorBlock(torch_values, samples, torch_components, torch_properties)

    message = (
        "the components must have the same array backend as the values, "
        "got 'numpy' and 'torch'"
    )
    with pytest.raises(ValueError, match=message):
        TensorBlock(torch_values, torch_samples, components, torch_properties)

    message = (
        "the properties must have the same array backend as the values, "
        "got 'numpy' and 'torch'"
    )
    with pytest.raises(ValueError, match=message):
        TensorBlock(torch_values, torch_samples, torch_components, properties)


def test_gradient_errors(block):
    # missing "sample" column
    gradient = TensorBlock(
        values=np.zeros((0, 2)),
        samples=Labels([], np.empty((0, 2))),
        components=[],
        properties=block.properties,
    )

    message = (
        "invalid parameter: gradients samples must have at least "
        "one dimension, named 'sample', we got none"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient("g", gradient)

    # negative values for "sample" column
    gradient = TensorBlock(
        values=np.zeros((1, 2)),
        samples=Labels(["sample"], np.array([[-3]])),
        components=[],
        properties=block.properties,
    )

    message = (
        "invalid parameter: invalid value for the 'sample' dimension "
        "in gradient samples: all values should be positive, but we got -3"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient("g", gradient)

    # values too large for "sample" column
    gradient = TensorBlock(
        values=np.zeros((1, 2)),
        samples=Labels(["sample"], np.array([[42]])),
        components=[],
        properties=block.properties,
    )

    message = (
        "invalid parameter: invalid value for the 'sample' dimension "
        "in gradient samples: we got 42, but the values contain 3 samples"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient("g", gradient)

    # adding gradients to a view inside another block
    block.add_gradient(
        "g",
        TensorBlock(
            values=np.zeros((1, 2)),
            samples=Labels(["sample"], np.array([[0]])),
            components=[],
            properties=block.properties,
        ),
    )

    message = (
        "cannot add gradient on this block since it is a view inside "
        "a TensorMap or another TensorBlock"
    )
    with pytest.raises(ValueError, match=message):
        block.gradient("g").add_gradient("h", gradient)


def test_repr(block):
    expected = """TensorBlock with shape (3, 2)
    samples: [s]
    properties: [p]"""
    assert block.__repr__() == expected


def test_repr_zero_samples():
    block = TensorBlock(
        values=np.zeros((0, 2)),
        samples=Labels([], np.empty((0, 2))),
        components=[],
        properties=Labels(["p"], np.array([[5], [3]])),
    )
    expected = """TensorBlock with shape (0, 2)
    samples: []
    properties: [p]"""
    assert block.__repr__() == expected


def test_repr_zero_samples_gradient(block):
    block.add_gradient(
        parameter="g",
        gradient=TensorBlock(
            values=np.zeros((0, 2)),
            samples=Labels(["sample"], np.empty((0, 2))),
            components=block.components,
            properties=block.properties,
        ),
    )

    expected_block = """TensorBlock with shape (3, 2)
    samples: [s]
    properties: [p]

    gradients:
        g => TensorBlock with shape (0, 2)"""

    assert block.__repr__() == expected_block

    expected_grad = """TensorBlock gradient for 'g', with shape (0, 2)
    samples: [sample]
    properties: [p]"""

    gradient = block.gradient("g")
    assert gradient.__repr__() == expected_grad


def test_block_no_components(block):
    assert_equal(block.values, np.full((3, 2), -1.0))

    assert block.samples.names == ["s"]
    assert len(block.samples) == 3
    assert tuple(block.samples[0]) == (0,)
    assert tuple(block.samples[1]) == (2,)
    assert tuple(block.samples[2]) == (4,)

    assert len(block.components) == 0

    assert block.properties.names == ["p"]
    assert len(block.properties) == 2
    assert tuple(block.properties[0]) == (5,)
    assert tuple(block.properties[1]) == (3,)


def test_block_with_components(block_components):
    expected = """TensorBlock with shape (3, 3, 2, 2)
    samples: [s]
    components: [c_1, c_2]
    properties: [p]"""
    assert block_components.__repr__() == expected

    assert_equal(block_components.values, np.full((3, 3, 2, 2), -1.0))

    assert block_components.samples.names == ["s"]
    assert len(block_components.samples) == 3
    assert tuple(block_components.samples[0]) == (0,)
    assert tuple(block_components.samples[1]) == (2,)
    assert tuple(block_components.samples[2]) == (4,)

    assert len(block_components.components) == 2
    component_1 = block_components.components[0]
    assert component_1.names == ["c_1"]
    assert len(component_1) == 3
    assert tuple(component_1[0]) == (-1,)
    assert tuple(component_1[1]) == (0,)
    assert tuple(component_1[2]) == (1,)

    component_2 = block_components.components[1]
    assert component_2.names == ["c_2"]
    assert len(component_2) == 2
    assert tuple(component_2[0]) == (-4,)
    assert tuple(component_2[1]) == (1,)

    assert block_components.properties.names, ["p"]
    assert len(block_components.properties) == 2
    assert tuple(block_components.properties[0]) == (5,)
    assert tuple(block_components.properties[1]) == (3,)


def test_gradients(block_components):
    block_components.add_gradient(
        parameter="g",
        gradient=TensorBlock(
            values=np.full((2, 3, 2, 2), 11.0),
            samples=Labels(["sample", "g"], np.array([[0, -2], [2, 3]])),
            components=block_components.components,
            properties=block_components.properties,
        ),
    )

    expected = """TensorBlock with shape (3, 3, 2, 2)
    samples: [s]
    components: [c_1, c_2]
    properties: [p]

    gradients:
        g => TensorBlock with shape (2, 3, 2, 2)"""
    assert block_components.__repr__() == expected

    assert block_components.has_gradient("g")
    assert not block_components.has_gradient("something_else")
    assert not block_components.has_gradient("something else")

    assert block_components.gradients_list() == ["g"]

    gradient = block_components.gradient("g")

    expected_grad = """TensorBlock gradient for 'g', with shape (2, 3, 2, 2)
    samples: [sample, g]
    components: [c_1, c_2]
    properties: [p]"""
    assert gradient.__repr__() == expected_grad

    assert gradient.samples.names == ["sample", "g"]
    assert len(gradient.samples) == 2
    assert tuple(gradient.samples[0]) == (0, -2)
    assert tuple(gradient.samples[1]) == (2, 3)

    assert_equal(gradient.values, np.full((2, 3, 2, 2), 11.0))


def test_deep_copy():
    block = TensorBlock(
        values=np.full((3, 3, 2), 2.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[
            Labels(["c_1"], np.array([[-1], [0], [1]])),
        ],
        properties=Labels(["p"], np.array([[5], [3]])),
    )

    # using TensorBlock.copy
    clone = block.copy()
    block_values_id = id(block.values)
    samples_values_id = id(block.samples.values)
    component_values_id = id(block.components[0].values)
    properties_values_id = id(block.properties.values)

    del block

    assert id(clone.values) != block_values_id
    assert_equal(clone.values, np.full((3, 3, 2), 2.0))

    # The samples are always shared
    assert id(clone.samples.values) == samples_values_id
    assert id(clone.components[0].values) == component_values_id
    assert id(clone.properties.values) == properties_values_id

    # using copy.deepcopy
    other_clone = copy.deepcopy(clone)
    block_values_id = id(clone.values)

    del clone

    assert id(other_clone.values) != block_values_id
    assert_equal(other_clone.values, np.full((3, 3, 2), 2.0))

    assert id(other_clone.samples.values) == samples_values_id
    assert id(other_clone.components[0].values) == component_values_id
    assert id(other_clone.properties.values) == properties_values_id


def test_shallow_copy():
    block = TensorBlock(
        values=np.full((3, 3, 2), 2.0),
        samples=Labels(["s"], np.array([[0], [2], [4]])),
        components=[
            Labels(["c_1"], np.array([[-1], [0], [1]])),
        ],
        properties=Labels(["p"], np.array([[5], [3]])),
    )

    # using TensorBlock.copy
    clone = block.copy(deep=False)
    block_values_id = id(block.values)
    samples_values_id = id(block.samples.values)
    component_values_id = id(block.components[0].values)
    properties_values_id = id(block.properties.values)

    del block

    assert id(clone.values) == block_values_id
    # The samples are always shared
    assert id(clone.samples.values) == samples_values_id
    assert id(clone.components[0].values) == component_values_id
    assert id(clone.properties.values) == properties_values_id

    assert_equal(clone.values, np.full((3, 3, 2), 2.0))
    assert clone.samples.names == ["s"]
    assert len(clone.samples) == 3
    assert tuple(clone.samples[0]) == (0,)
    assert tuple(clone.samples[1]) == (2,)
    assert tuple(clone.samples[2]) == (4,)

    # using copy.copy
    other_clone = copy.copy(clone)

    del clone

    assert id(other_clone.values) == block_values_id
    assert_equal(other_clone.values, np.full((3, 3, 2), 2.0))

    assert id(other_clone.samples.values) == samples_values_id
    assert id(other_clone.components[0].values) == component_values_id
    assert id(other_clone.properties.values) == properties_values_id


def test_nested_gradients():
    """
    Test that nested gradients are correctly returned when accessed via their
    relative syntax
    """
    grad_grad = TensorBlock(
        values=np.array([[2.0]]),
        samples=Labels.range("sample", 1),
        components=[],
        properties=Labels.single(),
    )

    grad = TensorBlock(
        values=np.array([[1.0]]),
        samples=Labels.range("sample", 1),
        components=[],
        properties=Labels.single(),
    )
    grad.add_gradient("gradient_of_gradient", grad_grad)

    block = TensorBlock(
        values=np.array([[0.0]]),
        samples=Labels.single(),
        components=[],
        properties=Labels.single(),
    )
    block.add_gradient("gradient", grad)

    assert np.all(block.gradient("gradient").values == np.array([[1.0]]))

    grad_grad_values = (
        block.gradient("gradient").gradient("gradient_of_gradient").values
    )
    assert np.all(grad_grad_values == np.array([[2.0]]))


def test_different_device():
    message = (
        "invalid parameter: invalid block: values and samples must be "
        "on the same device, got 'ExtDev:0' and 'CPU:0'"
    )
    with pytest.raises(MetatensorError, match=message):
        block = TensorBlock(
            values=torch.tensor([[3.0, 4.0]], device="meta"),
            samples=Labels.range("s", 1, array_backend="torch"),
            components=[],
            properties=Labels.range("p", 2, array_backend="torch"),
        )

    block = TensorBlock(
        values=torch.tensor([[3.0, 4.0]]),
        samples=Labels.range("s", 1, array_backend="torch"),
        components=[],
        properties=Labels.range("p", 2, array_backend="torch"),
    )

    gradient = TensorBlock(
        values=torch.tensor([[3.0, 4.0]]),
        samples=Labels.range("sample", 1, array_backend="torch"),
        components=[],
        properties=Labels.range("p", 2, array_backend="torch"),
    )
    gradient = gradient.to(array_backend="torch", device="meta")

    message = (
        "invalid parameter: the gradient values are on device 'ExtDev:0' "
        "but the block values are on device 'CPU:0'"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient("g", gradient)


def test_different_origin():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    gradient = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("sample", 1),
        components=[],
        properties=Labels.range("p", 2),
    )
    gradient = gradient.to(array_backend="torch")

    message = (
        "invalid parameter: the gradient data has a different origin "
        "\\('python.torch'\\) than the value data \\('python.numpy'\\)"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient("g", gradient)


def test_different_dtype():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]], dtype=np.float64),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    message = (
        "invalid parameter: the gradient values have dtype 'f32' "
        "but the block values have dtype 'f64'"
    )
    with pytest.raises(MetatensorError, match=message):
        block.add_gradient(
            "g",
            TensorBlock(
                values=np.array([[3.0, 4.0]], dtype=np.float32),
                samples=Labels.range("sample", 1),
                components=[],
                properties=Labels.range("p", 2),
            ),
        )


def test_unsupported_dtype():
    # metatensor-core needs to know the dtype of the values when adding gradients,
    # which fails for dtypes that can not be represented with DLPack
    block = TensorBlock(
        values=np.array([["a"]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 1),
    )
    gradient = TensorBlock(
        values=np.array([["b"]]),
        samples=Labels.range("sample", 1),
        components=[],
        properties=Labels.range("p", 1),
    )

    message = "unsupported numpy dtype kind: 'U' \\(<U1\\)"
    with pytest.raises(ValueError, match=message):
        block.add_gradient("g", gradient)


def test_to():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    block.add_gradient(
        "g",
        TensorBlock(
            values=np.array([[3.0, 4.0]]),
            samples=Labels.range("sample", 1),
            components=[],
            properties=Labels.range("p", 2),
        ),
    )

    assert block.device == "cpu"
    assert block.dtype == np.float64
    assert block.gradient("g").dtype == np.float64

    # we use non_blocking=True for some of the calls to `.to` below as a smoke test,
    # making sure the parameter is accepted by this function
    converted = block.to(dtype=np.float32, non_blocking=True)
    assert converted.dtype == np.float32
    assert converted.gradient("g").dtype == np.float32

    # check that the code handles both positional and keyword arguments
    device = "cpu"
    _ = block.to(device, dtype=np.float32, non_blocking=True)
    _ = block.to(np.float32, device)
    _ = block.to(np.float32, device=device)
    _ = block.to(device, np.float32)

    message = "can not give a device twice in `TensorBlock.to`"
    with pytest.raises(ValueError, match=message):
        _ = block.to("cpu", device="cpu")

    message = "can not give a dtype twice in `TensorBlock.to`"
    with pytest.raises(ValueError, match=message):
        _ = block.to(np.float32, dtype=np.float32)

    # string positional arguments are assumed to be devices
    message = "can not move numpy array to non-cpu device: test"
    with pytest.raises(ValueError, match=message):
        _ = block.to("test")

    message = "unexpected type in `TensorBlock.to`: <class 'numpy.ndarray'>"
    with pytest.raises(TypeError, match=message):
        _ = block.to(np.array([0]))

    block = converted.to(array_backend="torch")

    assert isinstance(block.values, torch.Tensor)
    assert isinstance(block.samples.values, torch.Tensor)
    assert isinstance(block.properties.values, torch.Tensor)

    gradient = block.gradient("g")
    assert isinstance(gradient.values, torch.Tensor)
    assert isinstance(gradient.samples.values, torch.Tensor)
    assert isinstance(gradient.properties.values, torch.Tensor)

    devices = ["meta", torch.device("meta")]
    if _tests_utils.can_use_mps_backend():
        devices.append("mps")
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append("cuda")
        devices.append("cuda:0")
        devices.append(torch.device("cuda"))

    for device in devices:
        moved = block.to(device=device, non_blocking=True)

        assert moved.device.type == torch.device(device).type
        assert moved.samples.device.type == torch.device(device).type

        assert moved.gradient("g").device.type == torch.device(device).type
        assert moved.gradient("g").samples.device.type == torch.device(device).type


def test_values_setter():
    block = TensorBlock(
        values=np.array([[3.0, 4.0, 9.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 3),
    )

    message = (
        "Direct assignment to `values` is not possible. "
        "Please use block.values\\[:\\] = new_values instead."
    )
    with pytest.raises(AttributeError, match=message):
        block.values = np.array([[4, 5, 6]])

    # Check that setting with slice assignment works correctly
    block.values[:] = np.array([[4, 5, 6]])
    assert np.allclose(block.values, np.array([[4, 5, 6]]))


def test_to_torch_multiple_args():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    block.add_gradient(
        "g",
        TensorBlock(
            values=np.array([[3.0, 4.0]]),
            samples=Labels.range("sample", 1),
            components=[],
            properties=Labels.range("p", 2),
        ),
    )

    assert block.device == "cpu"
    assert block.dtype == np.float64
    assert block.gradient("g").dtype == np.float64

    block = block.to(array_backend="torch", dtype=torch.float32)
    assert isinstance(block.values, torch.Tensor)
    assert isinstance(block.gradient("g").values, torch.Tensor)
    assert block.values.dtype == torch.float32
    assert block.gradient("g").values.dtype == torch.float32

    message = "can not give a dtype twice in `TensorBlock.to`"
    with pytest.raises(ValueError, match=message):
        _ = block.to(torch.float64, dtype=torch.float64)


def test_to_backend_and_device():
    block = TensorBlock(
        values=np.array([[3.0, 4.0]]),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 2),
    )

    # numpy => torch on another device, in a single call
    moved = block.to(array_backend="torch", device="meta", dtype=torch.float32)
    assert moved.device.type == "meta"
    assert moved.samples.device.type == "meta"
    assert moved.dtype == torch.float32

    # torch on another device => numpy requires an explicit move to cpu
    message = "can not convert data on device 'meta' to numpy"
    with pytest.raises(ValueError, match=message):
        moved.to(array_backend="numpy")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_to_numpy_from_cuda():
    block = TensorBlock(
        values=torch.tensor([[3.0, 4.0]], device="cuda"),
        samples=Labels.range("s", 1, array_backend="torch").to(device="cuda"),
        components=[],
        properties=Labels.range("p", 2, array_backend="torch").to(device="cuda"),
    )

    converted = block.to(device="cpu", array_backend="numpy", dtype=np.float32)
    assert isinstance(converted.values, np.ndarray)
    assert isinstance(converted.samples.values, np.ndarray)
    assert converted.dtype == np.float32
    assert_equal(converted.values, np.array([[3.0, 4.0]]))


def test_ownership_transfer(block):
    """Test releasing and recovering a TensorBlock via ``unsafe_from_ptr``"""
    assert not block.is_view
    raw = block.release()

    message = (
        "this block has been released or moved inside a TensorBlock "
        "or TensorMap and can no longer be used"
    )
    with pytest.raises(ValueError, match=message):
        block.as_mts_block_t()

    recovered = TensorBlock.unsafe_from_ptr(raw)
    assert recovered.samples == Labels(["s"], np.array([[0], [2], [4]]))
    assert recovered.properties == Labels(["p"], np.array([[5], [3]]))

    raw = recovered.release()
    message = (
        "this block has been released or moved inside a TensorBlock "
        "or TensorMap and can no longer be used"
    )
    with pytest.raises(ValueError, match=message):
        recovered.as_mts_block_t()

    TensorBlock.unsafe_from_ptr(raw)


def test_unsafe_view(block):
    """Test creating a non-owning view of a TensorBlock"""
    raw = block.as_mts_block_t()
    view = TensorBlock.unsafe_view_from_ptr(raw, parent=block)

    assert view.is_view
    assert view.samples == block.samples
    assert view.properties == block.properties

    message = (
        "can not release this TensorBlock, it is a view inside another TensorBlock "
        "or a TensorMap"
    )
    with pytest.raises(RuntimeError, match=message):
        view.release()

    # original block should still be usable after creating a view
    assert block.samples == Labels(["s"], np.array([[0], [2], [4]]))


def test_free():
    """
    TensorBlock free their memory when garbage-collected, unless they were released
    or are views inside another TensorBlock or a TensorMap
    """
    tensor = _tests_utils.tensor()

    def new_block():
        return TensorBlock(
            np.zeros((3, 1)), Labels.range("s", 3), [], Labels.range("p", 1)
        )

    block = new_block()
    ptr = _tests_utils.address(block.as_mts_block_t())
    with _tests_utils.record_free("mts_block_free") as freed:
        del block
    assert ptr in freed

    # TensorBlock created by metatensor-core
    block = tensor.block(0).copy()
    ptr = _tests_utils.address(block.as_mts_block_t())
    with _tests_utils.record_free("mts_block_free") as freed:
        del block
    assert ptr in freed

    view = tensor.block(0)
    ptr = _tests_utils.address(view.as_mts_block_t())
    with _tests_utils.record_free("mts_block_free") as freed:
        del view
    assert ptr not in freed

    gradient = tensor.block(0).gradient("g")
    ptr = _tests_utils.address(gradient.as_mts_block_t())
    with _tests_utils.record_free("mts_block_free") as freed:
        del gradient
    assert ptr not in freed

    block = new_block()
    raw = block.release()
    with _tests_utils.record_free("mts_block_free") as freed:
        del block
    assert _tests_utils.address(raw) not in freed
    TensorBlock.unsafe_from_ptr(raw)
