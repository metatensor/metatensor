import io
import json
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

import metatensor as mts
from metatensor import Labels, MetatensorError, TensorBlock, TensorMap

from . import _tests_utils


PICKLE_PROTOCOLS = (4, 5)


@pytest.fixture
def tensor():
    return _tests_utils.tensor()


@pytest.fixture
def block(tensor):
    return tensor.block(1)


@pytest.fixture
def labels():
    return _tests_utils.tensor().keys


@pytest.fixture
def tensor_zero_len_block():
    return _tests_utils.tensor_zero_len_block()


@pytest.mark.parametrize("use_numpy", (True, False))
@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
@pytest.mark.parametrize("array_backend", ("numpy", "torch"))
def test_load(use_numpy, memory_buffer, standalone_fn, array_backend):
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "metatensor-core",
        "tests",
        "data.mts",
    )

    if memory_buffer:
        with open(path, "rb") as fd:
            buffer = fd.read()

        assert isinstance(buffer, bytes)
    else:
        file = path

    if array_backend == "torch":
        torch = pytest.importorskip("torch")

    if use_numpy and array_backend != "numpy":
        return

    if standalone_fn:
        if memory_buffer:
            tensor = mts.io.load_buffer(
                buffer, use_numpy=use_numpy, array_backend=array_backend
            )
        else:
            tensor = mts.load(file, use_numpy=use_numpy, array_backend=array_backend)
    else:
        if memory_buffer:
            tensor = TensorMap.load_buffer(
                buffer, use_numpy=use_numpy, array_backend=array_backend
            )
        else:
            tensor = TensorMap.load(
                file, use_numpy=use_numpy, array_backend=array_backend
            )

    assert isinstance(tensor, TensorMap)
    assert tensor.keys.names == [
        "o3_lambda",
        "o3_sigma",
        "center_type",
        "neighbor_type",
    ]
    assert len(tensor.keys) == 27

    if array_backend == "numpy":
        assert isinstance(tensor.keys.values, np.ndarray)
    elif array_backend == "torch":
        assert isinstance(tensor.keys.values, torch.Tensor)

    block = tensor.block(o3_lambda=2, center_type=6, neighbor_type=1)
    assert block.samples.names == ["system", "atom"]
    assert block.values.shape == (9, 5, 3)

    gradient = block.gradient("positions")
    assert gradient.samples.names == ["sample", "system", "atom"]
    assert gradient.values.shape == (59, 3, 5, 3)


@pytest.mark.parametrize("use_numpy", (True, False))
def test_load_deflate(use_numpy):
    # This file was saved using DEFLATE to compress the different ZIP archive members
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "metatensor_operations",
        "tests",
        "data",
        "qm7-power-spectrum.mts",
    )

    tensor = mts.load(path, use_numpy=use_numpy)

    assert isinstance(tensor, TensorMap)
    assert tensor.keys.names == [
        "center_type",
        "neighbor_1_type",
        "neighbor_2_type",
    ]
    assert len(tensor.keys) == 17


@pytest.mark.parametrize("use_numpy", (True, False))
@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
def test_save(tmpdir, use_numpy, memory_buffer, standalone_fn, tensor):
    """Check that as saved file loads fine with numpy."""
    with tmpdir.as_cwd():
        if memory_buffer:
            if standalone_fn:
                buffer = mts.io.save_buffer(tensor, use_numpy=use_numpy)
            else:
                buffer = tensor.save_buffer(use_numpy=use_numpy)

            size = len(buffer)
            file = io.BytesIO(buffer)

        else:
            file = "serialize-test.mts"
            if standalone_fn:
                mts.save(file, tensor, use_numpy=use_numpy)
            else:
                tensor.save(file, use_numpy=use_numpy)

            size = os.path.getsize(file)

        assert size == 8718
        data = np.load(file)

    assert len(data.keys()) == 29

    assert _mts_labels(data["keys"]) == tensor.keys
    for i, block in enumerate(tensor.blocks()):
        prefix = f"blocks/{i}"

        np.testing.assert_equal(data[f"{prefix}/values"], block.values)
        assert _mts_labels(data[f"{prefix}/samples"]) == block.samples
        assert _mts_labels(data[f"{prefix}/components/0"]) == block.components[0]
        assert _mts_labels(data[f"{prefix}/properties"]) == block.properties

        for parameter in block.gradients_list():
            gradient = block.gradient(parameter)
            prefix = f"blocks/{i}/gradients/{parameter}"

            np.testing.assert_equal(data[f"{prefix}/values"], gradient.values)
            assert _mts_labels(data[f"{prefix}/samples"]) == gradient.samples
            assert _mts_labels(data[f"{prefix}/components/0"]) == gradient.components[0]


def test_save_buffer(tensor):
    # check that we can save/load without going through a file
    buffer = tensor.save_buffer()
    assert isinstance(buffer, memoryview)
    loaded = TensorMap.load_buffer(buffer)

    assert loaded.keys == tensor.keys


@pytest.mark.parametrize("use_numpy_save", (True, False))
@pytest.mark.parametrize("use_numpy_load", (True, False))
def test_save_load_zero_length_block(
    use_numpy_save, use_numpy_load, tmpdir, tensor_zero_len_block
):
    """
    Tests that attempting to save and load a TensorMap with a zero-length axis block
    does not raise an error, when using combinations of use_numpy for save and
    load
    """
    file = "serialize-test-zero-len-block.mts"

    with tmpdir.as_cwd():
        mts.save(file, tensor_zero_len_block, use_numpy=use_numpy_save)
        mts.load(file, use_numpy=use_numpy_load)


def test_save_warning_errors(tmpdir, tensor):
    # does not have .mts ending and causes warning
    tmpfile = "serialize-test"

    message = f"adding '.mts' extension, the file will be saved at '{tmpfile}.mts'"
    with pytest.warns(UserWarning, match=message):
        with tmpdir.as_cwd():
            mts.save(tmpfile, tensor)

    tmpfile = "serialize-test.mts"

    message = (
        "`data` must be one of 'Labels', 'TensorBlock' or 'TensorMap', "
        "not <class 'numpy.ndarray'>"
    )
    with pytest.raises(TypeError, match=message):
        with tmpdir.as_cwd():
            mts.save(tmpfile, tensor.block(0).values)


def test_save_pathlib(tmpdir, tensor):
    # does not have .mts ending and causes warning
    tmpfile = Path("serialize-test")

    expected = f"adding '.mts' extension, the file will be saved at '{tmpfile}.mts'"
    with tmpdir.as_cwd():
        with pytest.warns(UserWarning, match=expected):
            mts.save(tmpfile, tensor)

    tmpfile = "serialize-test.mts"

    message = (
        "`data` must be one of 'Labels', 'TensorBlock' or 'TensorMap', "
        "not <class 'numpy.ndarray'>"
    )
    with pytest.raises(TypeError, match=message):
        with tmpdir.as_cwd():
            mts.save(tmpfile, tensor.block(0).values)


@pytest.mark.parametrize("protocol", PICKLE_PROTOCOLS)
def test_pickle(protocol, tmpdir, tensor):
    """
    Checks that pickling and unpickling a tensor map results in the same tensor map
    """

    tmpfile = "serialize-test.pickle"

    with tmpdir.as_cwd():
        with open(tmpfile, "wb") as f:
            pickle.dump(tensor, f, protocol=protocol)

        with open(tmpfile, "rb") as f:
            tensor_loaded = pickle.load(f)

    np.testing.assert_equal(tensor.keys, tensor_loaded.keys)
    for key, block in tensor_loaded.items():
        ref_block = tensor.block(key)

        assert isinstance(block.values, np.ndarray)
        np.testing.assert_equal(block.values, ref_block.values)

        assert block.samples == ref_block.samples
        assert block.components == ref_block.components
        assert block.properties == ref_block.properties

        for parameter in block.gradients_list():
            gradient = block.gradient(parameter)
            ref_gradient = ref_block.gradient(parameter)

            np.testing.assert_equal(gradient.values, ref_gradient.values)

            assert gradient.samples == ref_gradient.samples
            assert gradient.components == ref_gradient.components


@pytest.mark.parametrize("use_numpy", (True, False))
def test_nested_gradients(tmpdir, use_numpy):
    block = TensorBlock(
        values=np.random.rand(3, 3),
        samples=Labels.range("s", 3),
        components=[],
        properties=Labels.range("p", 3),
    )

    grad = TensorBlock(
        values=np.random.rand(3, 3),
        samples=Labels.range("sample", 3),
        components=[],
        properties=Labels.range("p", 3),
    )

    grad_grad = TensorBlock(
        values=np.random.rand(3, 5, 3),
        samples=Labels.range("sample", 3),
        components=[Labels.range("c", 5)],
        properties=Labels.range("p", 3),
    )

    grad.add_gradient("grad-of-grad", grad_grad)
    block.add_gradient("grad", grad)
    tensor = TensorMap(Labels.single(), [block])

    tmpfile = "grad-grad-test.mts"

    with tmpdir.as_cwd():
        mts.save(tmpfile, tensor, use_numpy=use_numpy)

        # load back with numpy
        data = np.load(tmpfile)

        # load back with metatensor
        loaded = mts.load(tmpfile)

    assert _mts_labels(data["keys"]) == tensor.keys
    assert _mts_labels(data["keys"]) == loaded.keys

    for i, (key, block) in enumerate(tensor.items()):
        loaded_block = loaded.block(key)

        prefix = f"blocks/{i}"
        np.testing.assert_equal(data[f"{prefix}/values"], block.values)
        np.testing.assert_equal(block.values, loaded_block.values)

        assert _mts_labels(data[f"{prefix}/samples"]) == block.samples
        assert block.samples == loaded_block.samples

        assert _mts_labels(data[f"{prefix}/properties"]) == block.properties
        assert block.properties == loaded_block.properties

        assert block.gradients_list() == loaded_block.gradients_list()

        for parameter, gradient in block.gradients():
            loaded_gradient = loaded_block.gradient(parameter)
            grad_prefix = f"{prefix}/gradients/{parameter}"

            np.testing.assert_equal(data[f"{grad_prefix}/values"], gradient.values)
            np.testing.assert_equal(gradient.values, loaded_gradient.values)

            assert _mts_labels(data[f"{grad_prefix}/samples"]) == gradient.samples
            assert gradient.samples == loaded_gradient.samples

            assert gradient.components == loaded_gradient.components
            assert gradient.properties == loaded_gradient.properties

            assert gradient.gradients_list() == loaded_gradient.gradients_list()

            for parameter, grad_grad in gradient.gradients():
                loaded = loaded_gradient.gradient(parameter)
                grad_grad_prefix = f"{grad_prefix}/gradients/{parameter}"

                np.testing.assert_equal(
                    data[f"{grad_grad_prefix}/values"], grad_grad.values
                )
                np.testing.assert_equal(grad_grad.values, loaded.values)

                assert (
                    _mts_labels(data[f"{grad_grad_prefix}/samples"])
                    == grad_grad.samples
                )

                assert grad_grad.samples == loaded.samples

                assert len(grad_grad.components) == len(loaded.components)
                for a, b in zip(grad_grad.components, loaded.components, strict=True):
                    assert a == b

                assert grad_grad.properties == loaded.properties


def _mts_labels(data):
    names = data.dtype.names
    return Labels(names=names, values=data.view(dtype=np.int32).reshape(-1, len(names)))


@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
@pytest.mark.parametrize("array_backend", ("numpy", "torch"))
def test_load_labels(memory_buffer, standalone_fn, array_backend):
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "metatensor-core",
        "tests",
        "keys.mts",
    )

    if memory_buffer:
        with open(path, "rb") as fd:
            buffer = fd.read()

        assert isinstance(buffer, bytes)
    else:
        file = path

    if array_backend == "torch":
        torch = pytest.importorskip("torch")

    if standalone_fn:
        if memory_buffer:
            labels = mts.io.load_labels_buffer(buffer, array_backend=array_backend)
        else:
            labels = mts.load_labels(file, array_backend=array_backend)
    else:
        if memory_buffer:
            labels = Labels.load_buffer(buffer, array_backend=array_backend)
        else:
            labels = Labels.load(file, array_backend=array_backend)

    assert isinstance(labels, Labels)
    assert labels.names == [
        "o3_lambda",
        "o3_sigma",
        "center_type",
        "neighbor_type",
    ]
    assert len(labels) == 27

    if array_backend == "numpy":
        assert isinstance(labels.values, np.ndarray)
    elif array_backend == "torch":
        assert isinstance(labels.values, torch.Tensor)


@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("array", ("numpy", "torch"))
def test_load_labels_custom_array(memory_buffer, array):
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "metatensor-core",
        "tests",
        "keys.mts",
    )

    if array == "numpy":
        create_array = mts.io.create_numpy_array
    else:
        torch = pytest.importorskip("torch")
        create_array = mts.io.create_torch_array

    if memory_buffer:
        with open(path, "rb") as fd:
            buffer = fd.read()

        labels = mts.io.load_labels_buffer_custom_array(buffer, create_array)
    else:
        labels = mts.io.load_labels_custom_array(path, create_array)

    assert isinstance(labels, Labels)
    assert labels.names == [
        "o3_lambda",
        "o3_sigma",
        "center_type",
        "neighbor_type",
    ]
    assert len(labels) == 27

    if array == "numpy":
        assert isinstance(labels.values, np.ndarray)
        assert labels.values.dtype == np.int32
    else:
        assert isinstance(labels.values, torch.Tensor)
        assert labels.values.dtype == torch.int32

    reference = mts.load_labels(path)
    assert labels == reference


@pytest.mark.parametrize("array", ("numpy", "torch"))
def test_load_custom_array_labels(array):
    root = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "metatensor-core", "tests"
    )

    if array == "numpy":
        create_array = mts.io.create_numpy_array
        array_type = np.ndarray
    else:
        torch = pytest.importorskip("torch")
        create_array = mts.io.create_torch_array
        array_type = torch.Tensor

    tensor = mts.io.load_custom_array(os.path.join(root, "data.mts"), create_array)
    assert isinstance(tensor.keys.values, array_type)

    block = mts.io.load_block_custom_array(
        os.path.join(root, "block.mts"), create_array
    )
    for labels in [block.samples, *block.components, block.properties]:
        assert isinstance(labels.values, array_type)

    gradient = block.gradient("positions")
    for labels in [gradient.samples, *gradient.components]:
        assert isinstance(labels.values, array_type)


@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
def test_save_labels(memory_buffer, standalone_fn, tmpdir, labels):
    """Check that as saved file loads fine with numpy."""
    with tmpdir.as_cwd():
        if memory_buffer:
            if standalone_fn:
                buffer = mts.io.save_buffer(labels)
            else:
                buffer = labels.save_buffer()

            file = io.BytesIO(buffer)
        else:
            file = "serialize-test.mts"
            if standalone_fn:
                mts.save(file, labels)
            else:
                labels.save(file)

        data = np.load(file)

    assert _mts_labels(data) == labels


def test_save_labels_buffer(labels):
    # check that we can save/load without going through a file
    buffer = labels.save_buffer()
    assert isinstance(buffer, memoryview)
    loaded = Labels.load_buffer(buffer)

    assert labels == loaded


@pytest.mark.parametrize("protocol", PICKLE_PROTOCOLS)
def test_pickle_block(protocol, block):
    assert len(block.gradients_list()) != 0

    loaded = pickle.loads(pickle.dumps(block, protocol=protocol))
    assert isinstance(loaded, TensorBlock)
    assert isinstance(loaded.values, np.ndarray)

    # serialization is deterministic, so this checks that all data is the same
    assert bytes(loaded.save_buffer()) == bytes(block.save_buffer())


LOAD_FUNCTIONS = {
    "labels": (mts.load_labels, mts.io.load_labels_custom_array),
    "block": (mts.load_block, mts.io.load_block_custom_array),
    "tensor": (mts.load, mts.io.load_custom_array),
}


@pytest.mark.parametrize("kind", ["labels", "block", "tensor"])
def test_save_load_path(tmp_path, kind, request):
    data = request.getfixturevalue(kind)
    load, load_custom_array = LOAD_FUNCTIONS[kind]

    for path in [tmp_path / "data", str(tmp_path / "data-str")]:
        name = os.path.basename(path)
        message = f"adding '.mts' extension, the file will be saved at '.*{name}.mts'"
        with pytest.warns(UserWarning, match=message):
            mts.save(path, data)

    for path in [tmp_path / "data.mts", tmp_path / "data-str.mts"]:
        loaded = load(path)
        assert bytes(loaded.save_buffer()) == bytes(data.save_buffer())

        loaded = load_custom_array(path, mts.io.create_numpy_array)
        assert bytes(loaded.save_buffer()) == bytes(data.save_buffer())


@pytest.mark.parametrize("kind", ["labels", "block", "tensor"])
def test_save_load_file_object(tmp_path, kind, request):
    data = request.getfixturevalue(kind)
    load, _ = LOAD_FUNCTIONS[kind]

    path = tmp_path / "data.mts"
    with open(path, "wb") as fd:
        mts.save(fd, data)

    # the file contains the same data as `save_buffer`
    with open(path, "rb") as fd:
        assert fd.read() == bytes(data.save_buffer())

    with open(path, "rb") as fd:
        loaded = load(fd)

    assert bytes(loaded.save_buffer()) == bytes(data.save_buffer())


def test_save_numpy_torch_arrays(block):
    """Save a block with torch arrays with the numpy code path (use_numpy=True)"""
    torch = pytest.importorskip("torch")

    torch_block = block.to(array_backend="torch")
    assert isinstance(torch_block.values, torch.Tensor)

    buffer = io.BytesIO()
    mts.save(buffer, torch_block, use_numpy=True)

    buffer.seek(0)
    loaded = mts.load_block(buffer, use_numpy=True)
    assert isinstance(loaded.values, np.ndarray)
    assert bytes(loaded.save_buffer()) == bytes(block.save_buffer())


@pytest.mark.parametrize("protocol", PICKLE_PROTOCOLS)
def test_pickle_labels(protocol, tmpdir, labels):
    """
    Checks that pickling and unpickling Labels results in the same Labels
    """

    tmpfile = "serialize-test.pickle"

    with tmpdir.as_cwd():
        with open(tmpfile, "wb") as f:
            pickle.dump(labels, f, protocol=protocol)

        with open(tmpfile, "rb") as f:
            labels_loaded = pickle.load(f)

    np.testing.assert_equal(labels, labels_loaded)


def test_wrong_load_error():
    data_root = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "metatensor-core", "tests"
    )

    message = (
        "serialization format error: unable to load a TensorMap from '.*', "
        "use `load_labels` to load Labels"
    )
    with pytest.raises(MetatensorError, match=message):
        mts.load(os.path.join(data_root, "keys.mts"))

    message = (
        "serialization format error: unable to load a TensorMap from buffer, "
        "use `load_labels_buffer` to load Labels"
    )
    with pytest.raises(MetatensorError, match=message):
        with open(os.path.join(data_root, "keys.mts"), "rb") as fd:
            buffer = fd.read()

        mts.load(io.BytesIO(buffer))

    message = (
        "serialization format error: unable to load Labels from '.*', "
        "use `load` to load TensorMap: start does not match magic string"
    )
    with pytest.raises(MetatensorError, match=message):
        mts.load_labels(os.path.join(data_root, "data.mts"))

    message = (
        "serialization format error: unable to load Labels from buffer, "
        "use `load_buffer` to load TensorMap: start does not match magic string"
    )
    with pytest.raises(MetatensorError, match=message):
        with open(os.path.join(data_root, "data.mts"), "rb") as fd:
            buffer = fd.read()

        mts.load_labels(io.BytesIO(buffer))


def test_load_array_backend_errors(tensor, block):
    tensor_bytes = bytes(tensor.save_buffer())
    block_bytes = bytes(block.save_buffer())

    message = "`array_backend` must be 'numpy' when `use_numpy` is True"
    with pytest.raises(ValueError, match=message):
        mts.io.load(io.BytesIO(tensor_bytes), use_numpy=True, array_backend="torch")

    with pytest.raises(ValueError, match=message):
        mts.io.load_buffer(tensor_bytes, use_numpy=True, array_backend="torch")

    with pytest.raises(ValueError, match=message):
        mts.io.load_block(
            io.BytesIO(block_bytes), use_numpy=True, array_backend="torch"
        )

    with pytest.raises(ValueError, match=message):
        mts.io.load_block_buffer(block_bytes, use_numpy=True, array_backend="torch")

    message = "Unknown array backend 'foo'"
    with pytest.raises(ValueError, match=message):
        mts.io.load_buffer(tensor_bytes, array_backend="foo")


@pytest.mark.parametrize("use_numpy", (True, False))
@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
@pytest.mark.parametrize("array_backend", ("numpy", "torch"))
def test_load_block(use_numpy, memory_buffer, standalone_fn, array_backend):
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "metatensor-core",
        "tests",
        "block.mts",
    )

    if memory_buffer:
        with open(path, "rb") as fd:
            buffer = fd.read()

        assert isinstance(buffer, bytes)
    else:
        file = path

    if array_backend == "torch":
        torch = pytest.importorskip("torch")

    if use_numpy and array_backend != "numpy":
        return

    if standalone_fn:
        if memory_buffer:
            block = mts.io.load_block_buffer(
                buffer, use_numpy=use_numpy, array_backend=array_backend
            )
        else:
            block = mts.load_block(
                file, use_numpy=use_numpy, array_backend=array_backend
            )
    else:
        if memory_buffer:
            block = TensorBlock.load_buffer(
                buffer, use_numpy=use_numpy, array_backend=array_backend
            )
        else:
            block = TensorBlock.load(
                file, use_numpy=use_numpy, array_backend=array_backend
            )

    assert isinstance(block, TensorBlock)
    assert block.samples.names == ["system", "atom"]
    assert block.values.shape == (9, 5, 3)

    if array_backend == "numpy":
        assert isinstance(block.values, np.ndarray)
    elif array_backend == "torch":
        assert isinstance(block.values, torch.Tensor)

    gradient = block.gradient("positions")
    assert gradient.samples.names == ["sample", "system", "atom"]
    assert gradient.values.shape == (59, 3, 5, 3)


@pytest.mark.parametrize("use_numpy", (True, False))
@pytest.mark.parametrize("memory_buffer", (True, False))
@pytest.mark.parametrize("standalone_fn", (True, False))
def test_save_block(use_numpy, memory_buffer, standalone_fn, tmpdir, block):
    with tmpdir.as_cwd():
        if memory_buffer:
            if standalone_fn:
                buffer = mts.io.save_buffer(block, use_numpy=use_numpy)
            else:
                buffer = block.save_buffer(use_numpy=use_numpy)

            file = io.BytesIO(buffer)

        else:
            file = "serialize-test.mts"
            if standalone_fn:
                mts.save(file, block, use_numpy=use_numpy)
            else:
                block.save(file, use_numpy=use_numpy)

        data = np.load(file)

    assert len(data.keys()) == 7

    np.testing.assert_equal(data["values"], block.values)
    assert _mts_labels(data["samples"]) == block.samples
    assert _mts_labels(data["components/0"]) == block.components[0]
    assert _mts_labels(data["properties"]) == block.properties

    for parameter in block.gradients_list():
        gradient = block.gradient(parameter)
        prefix = f"gradients/{parameter}"

        np.testing.assert_equal(data[f"{prefix}/values"], gradient.values)
        assert _mts_labels(data[f"{prefix}/samples"]) == gradient.samples
        assert _mts_labels(data[f"{prefix}/components/0"]) == gradient.components[0]


def test_save_block_buffer(block):
    # check that we can save/load without going through a file
    buffer = block.save_buffer()
    assert isinstance(buffer, memoryview)
    loaded = TensorBlock.load_buffer(buffer)

    np.testing.assert_equal(loaded.values, block.values)
    assert loaded.samples == block.samples
    assert loaded.components[0] == block.components[0]
    assert loaded.properties == block.properties


@pytest.mark.parametrize("use_numpy", (True, False))
def test_save_load_info(tensor, use_numpy):
    tensor.set_info("test", "value")

    buffer = mts.io.save_buffer(tensor, use_numpy=use_numpy)
    assert len(buffer) == 8853

    data = np.load(io.BytesIO(buffer))

    assert json.loads(data["info.json"].decode("utf8")) == {"test": "value"}

    # check that loading back works both with and without numpy
    for use_numpy_load in (False, True):
        loaded = mts.io.load_buffer(buffer, use_numpy=use_numpy_load)
        assert loaded.get_info("test") == "value"


@pytest.mark.parametrize("use_numpy", (True, False))
@pytest.mark.parametrize(
    "dtype",
    [
        # Standard Numeric
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,  # aka np.half
        np.float32,
        np.float64,
        # Boolean
        np.bool_,
        # Complex
        np.complex64,
        np.complex128,
    ],
)
def test_save_dtypes(tmp_path, dtype, use_numpy):
    data = np.arange(6).reshape(2, 3).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        data += 0.1

    block = TensorBlock(
        values=data,
        samples=Labels(["s"], np.array([[0], [1]], dtype=np.int32)),
        components=[],
        properties=Labels(
            ["p"], np.arange(data.shape[1], dtype=np.int32).reshape(-1, 1)
        ),
    )
    keys = Labels(["key"], np.array([[0]], dtype=np.int32))
    tensor = TensorMap(keys, [block])

    file_path = tmp_path / f"test_dtype_{dtype.__name__}.mts"

    # Python -> C-API -> Rust -> DLPack -> serialization
    mts.save(file_path, tensor, use_numpy=False)

    # Verify full round-trip via both native (use_numpy=False) and numpy path
    loaded_tensor = mts.load(file_path, use_numpy=use_numpy)
    vals_loaded = loaded_tensor.block(0).values

    assert vals_loaded.dtype == dtype
    np.testing.assert_array_equal(vals_loaded, data)

    # Verify with NumPy directly (ZIP archive of .npy files)
    archive = np.load(file_path)
    vals_loaded = archive["blocks/0/values"]
    assert vals_loaded.dtype == dtype
    np.testing.assert_array_equal(vals_loaded, data)


@pytest.mark.parametrize(
    "dtype",
    [
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "bool",
        "complex64",
        "complex128",
    ],
)
def test_save_load_torch_dtypes(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)

    data = torch.arange(6).reshape(2, 3).to(dtype)
    block = TensorBlock(
        values=data,
        samples=Labels.range("s", 2, array_backend="torch"),
        components=[],
        properties=Labels.range("p", 3, array_backend="torch"),
    )
    tensor = TensorMap(Labels.range("key", 1, array_backend="torch"), [block])

    buffer = mts.io.save_buffer(tensor)
    loaded = mts.io.load_buffer(buffer, array_backend="torch")

    values = loaded.block(0).values
    assert values.dtype == dtype
    np.testing.assert_array_equal(values.numpy(), data.numpy())


@pytest.mark.parametrize("use_numpy", (True, False))
def test_save_fortran(tmp_path, use_numpy):
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64, order="F")

    block = TensorBlock(
        values=data,
        samples=Labels.range("s", 2),
        components=[],
        properties=Labels.range("p", 3),
    )
    tensor = TensorMap(Labels.single(), [block])

    file_path = tmp_path / "strided_test.mts"

    mts.save(file_path, tensor, use_numpy=use_numpy)

    loaded = mts.load(file_path, use_numpy=True)

    np.testing.assert_array_equal(loaded.block(0).values, data)


@pytest.mark.parametrize("use_numpy", (True, False))
def test_save_strided(tmp_path, use_numpy):
    data = np.arange(20, dtype=np.float64).reshape(4, 5)[:, ::2]

    block = TensorBlock(
        values=data,
        samples=Labels.range("s", 4),
        components=[],
        properties=Labels.range("p", 3),
    )
    tensor = TensorMap(Labels.single(), [block])

    file_path = tmp_path / "strided_test.mts"

    mts.save(file_path, tensor, use_numpy=use_numpy)
    loaded = mts.load(file_path, use_numpy=True)

    np.testing.assert_array_equal(loaded.block(0).values, data)


# This script is executed by ``test_save_is_deterministic`` in two separate
# subprocesses, saving the exact same data in both. A separate process is required here
# since the ordering issues we are checking for come from hash maps, which use a
# different, randomized ordering in each process.
_SAVE_SCRIPT = """
import os
import sys

import numpy as np

import metatensor as mts
from metatensor import Labels, TensorBlock, TensorMap

use_numpy = sys.argv[1] == "True"
directory = sys.argv[2]


def create_block():
    block = TensorBlock(
        values=np.zeros((1, 1)),
        samples=Labels.range("s", 1),
        components=[],
        properties=Labels.range("p", 1),
    )

    # multiple gradients, added in a non-sorted order, are required to see any
    # difference in the ordering
    for parameter in ["f", "a", "c", "b", "e", "d"]:
        block.add_gradient(
            parameter,
            TensorBlock(
                values=np.zeros((1, 3, 1)),
                samples=Labels.range("sample", 1),
                components=[Labels.range("xyz", 3)],
                properties=Labels.range("p", 1),
            ),
        )

    return block


mts.save(os.path.join(directory, "block.mts"), create_block(), use_numpy=use_numpy)

tensor = TensorMap(Labels.single(), [create_block()])
mts.save(os.path.join(directory, "tensor.mts"), tensor, use_numpy=use_numpy)
"""


@pytest.mark.parametrize("use_numpy", (True, False))
def test_save_is_deterministic(tmp_path, use_numpy):
    """Saving the same data from two processes should give exactly the same files"""
    directories = []
    for i in range(2):
        directory = tmp_path / f"process-{i}"
        directory.mkdir()

        # run in `directory` to make sure the subprocess uses the installed
        # metatensor, and not the source code in the current directory
        subprocess.run(
            [sys.executable, "-c", _SAVE_SCRIPT, str(use_numpy), str(directory)],
            cwd=directory,
            check=True,
        )

        directories.append(directory)

    for name in ["block.mts", "tensor.mts"]:
        first = (directories[0] / name).read_bytes()
        second = (directories[1] / name).read_bytes()

        assert first == second

        # the gradients should be stored in a well-defined, sorted order …
        with zipfile.ZipFile(io.BytesIO(first)) as archive:
            parameters = []
            for entry in archive.namelist():
                if "gradients/" in entry and entry.endswith("/samples.npy"):
                    parameters.append(entry.split("gradients/")[1].split("/")[0])

        assert len(parameters) == 6
        assert parameters == sorted(parameters)


def npy_bytes(descr, shape, data, fortran_order=False):
    """Create the content of a NPY file in memory, with the given header & data"""
    header = (
        f"{{'descr': {descr!r}, 'fortran_order': {fortran_order}, "
        f"'shape': {tuple(shape)!r}, }}"
    )
    # pad the header with spaces, so the full header is a multiple of 64 bytes
    # (magic string + version + header length + header + newline)
    header_len = len(header) + 1
    header += " " * (-(10 + header_len) % 64) + "\n"

    magic = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little")
    return magic + header.encode("ascii") + data


def labels_npy_bytes(names, values, endianness="<"):
    values = np.asarray(values, dtype=f"{endianness}i4")
    descr = [(name, f"{endianness}i4") for name in names]
    return npy_bytes(descr, (values.shape[0],), values.tobytes())


def block_buffer(values_npy, n_samples=2, n_properties=3):
    """Create a serialized TensorBlock with the given values in memory"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("values.npy", values_npy)
        archive.writestr(
            "samples.npy",
            labels_npy_bytes(["s"], np.arange(n_samples).reshape(-1, 1)),
        )
        archive.writestr(
            "properties.npy",
            labels_npy_bytes(["p"], np.arange(n_properties).reshape(-1, 1)),
        )
    return buffer.getvalue()


@pytest.mark.parametrize("endianness", ["<", ">", "="])
@pytest.mark.parametrize(
    "dtype",
    [
        "f2",
        "f4",
        "f8",
        "i1",
        "i2",
        "i4",
        "i8",
        "u1",
        "u2",
        "u4",
        "u8",
        "b1",
        "c8",
        "c16",
    ],
)
def test_load_npy_dtypes(endianness, dtype):
    descr = endianness + dtype
    data = np.arange(6).reshape(2, 3).astype(descr)

    buffer = block_buffer(npy_bytes(descr, data.shape, data.tobytes()))
    block = mts.io.load_block_buffer(buffer, use_numpy=False)

    assert block.values.dtype == data.dtype.newbyteorder("=")
    np.testing.assert_array_equal(block.values, data)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.bool_])
def test_load_numpy_single_byte(dtype):
    # numpy uses '|' as the endianness for single byte types
    values = np.arange(6).reshape(2, 3).astype(dtype)
    assert values.dtype.str[0] == "|"

    buffer = io.BytesIO()
    np.savez(
        buffer,
        values=values,
        samples=np.array([(0,), (1,)], dtype=[("s", "<i4")]),
        properties=np.array([(0,), (1,), (2,)], dtype=[("p", "<i4")]),
    )

    block = mts.io.load_block_buffer(buffer.getvalue(), use_numpy=False)
    assert block.values.dtype == dtype
    np.testing.assert_array_equal(block.values, values)


def test_load_npy_invalid_dtype():
    data = bytes(48)

    buffer = block_buffer(npy_bytes("f8", (2, 3), data))
    message = "invalid type descriptor: f8"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes("|f8", (2, 3), data))
    message = (
        "endianness '\\|' \\(not applicable\\) is only supported for single "
        "byte types, got type descriptor: \\|f8"
    )
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes("!f8", (2, 3), data))
    message = "unknown endianness in type descriptor: !f8"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes("<fx", (2, 3), data))
    message = "invalid size in type descriptor: <fx"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes("<f3", (2, 3), data))
    message = "unsupported type descriptor: <f3"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes("<U8", (2, 3), data))
    message = "unsupported type descriptor: <U8"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)

    buffer = block_buffer(npy_bytes([("a", "<f8")], (2, 3), data))
    message = "structured arrays are not supported"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(buffer, use_numpy=False)


def test_load_npy_invalid_data():
    data = np.arange(6, dtype="<f8").reshape(2, 3)

    values = npy_bytes("<f8", (2, 3), data.tobytes(), fortran_order=True)
    message = "data can not be loaded from fortran-order arrays"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(block_buffer(values), use_numpy=False)

    values = npy_bytes("<f8", (2, 3), data.tobytes() + bytes(4))
    message = "found 4 extra bytes after the expected end of data"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_block_buffer(block_buffer(values), use_numpy=False)


@pytest.mark.parametrize("endianness", ["<", ">"])
def test_load_labels_endianness(endianness):
    values = np.array([[0, 1], [2, 3], [-4, 5]])
    buffer = labels_npy_bytes(["a", "b"], values, endianness)

    labels = mts.io.load_labels_buffer(buffer)
    assert labels.names == ["a", "b"]
    np.testing.assert_equal(labels.values, values)


def test_load_labels_invalid():
    data = np.zeros((2, 2), dtype="<i4").tobytes()

    invalid_dtypes = [
        # mixed endianness
        [("a", "<i4"), ("b", ">i4")],
        [("a", ">i4"), ("b", "<i4")],
        # not int32
        [("a", "<i8")],
        # not a structured array
        "<i4",
    ]
    message = "invalid dtype for labels"
    for descr in invalid_dtypes:
        buffer = npy_bytes(descr, (2,), data)
        with pytest.raises(MetatensorError, match=message):
            mts.io.load_labels_buffer(buffer)

    descr = [("a", "<i4"), ("b", "<i4")]
    buffer = npy_bytes(descr, (2,), data, fortran_order=True)
    message = "Labels can not be loaded from fortran-order arrays"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_labels_buffer(buffer)

    buffer = npy_bytes(descr, (1, 2), data)
    message = "Expected a 1-D array when loading Labels"
    with pytest.raises(MetatensorError, match=message):
        mts.io.load_labels_buffer(buffer)
