import copy
import os
import weakref

import numpy as np
import pytest
import torch

import metatensor
from metatensor import Labels, MetatensorError, TensorBlock

from . import _tests_utils


def test_constructor():
    labels = Labels(names=("a", "b"), values=np.array([[0, 0]]))

    assert labels.names == ["a", "b"]
    assert len(labels) == 1
    assert tuple(labels[0]) == (0, 0)
    assert labels.device == "cpu"

    np.testing.assert_equal(labels.values, np.array([[0, 0]]))

    # check we can use single str for a single name
    labels = Labels(
        names="abc",
        values=np.array([[1]]),
    )

    assert labels.names == ["abc"]
    assert len(labels) == 1
    assert tuple(labels[0]) == (1,)

    np.testing.assert_equal(labels.values, np.array([[1]]))

    # non-contiguous values
    labels = Labels(
        names=["a", "b"],
        values=np.array([[0, 0, 1, 2, 3], [1, 0, 4, 5, 6]]).T,
    )
    assert np.all(labels.values == np.array([[0, 1], [0, 0], [1, 4], [2, 5], [3, 6]]))


def test_empty_labels():
    # labels without dimensions
    labels = Labels(names=[], values=np.empty((0, 0), dtype=np.int32))
    labels_str = Labels(names="", values=np.empty((0, 0), dtype=np.int32))

    assert labels.names == []
    assert labels.names == labels_str.names
    assert len(labels) == 0
    assert len(labels_str) == 0

    assert labels.values.shape == (0, 0)
    assert labels_str.values.shape == (0, 0)

    # labels without entries
    labels = Labels(names=["a", "b"], values=np.empty((0, 2)))
    assert labels.names == ["a", "b"]
    assert len(labels) == 0

    labels = Labels.empty(["a", "b"])
    assert labels.names == ["a", "b"]
    assert len(labels) == 0


def test_convert_types():
    """check that we can convert from more than strict 2D arrays of int32"""
    Labels(names=["a", "b"], values=np.array([[0, 0]], dtype=np.int64))


def test_wrong_types():
    msg = "Labels values must be convertible to integers"
    with pytest.raises(TypeError, match=msg):
        Labels(names=["a", "b"], values=np.array([[0, 0]], dtype=np.float64))

    msg = (
        "`values` must be a numpy ndarray, torch tensor, or mts_array_t, "
        "got <class 'list'>"
    )
    with pytest.raises(ValueError, match=msg):
        Labels(names=["a", "b"], values=[[0, 0]])

    msg = "Labels names must be a sequence of strings, got <class 'int'> instead"
    with pytest.raises(TypeError, match=msg):
        Labels(names=3, values=np.array([[0]]))

    # torch tensors
    msg = "Labels values can not require gradients"
    with pytest.raises(ValueError, match=msg):
        Labels(names=["a"], values=torch.tensor([[0.0]], requires_grad=True))

    msg = "Labels values must be of integer dtype"
    with pytest.raises(TypeError, match=msg):
        Labels(names=["a"], values=torch.tensor([[0.0]]))

    # raw mts_array_t
    mts_array = metatensor._data.create_mts_array(np.array([[0]], dtype=np.int64))
    msg = "Labels values must be of dtype int32"
    with pytest.raises(TypeError, match=msg):
        Labels(names=["a"], values=mts_array)
    mts_array.destroy(mts_array.ptr)


@pytest.mark.parametrize("array_backend", ["numpy", "torch", "mts_array_t"])
def test_wrong_shape(array_backend):
    values_1d = np.array([0, 1], dtype=np.int32)
    values_2d = np.array([[0]], dtype=np.int32)
    if array_backend == "torch":
        values_1d = torch.tensor(values_1d)
        values_2d = torch.tensor(values_2d)
    elif array_backend == "mts_array_t":
        values_1d = metatensor._data.create_mts_array(values_1d)
        values_2d = metatensor._data.create_mts_array(values_2d)

    msg = "`values` must be a 2D array"
    with pytest.raises(ValueError, match=msg):
        Labels(names=["a"], values=values_1d)

    msg = "`names` must have an entry for each column of the `values` array"
    with pytest.raises(ValueError, match=msg):
        Labels(names=["a", "b"], values=values_2d)

    if array_backend == "mts_array_t":
        values_1d.destroy(values_1d.ptr)
        values_2d.destroy(values_2d.ptr)


def test_entry_wrong_values():
    msg = "LabelsEntry values must be a 1-dimensional array of 32-bit integers"
    with pytest.raises(ValueError, match=msg):
        metatensor.LabelsEntry(["a"], np.array([[0]], dtype=np.int32))

    with pytest.raises(ValueError, match=msg):
        metatensor.LabelsEntry(["a"], np.array([0], dtype=np.int64))


def test_position():
    labels = Labels(
        names=["a", "b"],
        values=np.array([[0, 0], [1, 0], [2, 2], [2, 3]]),
    )

    assert labels.position((0, 0)) == 0
    assert labels.position((2, 3)) == 3
    assert labels.position((2, -1)) is None

    assert (0, 0) in labels
    assert (2, 3) in labels
    assert (2, -1) not in labels


def test_not_writeable():
    labels = Labels(
        names=["a", "b"],
        values=np.array([[0, 0]]),
    )

    message = "assignment destination is read-only"
    with pytest.raises(ValueError, match=message):
        labels.values[0][0] = 4


def test_invalid_names():
    msg = "invalid parameter: 'not an ident' is not a valid label name"
    with pytest.raises(MetatensorError, match=msg):
        _ = Labels(
            names=["not an ident"],
            values=np.array([[0]]),
        )


def test_custom_constructors():
    # Labels.single
    label = Labels.single()
    assert label.names == ["_"]
    assert label.values.shape == (1, 1)

    # Labels.range
    labels = Labels.range("name", 10)
    assert labels.values.shape == (10, 1)
    assert labels.names == ["name"]
    np.testing.assert_equal(labels.values.reshape((-1,)), np.arange(10))

    message = "Labels names must be strings, got <class 'int'> instead"
    with pytest.raises(TypeError, match=message):
        Labels.range(0, 1)


def test_dimensions_manipulation():
    label = Labels("foo", np.array([[42]]))

    # Labels.insert
    new_label = label.insert(0, name="bar", values=np.array([10]))
    assert new_label.names == ["bar", "foo"]
    np.testing.assert_equal(new_label.values, np.array([[10, 42]]))

    message = (
        "`values` must be a numpy ndarray to match the values of these Labels, "
        "got <class 'list'>"
    )
    with pytest.raises(TypeError, match=message):
        label.insert(0, name="bar", values=[10])

    message = "`values` must be a 1D array"
    with pytest.raises(ValueError, match=message):
        label.insert(0, name="bar", values=np.array([[10]]))

    message = "index 42 is out of bounds for axis 1 with size 1"
    with pytest.raises(IndexError, match=message):
        label.insert(42, name="bar", values=np.array([42]))

    # Labels.append
    new_label = label.append(name="bar", values=np.array([10]))
    assert new_label.names == ["foo", "bar"]
    np.testing.assert_equal(new_label.values, np.array([[42, 10]]))

    # Labels.remove
    removed_label = new_label.remove(name="bar")
    assert removed_label == label

    message = "'baz' not found in the dimensions of these Labels"
    with pytest.raises(ValueError, match=message):
        new_label.remove(name="baz")

    # Labels.rename
    new_label = label.rename("foo", "bar")
    assert new_label.names == ["bar"]

    with pytest.raises(ValueError, match=message):
        new_label.rename("baz", "foo")

    # Labels.permute
    label = Labels(["foo", "bar", "baz"], np.array([[42, 10, 3]]))

    new_label = label.permute([-1, 0, 1])
    assert new_label.names == ["baz", "foo", "bar"]
    np.testing.assert_equal(new_label.values, np.array([[3, 42, 10]]))

    match = (
        r"the length of `dimensions_indexes` \(2\) does not match the number of "
        r"dimensions in the Labels \(3\)"
    )
    with pytest.raises(ValueError, match=match):
        label.permute([2, 0])


def test_repr():
    labels = Labels(names=("aaa", "bbb"), values=np.array([[1, 2], [3, 4]]))

    expected = "Labels\n    aaa  bbb\n     1    2\n     3    4"
    assert str(labels) == expected
    assert repr(labels) == expected

    expected = "LabelsEntry(aaa=1, bbb=2)"
    assert str(labels[0]) == expected
    assert repr(labels[0]) == expected

    labels = Labels(
        names=("aaa", "bbb"),
        values=np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]]),
    )

    expected = """ aaa  bbb
  0    0
  1    1
  2    2
  3    3
  4    4
  5    5
  6    6"""
    assert labels.print(max_entries=-1) == expected

    expected = """ aaa  bbb
  0    0
   ...
  6    6"""
    assert labels.print(max_entries=0) == expected
    assert labels.print(max_entries=1) == expected
    assert labels.print(max_entries=2) == expected

    expected = """ aaa  bbb
  0    0
  1    1
  2    2
   ...
  5    5
  6    6"""
    assert labels.print(max_entries=5) == expected

    expected = """ aaa  bbb
     0    0
     1    1
      ...
     6    6"""
    assert labels.print(max_entries=3, indent=3) == expected

    labels = Labels(
        names=("aaa", "bbb"), values=np.array([[111111111, 2], [3, 444444444]])
    )

    expected = """Labels
       aaa        bbb
    111111111      2
        3      444444444"""
    assert str(labels) == expected


def test_indexing():
    labels = Labels(names=("a", "b"), values=np.array([[1, 2], [3, 4]]))

    # indexing labels with integer
    entry = labels[0]
    assert entry.names == ["a", "b"]
    np.testing.assert_equal(entry.values, np.array([1, 2]))

    entry = labels[-1]
    assert entry.names == ["a", "b"]
    np.testing.assert_equal(entry.values, np.array([3, 4]))

    # indexing labels with string
    column = labels["a"]
    np.testing.assert_equal(column, np.array([1, 3]))

    column = labels["b"]
    np.testing.assert_equal(column, np.array([2, 4]))

    # indexing labels errors
    message = "index 3 is out of bounds for axis 0 with size 2"
    with pytest.raises(IndexError, match=message):
        labels[3]

    message = "index -7 is out of bounds for axis 0 with size 2"
    with pytest.raises(IndexError, match=message):
        labels[-7]

    message = (
        "Labels can only be indexed by a single string or integer, got <class 'float'>"
    )
    with pytest.raises(TypeError, match=message):
        labels[3.4]

    message = "'cc' not found in the dimensions of these Labels"
    with pytest.raises(ValueError, match=message):
        labels["cc"]

    message = (
        "Labels can only be indexed by a single string or integer, got <class 'int'>"
    )
    with pytest.raises(TypeError, match=message):
        labels.column(0)

    # indexing entry with integer
    entry = labels[0]
    assert entry[0] == 1
    assert entry[1] == 2
    assert tuple(entry) == (1, 2)

    # indexing entry with string
    assert entry["a"] == 1
    assert entry["b"] == 2

    # indexing entry errors
    message = "can only index LabelsEntry with str or int, got <class 'tuple'>"
    with pytest.raises(TypeError, match=message):
        entry[1, 2]

    message = "can only index LabelsEntry with str or int, got <class 'list'>"
    with pytest.raises(TypeError, match=message):
        entry[["a", "b"]]

    message = "'cc' not found in the dimensions of these Labels"
    with pytest.raises(ValueError, match=message):
        entry["cc"]


def test_iter():
    labels = Labels(names=("a", "b"), values=np.array([[0, 0], [0, 1]]))

    for i, values in enumerate(labels[1]):
        assert values == i

    for i, entry in enumerate(labels):
        assert tuple(entry) == (0, i)

    # expand labels entry to tuples during iteration
    for i, (a, b) in enumerate(labels):
        assert a == 0
        assert b == i


def test_eq():
    labels_1 = Labels(names=("a", "b"), values=np.array([[0, 0], [0, 1]]))
    labels_2 = Labels(names=("a", "b"), values=np.array([[0, 0], [0, 1]]))
    labels_3 = Labels(names=("a", "b"), values=np.array([[0, 2], [0, 1]]))
    labels_4 = Labels(names=("a", "c"), values=np.array([[0, 0], [0, 1]]))

    # Labels equality
    assert labels_1 == labels_2
    assert labels_1 != labels_3
    assert labels_1 != labels_4

    # LabelsEntry equality
    assert labels_1[0] == labels_1[0]
    assert labels_1[0] == labels_2[0]
    assert labels_1[0] != labels_3[0]
    assert labels_1[0] != labels_4[0]
    assert labels_1[1] == labels_3[1]

    message = "can only compare between Labels for equality, got <class 'int'>"
    with pytest.raises(TypeError, match=message):
        _ = labels_1 == 3

    message = "can only compare between LabelsEntry for equality, got <class 'int'>"
    with pytest.raises(TypeError, match=message):
        _ = labels_1[0] == 3


def test_union():
    first = Labels(["aa", "bb"], np.array([[0, 1], [1, 2]]))
    second = Labels(["aa", "bb"], np.array([[2, 3], [1, 2], [4, 5]]))

    union = first.union(second)
    assert union.names == ["aa", "bb"]
    assert np.all(union.values == np.array([[0, 1], [1, 2], [2, 3], [4, 5]]))

    union_2, first_mapping, second_mapping = first.union_and_mapping(second)

    assert union == union_2
    assert np.all(first_mapping == np.array([0, 1]))
    assert np.all(second_mapping == np.array([2, 1, 3]))


def test_intersection():
    first = Labels(["aa", "bb"], np.array([[0, 1], [1, 2]]))
    second = Labels(["aa", "bb"], np.array([[2, 3], [1, 2], [4, 5]]))

    intersection = first.intersection(second)
    assert intersection.names == ["aa", "bb"]
    assert np.all(intersection.values == np.array([[1, 2]]))

    intersection_2, first_mapping, second_mapping = first.intersection_and_mapping(
        second
    )

    assert intersection == intersection_2
    assert np.all(first_mapping == np.array([-1, 0]))
    assert np.all(second_mapping == np.array([-1, 0, -1]))


def test_difference():
    first = Labels(["aa", "bb"], np.array([[0, 1], [1, 2]]))
    second = Labels(["aa", "bb"], np.array([[2, 3], [1, 2], [4, 5]]))

    intersection = first.difference(second)
    assert intersection.names == ["aa", "bb"]
    assert np.all(intersection.values == np.array([[0, 1]]))

    intersection_2, mapping = first.difference_and_mapping(second)

    assert intersection == intersection_2
    assert np.all(mapping == np.array([0, -1]))


def test_values_reference():
    # see https://github.com/metatensor/metatensor/issues/293
    data = [0, 1, 2, 3, 4, 5]
    values = Labels(names=["_"], values=np.array(data).reshape(-1, 1)).values

    assert np.all(values.reshape(-1) == data)


def test_select():
    labels = Labels(["aa", "bb"], np.array([[1, 1], [1, 2], [3, 2], [2, 1]]))
    selection = Labels(["aa"], np.array([[1], [2], [5]]))

    assert labels.select(selection).tolist() == [0, 1, 3]

    # selection with the same names
    selection = Labels(["aa", "bb"], np.array([[1, 1], [2, 1], [5, 1], [1, 2]]))
    assert labels.select(selection).tolist() == [0, 3, 1]

    # empty selection
    selection = Labels.empty(["aa"])
    assert np.all(labels.select(selection) == [])

    # invalid selection names
    selection = Labels.empty(["aaaa"])

    message = "invalid parameter: 'aaaa' in selection is not part of these Labels"
    with pytest.raises(MetatensorError, match=message):
        labels.select(selection)

    # empty labels
    labels = Labels(["aa", "bb"], np.empty((0, 2), dtype=np.int32))
    selection = Labels(["aa"], np.array([[1], [2], [5]]))
    assert len(labels.select(selection)) == 0

    # empty selection
    labels = Labels(["aa", "bb"], np.array([[1, 1], [1, 2], [3, 2], [2, 1]]))
    selection = Labels([], np.zeros((0, 0), dtype=np.int32))
    assert labels.select(selection).tolist() == [0, 1, 2, 3]


def test_constructor_assume_unique():
    values = np.array([[1, 2], [3, 4], [3, 2]])

    safe_labels = Labels(names=["a", "b"], values=values)
    labels = Labels(names=["a", "b"], values=values, assume_unique=True)
    assert labels == safe_labels
    np.testing.assert_equal(labels.values, values)


def test_equal_non_contiguous():
    values_non_contiguous = np.array([[1, 2, 3], [4, 3, 1]]).T
    values_contiguous = np.ascontiguousarray(values_non_contiguous)

    labels_non_contiguous = Labels(names=["a", "b"], values=values_non_contiguous)
    labels_contiguous = Labels(names=["a", "b"], values=values_contiguous)
    assert labels_contiguous == labels_non_contiguous


@pytest.mark.parametrize("array_backend", ["numpy", "torch"])
def test_copy(array_backend):
    for copy_fn in [copy.copy, copy.deepcopy]:
        labels = Labels.range("a", 3, array_backend=array_backend)
        copied = copy_fn(labels)

        assert copied is not labels
        assert copied == labels
        assert copied._array_backend == array_backend
        assert type(copied.values) is type(labels.values)

        # labels are immutable, so the copy shares the same data with a reference
        # count increase. The copy should still be usable after the original is freed
        del labels
        assert copied == Labels.range("a", 3)


def test_ownership_transfer():
    """Test releasing and recovering Labels via ``unsafe_from_ptr``"""
    labels = Labels(names=["foo", "bar"], values=np.array([[1, 2], [3, 4], [5, 6]]))

    raw = labels.release()
    message = "can not access these Labels, they have been released"
    with pytest.raises(RuntimeError, match=message):
        labels.as_mts_labels_t()

    recovered = Labels.unsafe_from_ptr(raw)
    assert recovered == Labels(
        names=["foo", "bar"], values=np.array([[1, 2], [3, 4], [5, 6]])
    )

    raw = recovered.release()
    with pytest.raises(RuntimeError, match=message):
        recovered.as_mts_labels_t()

    Labels.unsafe_from_ptr(raw)


def test_free():
    """Labels free their memory when garbage-collected, unless released"""

    labels = Labels.range("a", 3)
    ptr = _tests_utils.address(labels.as_mts_labels_t())
    with _tests_utils.record_free("mts_labels_free") as freed:
        del labels
    assert ptr in freed

    # Labels created by metatensor-core
    block = TensorBlock(
        np.zeros((3, 1)), Labels.range("s", 3), [], Labels.range("p", 1)
    )
    samples = block.samples
    ptr = _tests_utils.address(samples.as_mts_labels_t())
    with _tests_utils.record_free("mts_labels_free") as freed:
        del samples
    assert ptr in freed

    labels = Labels.range("a", 3)
    raw = labels.release()
    with _tests_utils.record_free("mts_labels_free") as freed:
        del labels
    assert _tests_utils.address(raw) not in freed
    Labels.unsafe_from_ptr(raw)


def test_torch_backend():
    labels = Labels(names=["a", "b"], values=torch.tensor([[0, 0], [1, 0]]))

    values = labels.values
    assert isinstance(values, torch.Tensor)
    assert torch.all(values == torch.tensor([[0, 0], [1, 0]]))
    assert labels.device == torch.device("cpu")


def test_to_backend_and_device():
    labels = Labels.range("a", 3)

    # numpy => torch on another device, in a single call
    moved = labels.to(array_backend="torch", device="meta")
    assert isinstance(moved.values, torch.Tensor)
    assert moved.device.type == "meta"

    # torch on another device => numpy requires an explicit move to cpu
    message = "can not convert data on device 'meta' to numpy"
    with pytest.raises(ValueError, match=message):
        moved.to(array_backend="numpy")

    if torch.cuda.is_available():
        on_cuda = labels.to(array_backend="torch", device="cuda")
        back = on_cuda.to(array_backend="numpy", device="cpu")
        assert isinstance(back.values, np.ndarray)
        np.testing.assert_equal(back.values, labels.values)


def test_values_keepalive():
    # the values of these labels are allocated by metatensor-core, not by Python
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "metatensor-core",
        "tests",
        "keys.mts",
    )
    labels = metatensor.io.load_labels(path)
    reference = labels.values.copy()

    values = labels.values
    cpu_values = labels._cpu_values

    # the cached values should not create a reference cycle, so the labels are freed
    # as soon as they are no longer used, without waiting for the garbage collector
    labels_ref = weakref.ref(labels)
    del labels
    assert labels_ref() is None

    # the values should still be usable after the labels are gone
    np.testing.assert_equal(values, reference)
    np.testing.assert_equal(cpu_values, reference)


def test_cpu_values_keepalive():
    labels = Labels("a", torch.tensor([[0], [1], [2]], dtype=torch.int32))

    # for non-numpy values, the CPU values are a view inside memory owned by
    # metatensor-core
    cpu_values = labels._cpu_values
    assert isinstance(cpu_values, np.ndarray)
    assert not cpu_values.flags.writeable


def test_torch_dimensions_manipulation():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if _tests_utils.can_use_mps_backend():
        devices.append("mps")

    for device in devices:
        labels = Labels(
            names=["a", "b"],
            values=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device),
        )

        # new labels keep the same array type and device as the original
        appended = labels.append("c", torch.tensor([4, 5]))
        assert isinstance(appended.values, torch.Tensor)
        assert appended.values.device == labels.values.device
        assert appended.names == ["a", "b", "c"]
        assert torch.all(appended.values.cpu() == torch.tensor([[0, 1, 4], [2, 3, 5]]))

        inserted = labels.insert(0, "c", torch.tensor([4, 5], device=device))
        assert isinstance(inserted.values, torch.Tensor)
        assert inserted.values.device == labels.values.device
        assert torch.all(inserted.values.cpu() == torch.tensor([[4, 0, 1], [5, 2, 3]]))

        message = (
            "`values` must be a torch Tensor to match the values of these Labels, "
            "got <class 'numpy.ndarray'>"
        )
        with pytest.raises(TypeError, match=message):
            labels.append("c", np.array([4, 5]))

        removed = labels.remove("a")
        assert isinstance(removed.values, torch.Tensor)
        assert removed.values.device == labels.values.device
        assert torch.all(removed.values.cpu() == torch.tensor([[1], [3]]))

        permuted = labels.permute([1, 0])
        assert isinstance(permuted.values, torch.Tensor)
        assert permuted.values.device == labels.values.device
        assert permuted.names == ["b", "a"]
        assert torch.all(permuted.values.cpu() == torch.tensor([[1, 0], [3, 2]]))


def test_array_backend():
    labels = metatensor.Labels.range("a", 3, array_backend="numpy")
    assert type(labels.values) is np.ndarray

    labels = metatensor.Labels.single(array_backend="torch")
    assert isinstance(labels.values, torch.Tensor)

    message = "invalid array_backend 'dlpack', expected one of 'numpy', 'torch'"
    with pytest.raises(ValueError, match=message):
        metatensor.Labels.empty("a", array_backend="dlpack")


def test_to():
    labels = Labels.range("a", 3)

    message = "Labels values must be int32, `dtype` can not be changed"
    with pytest.raises(ValueError, match=message):
        labels.to(np.int64)

    with pytest.raises(ValueError, match=message):
        labels.to(dtype=torch.int32)
