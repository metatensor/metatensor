import ctypes
import sys
import warnings
from typing import NewType, Union

import numpy as np
from ctypes_dlpack import (
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLManagedTensorVersioned,
    DLPackArray,
    DLPackVersion,
    array_as_dlpack,
)

from .._c_api import (
    c_uintptr_t,
    mts_array_t,
    mts_data_movement_t,
    mts_data_origin_t,
)
from .._status import catch_exceptions, check_status


try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    # This NewType is only used for typechecking and documentation purposes. If you are
    # trying to add support for new array types, see `data.array.ArrayWrapper` instead.
    Array = NewType("Array", Union[np.ndarray, torch.Tensor, mts_array_t])
else:
    Array = NewType("Array", Union[np.ndarray, mts_array_t])

Array.__doc__ = """
An ``Array`` contains the actual data stored in a :py:class:`metatensor.TensorBlock`.

This data is manipulated by ``metatensor`` in a completely opaque way: this library does
not know what's inside the arrays appart from a small set of constrains:

- the array contains numeric data (:py:func:`metatensor.load` and
  :py:func:`metatensor.save` additionally requires contiguous arrays of 64-bit IEEE-754
  floating points numbers);
- they are stored as row-major, n-dimensional arrays with at least 2 dimensions;
- it is possible to create new arrays and move data from one array to another.

The actual type of an ``Array`` depends on how the :py:class:`metatensor.TensorBlock` or
:py:class:`metatensor.Labels` was created. Data created from Python can be either
:py:class:`numpy.ndarray`, :py:class:`torch.Tensor`, or :py:class:`jax.Array` (for the
values of blocks) when JAX is installed. Data created outside of Python is accessed
through DLPack, and can be returned as :py:class:`numpy.ndarray`,
:py:class:`torch.Tensor`, :py:class:`jax.Array` or :py:class:`ctypes_dlpack.DLPackArray`
depending on the ``array_backend`` choice made when creating the corresponding Python
object.

JAX arrays can also be traced values, inside :py:func:`jax.jit`, :py:func:`jax.grad`,
:py:func:`jax.vmap`, ...: :py:class:`metatensor.TensorBlock` and
:py:class:`metatensor.TensorMap` are registered as JAX pytrees, with the arrays as
leaves and the metadata as static data. Traced values have no device, metatensor
uses the default JAX device for them. Operations that need the actual data (such as
:py:func:`metatensor.save`) are not available for traced values.
"""


def _register_origin(name):
    from .._c_lib import _get_library

    lib = _get_library()
    origin = mts_data_origin_t(0)
    lib.mts_register_data_origin(name.encode("utf8"), origin)
    return origin.value


def is_numpy_array(array):
    return isinstance(array, np.ndarray)


def is_torch_array(array):
    if not HAS_TORCH:
        return False

    return isinstance(array, torch.Tensor)


def is_jax_array(array):
    # only check for JAX arrays if JAX was already imported, to keep it an optional
    # dependency and to avoid the cost of importing it
    jax = sys.modules.get("jax")
    if jax is None or not isinstance(array, jax.Array):
        return False

    from .._jax import register_pytrees

    register_pytrees()
    return True


def _is_jax_tracer(array):
    jax = sys.modules.get("jax")
    return jax is not None and isinstance(array, jax.core.Tracer)


def _jax_devices(array):
    """
    Get the devices of a JAX array. Traced values do not have a device, and we use
    the default JAX device for them.
    """
    if _is_jax_tracer(array):
        import jax

        return {jax.devices()[0]}

    return array.devices()


_JAX_DLPACK_DEVICES = {}


def _jax_dlpack_device(array):
    """Get the DLPack ``(device_type, device_id)`` of a JAX array."""
    if not _is_jax_tracer(array):
        return array.__dlpack_device__()

    # there is no public API to get the DLPack device of a JAX device, so we create
    # a small array on the device instead. This must be a concrete array, even when
    # called while tracing a function.
    (device,) = _jax_devices(array)
    if device not in _JAX_DLPACK_DEVICES:
        import jax
        import jax.numpy as jnp

        with jax.ensure_compile_time_eval():
            dlpack_device = jnp.zeros((), device=device).__dlpack_device__()
        _JAX_DLPACK_DEVICES[device] = dlpack_device

    return _JAX_DLPACK_DEVICES[device]


def _jax_device(dl_device):
    """Get the JAX device corresponding to a DLPack device."""
    import jax

    platform = {DLDeviceType.kDLCPU: "cpu", DLDeviceType.kDLCUDA: "gpu"}.get(
        dl_device.device_type
    )
    if platform is None:
        raise ValueError(f"unsupported device for JAX arrays: {dl_device.device_type}")
    return jax.devices(platform)[dl_device.device_id]


_NUMPY_STORAGE_ORIGIN = None
_TORCH_STORAGE_ORIGIN = None
_JAX_STORAGE_ORIGIN = None


def _origin_numpy():
    global _NUMPY_STORAGE_ORIGIN
    if _NUMPY_STORAGE_ORIGIN is None:
        _NUMPY_STORAGE_ORIGIN = _register_origin("python.numpy")

    return _NUMPY_STORAGE_ORIGIN


def _origin_pytorch():
    global _TORCH_STORAGE_ORIGIN
    if _TORCH_STORAGE_ORIGIN is None:
        _TORCH_STORAGE_ORIGIN = _register_origin("python.torch")

    return _TORCH_STORAGE_ORIGIN


def _origin_jax():
    global _JAX_STORAGE_ORIGIN
    if _JAX_STORAGE_ORIGIN is None:
        _JAX_STORAGE_ORIGIN = _register_origin("python.jax")

    return _JAX_STORAGE_ORIGIN


if HAS_TORCH:
    torch_dtype = torch.dtype
    torch_device = torch.device

    TORCH_INTEGER_DTYPES = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    }
else:

    class torch_dtype:
        pass

    class torch_device:
        pass

    TORCH_INTEGER_DTYPES = {}


DType = Union[np.dtype, torch_dtype]
"""Type representing a dtype in either numpy or torch"""

Device = Union[str, torch_device]
"""Type representing a device in either numpy or torch"""


def array_backend(array) -> str:
    if is_numpy_array(array):
        return "numpy"
    elif is_torch_array(array):
        return "torch"
    elif is_jax_array(array):
        return "jax"
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_dtype(array) -> DType:
    """Get the dtype of an array"""
    if is_numpy_array(array) or is_torch_array(array) or is_jax_array(array):
        return array.dtype
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_change_dtype(array, dtype: DType, non_blocking: bool):
    """Change the dtype of an array"""
    if is_numpy_array(array):
        return array.astype(dtype, copy=False)
    elif is_torch_array(array):
        return array.to(dtype=dtype, non_blocking=non_blocking, copy=False)
    elif is_jax_array(array):
        return array.astype(dtype)
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_dtype_is_integer(array) -> bool:
    """Check if the dtype of an array is an integer type"""
    if is_numpy_array(array):
        return np.issubdtype(array.dtype, np.integer)
    elif is_torch_array(array):
        # no `is_integer` in torch, despite `is_floating_point` and `is_complex` =(
        return array.dtype in TORCH_INTEGER_DTYPES
    elif is_jax_array(array):
        return np.issubdtype(array.dtype, np.integer)
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_dtype_to_int32(array) -> Array:
    """Convert the dtype of an array to int32"""
    if is_numpy_array(array):
        return array.astype(
            np.int32,
        )
    elif is_torch_array(array):
        return array.to(dtype=torch.int32, copy=False)
    elif is_jax_array(array):
        return array.astype(np.int32)
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_device(array) -> Device:
    """Get the device of an array"""
    if is_numpy_array(array):
        return "cpu"
    elif is_torch_array(array):
        return array.device
    elif is_jax_array(array):
        (device,) = _jax_devices(array)
        return device
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_device_is_cpu(array) -> bool:
    """Check if the device of an array is CPU"""
    if is_numpy_array(array):
        return True
    elif is_torch_array(array):
        return array.device.type == torch.device("cpu").type
    elif is_jax_array(array):
        return all(device.platform == "cpu" for device in _jax_devices(array))
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_change_device(array, device: Device, non_blocking: bool):
    """Change the device of an array"""
    if is_numpy_array(array):
        if str(device) != "cpu":
            raise ValueError(f"can not move numpy array to non-cpu device: {device}")
        return array
    elif is_torch_array(array):
        return array.to(device=device, non_blocking=non_blocking)
    elif is_jax_array(array):
        import jax

        if isinstance(device, str):
            name, _, index = device.partition(":")
            platform = "gpu" if name == "cuda" else name
            device = jax.devices(platform)[int(index or 0)]
        return jax.device_put(array, device)
    else:
        raise TypeError(f"unknown array type: {type(array)}")


def array_change_backend(array, backend: str):
    if is_numpy_array(array):
        if backend == "numpy":
            return array
        elif backend == "torch":
            if not HAS_TORCH:
                raise ModuleNotFoundError(
                    "can not convert to `torch` arrays since PyTorch is not installed"
                )
            else:
                if not array.flags["WRITEABLE"]:
                    # torch.from_numpy requires writeable arrays; copy if needed
                    array = array.copy()
                return torch.from_numpy(array)
        elif backend == "jax":
            import jax.numpy as jnp

            return jnp.asarray(array)
        else:
            raise ValueError(f"unknown array backend: '{backend}'")

    elif is_torch_array(array):
        if backend == "numpy":
            if array.device.type != "cpu":
                raise ValueError(
                    f"can not convert data on device '{array.device}' to numpy, "
                    "move it to 'cpu' first (e.g. with `device='cpu'`)"
                )
            return array.numpy()
        elif backend == "torch":
            return array
        elif backend == "jax":
            import jax.numpy as jnp

            return jnp.from_dlpack(array.detach())
        else:
            raise ValueError(f"unknown array backend: '{backend}'")

    elif is_jax_array(array):
        if backend == "numpy":
            return np.asarray(array)
        elif backend == "torch":
            if not HAS_TORCH:
                raise ModuleNotFoundError(
                    "can not convert to `torch` arrays since PyTorch is not installed"
                )
            return torch.from_dlpack(array)
        elif backend == "jax":
            return array
        else:
            raise ValueError(f"unknown array backend: '{backend}'")

    else:
        raise TypeError(f"unknown array type: {type(array)}")


_DLPACK_TO_NUMPY = {
    (DLDataTypeCode.kDLFloat, 16): np.float16,
    (DLDataTypeCode.kDLFloat, 32): np.float32,
    (DLDataTypeCode.kDLFloat, 64): np.float64,
    (DLDataTypeCode.kDLInt, 8): np.int8,
    (DLDataTypeCode.kDLInt, 16): np.int16,
    (DLDataTypeCode.kDLInt, 32): np.int32,
    (DLDataTypeCode.kDLInt, 64): np.int64,
    (DLDataTypeCode.kDLUInt, 8): np.uint8,
    (DLDataTypeCode.kDLUInt, 16): np.uint16,
    (DLDataTypeCode.kDLUInt, 32): np.uint32,
    (DLDataTypeCode.kDLUInt, 64): np.uint64,
    (DLDataTypeCode.kDLBool, 8): np.bool_,
    (DLDataTypeCode.kDLComplex, 64): np.complex64,
    (DLDataTypeCode.kDLComplex, 128): np.complex128,
}


def dlpack_dtype_to_numpy(dtype):
    """Convert a DLDataType to a numpy dtype."""
    if dtype.lanes != 1:
        raise ValueError(f"unsupported DLDataType: lanes={dtype.lanes} (expected 1)")
    result = _DLPACK_TO_NUMPY.get((dtype.code, dtype.bits))
    if result is None:
        raise ValueError(
            f"unsupported DLDataType: code={dtype.code}, bits={dtype.bits}"
        )
    return result


class ArrayWrapper:
    """Store together some Python array and it's shape as C-compatible data"""

    __slots__ = ["array", "c_shape"]

    def __init__(self, array, c_shape):
        self.array = array
        self.c_shape = c_shape


# We keep wrappers of Python arrays alive by storing a reference to them in this
# dictionary. Each value is stored under the `id(value)` key, which makes sure no two
# values have the same key.
_KNOWN_ARRAY_WRAPPERS = {}

# cache array types by array length, since creating the type everytime is a bit slow
_POSSIBLE_C_SHAPE_TYPES = [ctypes.ARRAY(c_uintptr_t, N) for N in range(64)]


def create_mts_array(array):
    """
    Create a ``mts_array_t`` corresponding to the given ``array``, which should be
    a :py:class:`numpy.ndarray`, a :py:class:`torch.Tensor`, or a
    :py:class:`jax.Array`.
    """
    c_shape = _POSSIBLE_C_SHAPE_TYPES[len(array.shape)]()
    c_shape[:] = array.shape

    wrapper = ArrayWrapper(array, c_shape)

    if is_numpy_array(array):
        mts_array_origin = _MTS_ARRAY_ORIGIN_NUMPY
        mts_array_device = _MTS_ARRAY_DEVICE_NUMPY
        mts_array_dtype = _MTS_ARRAY_DTYPE_NUMPY
    elif is_torch_array(array):
        mts_array_origin = _MTS_ARRAY_ORIGIN_PYTORCH
        mts_array_device = _MTS_ARRAY_DEVICE_PYTORCH
        mts_array_dtype = _MTS_ARRAY_DTYPE_PYTORCH
    elif is_jax_array(array):
        mts_array_origin = _MTS_ARRAY_ORIGIN_JAX
        mts_array_device = _MTS_ARRAY_DEVICE_JAX
        # JAX arrays use NumPy dtypes
        mts_array_dtype = _MTS_ARRAY_DTYPE_NUMPY
    else:
        raise ValueError(f"unknown array type: {type(array)}")

    global _KNOWN_ARRAY_WRAPPERS
    _KNOWN_ARRAY_WRAPPERS[id(wrapper)] = wrapper

    mts_array = mts_array_t.from_buffer_copy(_DEFAULT_MTS_ARRAY)

    # we use id(wrapper) as the C API user-data "pointer", since we can use it together
    # with `_KNOWN_ARRAY_WRAPPERS` to recover the corresponding Python object.
    mts_array.ptr = id(wrapper)
    mts_array.origin = mts_array_origin
    mts_array.device = mts_array_device
    mts_array.dtype = mts_array_dtype

    return mts_array


@catch_exceptions
def _mts_array_shape(this, shape_ptr, shape_count):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]

    shape_ptr[0] = wrapper.c_shape
    shape_count[0] = len(wrapper.c_shape)


@catch_exceptions
def _mts_array_reshape(this, shape_ptr, shape_count):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]

    shape = []
    for i in range(shape_count):
        shape.append(shape_ptr[i])

    wrapper.array = wrapper.array.reshape(shape)
    wrapper.c_shape = _POSSIBLE_C_SHAPE_TYPES[len(shape)]()
    wrapper.c_shape[:] = shape


@catch_exceptions
def _mts_array_swap_axes(this, axis_1, axis_2):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    wrapper.array = wrapper.array.swapaxes(axis_1, axis_2)

    shape = wrapper.array.shape
    wrapper.c_shape = _POSSIBLE_C_SHAPE_TYPES[len(shape)]()
    wrapper.c_shape[:] = shape


def _extract_scalar_from_mts_array(mts_array):
    """
    Extract a scalar value from an mts_array_t using as_dlpack.

    This is the generic, safe way to get data from any array implementation,
    not just Python wrappers.
    """
    # Get shape to verify it's a scalar
    shape_ptr = ctypes.POINTER(c_uintptr_t)()
    shape_count = c_uintptr_t()
    status = mts_array.shape(
        mts_array.ptr, ctypes.byref(shape_ptr), ctypes.byref(shape_count)
    )
    check_status(status)

    if shape_count.value != 0:
        shape = [shape_ptr[i] for i in range(shape_count.value)]
        raise ValueError(f"`fill_value` must be a single scalar, got shape {shape}")

    # Use as_dlpack to get the data
    dl_managed_ptr = ctypes.POINTER(DLManagedTensorVersioned)()
    device = DLDevice(device_type=DLDeviceType.kDLCPU, device_id=0)
    version = DLPackVersion(major=1, minor=0)
    status = mts_array.as_dlpack(
        mts_array.ptr,
        ctypes.byref(dl_managed_ptr),
        device,
        None,
        version,
    )
    check_status(status)

    array = np.from_dlpack(DLPackArray(dl_managed_ptr))
    return array[()]


@catch_exceptions
def _mts_array_create(this, shape_ptr, shape_count, fill_value, new_array):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]

    shape = []
    for i in range(shape_count):
        shape.append(shape_ptr[i])
    dtype = wrapper.array.dtype

    # Extract the scalar fill value from the fill_value mts_array_t using as_dlpack
    scalar = _extract_scalar_from_mts_array(fill_value)

    if is_numpy_array(wrapper.array):
        array = np.full(shape, scalar, dtype=dtype)
    elif is_torch_array(wrapper.array):
        array = torch.full(shape, scalar, dtype=dtype, device=wrapper.array.device)
    elif is_jax_array(wrapper.array):
        import jax.numpy as jnp

        (device,) = _jax_devices(wrapper.array)
        array = jnp.full(shape, scalar, dtype=dtype, device=device)

    if ctypes.cast(fill_value.destroy, ctypes.c_void_p).value is not None:
        fill_value.destroy(fill_value.ptr)

    new_array[0] = create_mts_array(array)


@catch_exceptions
def _mts_array_copy(this, device, new_array):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]

    if is_numpy_array(wrapper.array):
        if device.device_type != DLDeviceType.kDLCPU:
            raise ValueError(
                f"can not copy numpy array to non-cpu device: {device.device_type}"
            )
        array = wrapper.array.copy()
    elif is_torch_array(wrapper.array):
        array = wrapper.array

        if array.device.type == "meta":
            # for some reason, meta device is not supported by __dlpack_device__
            current_device = DLDeviceType.kDLExtDev
            current_id = 0
        else:
            (current_device, current_id) = wrapper.array.__dlpack_device__()

        if current_device != device.device_type or current_id != device.device_id:
            dlpack = wrapper.array.__dlpack__(
                dl_device=(device.device_type.value, int(device.device_id)),
                max_version=(1, 0),
            )
            array = torch.from_dlpack(dlpack)
        else:
            array = wrapper.array.clone()
    elif is_jax_array(wrapper.array):
        import jax
        import jax.numpy as jnp

        target = _jax_device(device)
        if target in _jax_devices(wrapper.array):
            array = jnp.array(wrapper.array, copy=True)
        else:
            array = jax.device_put(wrapper.array, target)

    new_array[0] = create_mts_array(array)


@catch_exceptions
def _mts_array_destroy(this):
    del _KNOWN_ARRAY_WRAPPERS[this]


@catch_exceptions
def _mts_array_move_data(
    this,
    input,
    movements_ptr,
    movements_count,
):
    output_wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    output = output_wrapper.array
    input = _KNOWN_ARRAY_WRAPPERS[input].array

    if is_jax_array(output):
        # JAX arrays are immutable: the assignments below go through `.at[].set()`,
        # and the new array replaces the one stored in the wrapper
        output = _JaxSetter(output)

    if movements_count == 0:
        return

    # mts_data_movement_t has 5 c_uintptr_t fields. The memory is owned by
    # metatensor-core and freed after this call, so we copy it: JAX keeps index
    # arrays by reference inside jax.jit, and only reads them later.
    assert len(mts_data_movement_t._fields_) == 5
    movements = np.ctypeslib.as_array(
        ctypes.cast(movements_ptr, ctypes.POINTER(c_uintptr_t)),
        shape=(movements_count, 5),
    ).copy()

    # Check if we can use the optimized path (all moves have same property structure)
    #
    # We want to check if all rows have the same values for columns 2, 3, 4 (i.e.
    # `properties_start_in`, `properties_start_out`, and `properties_length`)
    #
    # We can do this by checking if the min and max of each column are equal.
    # This is faster than `np.all(movements[:, 2:] == movements[0, 2:])` because
    # it avoids creating the large intermediate boolean array.
    props = movements[:, 2:]
    min_props = props.min(axis=0)
    max_props = props.max(axis=0)

    if np.all(min_props == max_props):
        sample_in = movements[:, 0]
        sample_out = movements[:, 1]
        property_start_in = int(min_props[0])
        property_start_out = int(min_props[1])
        property_len = int(min_props[2])

        # If sample_in/sample_out are just arange, we can use slice
        # Check if sample_in is contiguous
        s_in_min = int(sample_in.min())
        s_in_max = int(sample_in.max())
        if (s_in_max - s_in_min + 1) == len(sample_in):
            if np.all(sample_in == np.arange(s_in_min, s_in_max + 1)):
                sample_in = slice(s_in_min, s_in_max + 1)

        # Check if sample_out is contiguous
        s_out_min = int(sample_out.min())
        s_out_max = int(sample_out.max())
        if (s_out_max - s_out_min + 1) == len(sample_out):
            if np.all(sample_out == np.arange(s_out_min, s_out_max + 1)):
                sample_out = slice(s_out_min, s_out_max + 1)

        output[
            sample_out, ..., property_start_out : property_start_out + property_len
        ] = input[sample_in, ..., property_start_in : property_start_in + property_len]

    else:
        for i in range(movements_count):
            sample_in = int(movements[i, 0])
            sample_out = int(movements[i, 1])
            property_start_in = int(movements[i, 2])
            property_start_out = int(movements[i, 3])
            property_len = int(movements[i, 4])

            output[
                sample_out, ..., property_start_out : property_start_out + property_len
            ] = input[
                sample_in, ..., property_start_in : property_start_in + property_len
            ]

    if isinstance(output, _JaxSetter):
        output_wrapper.array = output.array


class _JaxSetter:
    """Turn ``x[index] = value`` into ``x = x.at[index].set(value)`` for JAX arrays."""

    __slots__ = ["array"]

    def __init__(self, array):
        self.array = array

    def __setitem__(self, index, value):
        self.array = self.array.at[index].set(value)


@catch_exceptions
def _mts_array_as_dlpack(this, dl_managed_tensor_ptr_ptr, device, stream, max_version):
    """
    Implementation of ``mts_array_t.as_dlpack``.

    This function calls the array's __dlpack__ method, gets the PyCapsule, extracts the
    raw pointer, and transfers ownership to the C-API caller.
    """
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    if _is_jax_tracer(wrapper.array):
        raise ValueError(
            "can not access the data of a traced JAX array (inside jax.jit, jax.grad, "
            "jax.vmap, ...), this operation is only available for concrete arrays"
        )

    stream = None if not stream else stream.contents
    versioned_ptr = array_as_dlpack(
        wrapper.array, dl_device=device, stream=stream, max_version=max_version
    )

    dl_managed_tensor_ptr_ptr[0] = versioned_ptr
    return


@catch_exceptions
def _mts_array_from_dlpack(this, dl_tensor, new_array):
    """
    Implementation of `mts_array_t.from_dlpack`.

    This function takes ownership of the given `DLManagedTensorVersioned` pointer
    and creates a new array from it.
    """

    wrapper = _KNOWN_ARRAY_WRAPPERS[this]

    if is_numpy_array(wrapper.array):
        array = np.from_dlpack(DLPackArray(dl_tensor))
    elif is_torch_array(wrapper.array):
        array = torch.from_dlpack(DLPackArray(dl_tensor))
    elif is_jax_array(wrapper.array):
        import jax.numpy as jnp

        array = jnp.from_dlpack(DLPackArray(dl_tensor))
    else:
        raise ValueError(f"unknown array type: {type(wrapper.array)}")

    new_array[0] = create_mts_array(array)


# ============================================================================ #
# Setup mts_array_t function pointers
# ============================================================================ #


def _cast_to_ctype_functype(function, field_name):
    for name, klass in mts_array_t._fields_:
        if name == field_name:
            return klass(function)

    raise ValueError(f"no field named {field_name} in mts_array_t")


_MTS_ARRAY_SHAPE = _cast_to_ctype_functype(_mts_array_shape, "shape")
_MTS_ARRAY_RESHAPE = _cast_to_ctype_functype(_mts_array_reshape, "reshape")
_MTS_ARRAY_SWAP_AXES = _cast_to_ctype_functype(_mts_array_swap_axes, "swap_axes")
_MTS_ARRAY_CREATE = _cast_to_ctype_functype(_mts_array_create, "create")
_MTS_ARRAY_COPY = _cast_to_ctype_functype(_mts_array_copy, "copy")
_MTS_ARRAY_DESTROY = _cast_to_ctype_functype(_mts_array_destroy, "destroy")
_MTS_ARRAY_MOVE_DATA = _cast_to_ctype_functype(_mts_array_move_data, "move_data")
_MTS_ARRAY_AS_DLPACK = _cast_to_ctype_functype(_mts_array_as_dlpack, "as_dlpack")
_MTS_ARRAY_FROM_DLPACK = _cast_to_ctype_functype(_mts_array_from_dlpack, "from_dlpack")


@catch_exceptions
def mts_array_origin_numpy(this, origin):
    origin[0] = _origin_numpy()


@catch_exceptions
def mts_array_origin_pytorch(this, origin):
    origin[0] = _origin_pytorch()


@catch_exceptions
def mts_array_origin_jax(this, origin):
    origin[0] = _origin_jax()


_MTS_ARRAY_ORIGIN_NUMPY = _cast_to_ctype_functype(mts_array_origin_numpy, "origin")
_MTS_ARRAY_ORIGIN_JAX = _cast_to_ctype_functype(mts_array_origin_jax, "origin")
_MTS_ARRAY_ORIGIN_PYTORCH = _cast_to_ctype_functype(mts_array_origin_pytorch, "origin")


@catch_exceptions
def _mts_array_device_numpy(this, device_ptr):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    array = wrapper.array
    try:
        device_type, device_id = array.__dlpack_device__()
        device_ptr[0] = DLDevice(device_type=device_type, device_id=device_id)
    except Exception:
        # Fallback for older numpy versions that don't have __dlpack_device__
        device_ptr[0] = DLDevice(device_type=DLDeviceType.kDLCPU, device_id=0)


@catch_exceptions
def _mts_array_device_pytorch(this, device_ptr):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    tensor = wrapper.array
    try:
        device_type, device_id = tensor.__dlpack_device__()
        device_ptr[0] = DLDevice(device_type=device_type, device_id=device_id)
    except Exception as e:
        # Fallback for older torch version that don't support all devices in
        # `__dlpack_device__``
        torch_dev = tensor.device
        device_id = torch_dev.index if torch_dev.index is not None else 0
        if torch_dev.type == "meta":
            device_ptr[0] = DLDevice(
                device_type=DLDeviceType.kDLExtDev, device_id=device_id
            )
        elif torch_dev.type == "mps":
            device_ptr[0] = DLDevice(
                device_type=DLDeviceType.kDLMetal, device_id=device_id
            )
        else:
            raise ValueError(
                f"__dlpack_device__ failed for tensor with device={torch_dev}"
            ) from e


@catch_exceptions
def _mts_array_device_jax(this, device_ptr):
    array = _KNOWN_ARRAY_WRAPPERS[this].array
    device_type, device_id = _jax_dlpack_device(array)
    device_ptr[0] = DLDevice(device_type=device_type, device_id=device_id)


_MTS_ARRAY_DEVICE_NUMPY = _cast_to_ctype_functype(_mts_array_device_numpy, "device")
_MTS_ARRAY_DEVICE_PYTORCH = _cast_to_ctype_functype(_mts_array_device_pytorch, "device")
_MTS_ARRAY_DEVICE_JAX = _cast_to_ctype_functype(_mts_array_device_jax, "device")


# DLPack dtype type codes
_KDLINT = 0
_KDLUINT = 1
_KDLFLOAT = 2
_KDLBFLOAT = 4
_KDLCOMPLEX = 5
_KDLBOOL = 6

# Numpy dtype.kind -> (DLDataType code, use dtype.itemsize for bits)
_NUMPY_KIND_TO_DLPACK = {
    "f": _KDLFLOAT,
    "i": _KDLINT,
    "u": _KDLUINT,
    "b": _KDLBOOL,
    "c": _KDLCOMPLEX,
}

# Torch scalar type name -> (code, bits)
_TORCH_DTYPE_TO_DLPACK = {}
if HAS_TORCH:
    _TORCH_DTYPE_TO_DLPACK = {
        torch.float16: (_KDLFLOAT, 16),
        torch.float32: (_KDLFLOAT, 32),
        torch.float64: (_KDLFLOAT, 64),
        torch.bfloat16: (_KDLBFLOAT, 16),
        torch.int8: (_KDLINT, 8),
        torch.int16: (_KDLINT, 16),
        torch.int32: (_KDLINT, 32),
        torch.int64: (_KDLINT, 64),
        torch.uint8: (_KDLUINT, 8),
        torch.bool: (_KDLBOOL, 8),
        torch.complex64: (_KDLCOMPLEX, 64),
        torch.complex128: (_KDLCOMPLEX, 128),
    }


@catch_exceptions
def _mts_array_dtype_numpy(this, dtype_ptr):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    dt = wrapper.array.dtype
    code = _NUMPY_KIND_TO_DLPACK.get(dt.kind)
    if code is None:
        raise ValueError(f"unsupported numpy dtype kind: '{dt.kind}' ({dt})")
    dtype_ptr[0] = DLDataType(code=code, bits=dt.itemsize * 8, lanes=1)


@catch_exceptions
def _mts_array_dtype_pytorch(this, dtype_ptr):
    wrapper = _KNOWN_ARRAY_WRAPPERS[this]
    dt = wrapper.array.dtype
    entry = _TORCH_DTYPE_TO_DLPACK.get(dt)
    if entry is None:
        raise ValueError(f"unsupported torch dtype: {dt}")
    code, bits = entry
    dtype_ptr[0] = DLDataType(code=code, bits=bits, lanes=1)


_MTS_ARRAY_DTYPE_NUMPY = _cast_to_ctype_functype(_mts_array_dtype_numpy, "dtype")
_MTS_ARRAY_DTYPE_PYTORCH = _cast_to_ctype_functype(_mts_array_dtype_pytorch, "dtype")


@catch_exceptions
def _mts_array_dummy_origin(this, origin_ptr):
    raise RuntimeError("this is a dummy function that should never be called")


@catch_exceptions
def _mts_array_dummy_dtype(this, dtype_ptr):
    raise RuntimeError("this is a dummy function that should never be called")


@catch_exceptions
def _mts_array_dummy_device(this, device_ptr):
    raise RuntimeError("this is a dummy function that should never be called")


_MTS_ARRAY_DUMMY_ORIGIN = _cast_to_ctype_functype(_mts_array_dummy_origin, "origin")
_MTS_ARRAY_DUMMY_DTYPE = _cast_to_ctype_functype(_mts_array_dummy_dtype, "dtype")
_MTS_ARRAY_DUMMY_DEVICE = _cast_to_ctype_functype(_mts_array_dummy_device, "device")

# The default value for all Python-provided `mts_array_t`. Only the first two members
# will change, having a pre-allocated instance will make it faster to create new ones
# with `mts_array_t.from_buffer_copy`.
_DEFAULT_MTS_ARRAY = mts_array_t(
    ptr=0,
    destroy=_MTS_ARRAY_DESTROY,
    origin=_MTS_ARRAY_DUMMY_ORIGIN,
    device=_MTS_ARRAY_DUMMY_DEVICE,
    dtype=_MTS_ARRAY_DUMMY_DTYPE,
    as_dlpack=_MTS_ARRAY_AS_DLPACK,
    from_dlpack=_MTS_ARRAY_FROM_DLPACK,
    shape=_MTS_ARRAY_SHAPE,
    reshape=_MTS_ARRAY_RESHAPE,
    swap_axes=_MTS_ARRAY_SWAP_AXES,
    create=_MTS_ARRAY_CREATE,
    copy=_MTS_ARRAY_COPY,
    move_data=_MTS_ARRAY_MOVE_DATA,
)


def to_arguments_parse(context, *args, **kwargs):
    """
    Parse arguments to the various `to()` functions, returning ``dtype``, ``device``
    and ``array_backend``.
    """
    dtype = kwargs.get("dtype")
    device = kwargs.get("device")
    array_backend = kwargs.get("array_backend")

    if "arrays" in kwargs:
        if array_backend is not None:
            raise ValueError(
                f"can not give both `arrays` and `array_backend` in {context}"
            )

        warnings.warn(
            f"the `arrays` parameter of {context} is deprecated, "
            "please use `array_backend` instead",
            DeprecationWarning,
            stacklevel=3,
        )
        array_backend = kwargs["arrays"]

    jax = sys.modules.get("jax")
    for positional in args:
        if isinstance(positional, Device) or (
            jax is not None and isinstance(positional, jax.Device)
        ):
            if device is None:
                device = positional
                continue
            else:
                raise ValueError(f"can not give a device twice in {context}")
        elif isinstance(positional, DType):
            if dtype is None:
                dtype = positional
                continue
            else:
                raise ValueError(f"can not give a dtype twice in {context}")
        else:
            # checking for numpy dtype is a bit more complex,
            # since a lof of things can be dtypes in numpy
            try:
                positional_as_dtype = np.dtype(positional)
            except TypeError:
                # failed to parse as a dtype, this should end up in the TypeError below
                positional_as_dtype = np.object_

            if np.issubdtype(positional_as_dtype, np.number):
                if dtype is None:
                    dtype = positional
                    continue
                else:
                    raise ValueError(f"can not give a dtype twice in {context}")

        raise TypeError(f"unexpected type in {context}: {type(positional)}")

    return dtype, device, array_backend
