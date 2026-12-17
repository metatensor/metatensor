#pragma once

#include <cassert>
#include <cstring>

#include <array>
#include <string>
#include <memory>
#include <vector>
#include <algorithm>
#include <functional>
#include <type_traits>
#include <initializer_list>

#include <metatensor.h>

#include "./errors.hpp"

namespace metatensor {
    class DataArrayBase;

namespace details {
    /// Compute the product of all values in the `shape` vector
    template<typename Shape>
    inline size_t product(const Shape& shape) {
        size_t result = 1;
        for (auto size: shape) {
            result *= static_cast<size_t>(size);
        }
        return result;
    }

    template<typename Shape>
    inline std::vector<int64_t> contiguous_strides(const Shape& shape) {
        auto strides = std::vector<int64_t>(shape.size(), 1);
        if (shape.empty()) {
            return strides;
        }

        for (size_t i = shape.size(); i > 1; --i) {
            auto dim = i - 1;
            strides[dim - 1] = strides[dim] * static_cast<int64_t>(shape[dim]);
        }
        return strides;
    }

    template<typename Shape>
    inline bool is_row_major_contiguous(const Shape& shape, const std::vector<int64_t>& strides) {
        if (shape.size() != strides.size()) {
            return false;
        }

        int64_t expected_stride = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            auto dim = i - 1;
            if (static_cast<int64_t>(shape[dim]) != 1 && strides[dim] != expected_stride) {
                return false;
            }
            expected_stride *= static_cast<int64_t>(shape[dim]);
        }

        return true;
    }

    /// Get the N-dimensional index corresponding to the given linear `index`
    /// and array `shape`, assuming row-major order. This is the inverse of
    /// `linear_index`.
    inline std::vector<size_t> cartesian_index(const std::vector<size_t>& shape, size_t index) {
        auto result = std::vector<size_t>(shape.size(), 0);
        for (size_t i=shape.size(); i>0; i--) {
            auto dim = i - 1;
            result[dim] = index % shape[dim];
            index = index / shape[dim];
        }
        assert(index == 0);
        return result;
    }

    /// Get the linear index corresponding to the N-dimensional
    /// `index[index_size]`, according to the given array `shape`
    inline size_t linear_index(const std::vector<size_t>& shape, const size_t* index, size_t index_size) {
        assert(index_size != 0);
        assert(index_size == shape.size());

        if (index_size == 1) {
            assert(index[0] < shape[0] && "out of bounds");
            return index[0];
        } else {
            assert(index[0] < shape[0]);
            auto linear_index = index[0];
            for (size_t i=1; i<index_size; i++) {
                assert(index[i] < shape[i] && "out of bounds");
                linear_index *= shape[i];
                linear_index += index[i];
            }

            return linear_index;
        }
    }

    template<size_t N>
    size_t linear_index(const std::vector<size_t>& shape, const std::array<size_t, N>& index) {
        return linear_index(shape, index.data(), index.size());
    }

    inline size_t linear_index(const std::vector<size_t>& shape, const std::vector<size_t>& index) {
        return linear_index(shape, index.data(), index.size());
    }

    mts_status_t default_create_array(
        const uintptr_t* shape_ptr,
        uintptr_t shape_count,
        DLDataType dtype,
        mts_array_t* array
    ) noexcept;

    /// Create an `EmptyDataArray` matching the given runtime `dtype`.
    std::unique_ptr<DataArrayBase> create_empty_array(
        std::vector<uintptr_t> shape,
        DLDataType dtype
    );

    /**
     * @brief DLTensor resource bundle
     *
     * Owns metadata
     */
    struct DLPackContextBase {
        /// Shape of the array
        std::vector<int64_t> shape;
        /// Strides of the array, in number of elements (not bytes)
        std::vector<int64_t> strides;
        virtual ~DLPackContextBase() = default;
    };

    /**
     * @brief Derived and typed DLTensor storage context
     *
     * Owns a pointer to a shared buffer
     */
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    struct DLPackContext : DLPackContextBase {
        /// Shared pointer to the data buffer, which keeps the data alive as
        /// long as required.
        std::shared_ptr<std::vector<T>> data;
    };

    /**
     * @brief C style deleter for DLPack
     *
     * Destroys metadata and decrements the shared pointer.
     */
    DLPACK_EXTERN_C inline void DLPackDeleter(DLManagedTensorVersioned* self) noexcept {
        if (self != nullptr) {
            // manager_ctx points to a DLPackContextBase (allocated with new)
            auto* ctx = static_cast<DLPackContextBase*>(self->manager_ctx);
            // avoid reuse after free
            self->manager_ctx = nullptr;
            // delete is polymorphic so it will destroys the derived DLPackContext<T>
            delete ctx;
            delete self;
        }
    }

    /// Map a C++ arithmetic type to the corresponding DLDataType.
    template<typename T>
    DLDataType dtype_of() {
        static_assert(std::is_arithmetic_v<T>, "dtype_of requires an arithmetic type");
        DLDataType dt;
        dt.lanes = 1;
        dt.bits = static_cast<uint8_t>(sizeof(T) * 8);
        if constexpr (std::is_floating_point_v<T>) {
            dt.code = kDLFloat;
        } else if constexpr (std::is_same_v<T, bool>) {
            dt.code = kDLBool;
        } else if constexpr (std::is_signed_v<T>) {
            dt.code = kDLInt;
        } else {
            dt.code = kDLUInt;
        }
        return dt;
    }

    /// Map a C++ logical type to the storage type used to hold its data.
    template<typename T>
    struct storage_type_of { using type = T; };

    /// `bool` is special-cased to `uint8_t` because of the stupid
    /// `std::vector<bool>` specialization.
    template<>
    struct storage_type_of<bool> { using type = uint8_t; };

    /// All other types are stored directly
    template<typename T>
    using storage_type_t = typename storage_type_of<T>::type;

    /// Check whether a DLDataType matches the C++ type T.
    ///
    /// Returns true when code, bits **and** lanes all match.
    template<typename T>
    bool dlpack_dtype_matches(DLDataType dtype) {
        auto expected = dtype_of<T>();
        return dtype.code == expected.code
            && dtype.bits == expected.bits
            && dtype.lanes == expected.lanes;
    }

    template<typename Lhs, typename Rhs>
    bool arrays_equal(const Lhs& lhs, const Rhs& rhs) {
        if (lhs.shape() != rhs.shape()) {
            return false;
        }

        using lhs_data_t = std::remove_cv_t<std::remove_pointer_t<decltype(lhs.data())>>;
        using rhs_data_t = std::remove_cv_t<std::remove_pointer_t<decltype(rhs.data())>>;

        static_assert(std::is_same_v<lhs_data_t, rhs_data_t>, "data types of lhs and rhs must be the same");

        auto shape = lhs.shape();
        auto n_elements = details::product(shape);

        if (n_elements == 0) {
            return true;
        }

        if (lhs.is_contiguous() && rhs.is_contiguous()) {
            if (std::is_integral_v<lhs_data_t>) {
                // compare integers with memcmp
                return std::memcmp(lhs.data(), rhs.data(), sizeof(lhs_data_t) * n_elements) == 0;
            }

            // make sure to handle NaN and ±0.0 correctly when comparing
            // floating point data by comparing element-wise instead of using
            // memcmp
            const auto* lhs_ptr = lhs.data();
            const auto* rhs_ptr = rhs.data();
            for (size_t i=0; i<n_elements; i++) {
                if (lhs_ptr[i] != rhs_ptr[i]) {
                    return false;
                }
            }
            return true;
        }

        auto lhs_strides = lhs.strides();
        auto rhs_strides = rhs.strides();

        assert(lhs_strides.size() == shape.size());
        assert(rhs_strides.size() == shape.size());

        auto ndim = shape.size();
        auto indices = std::vector<int64_t>(ndim, 0);
        const auto* lhs_ptr = lhs.data();
        const auto* rhs_ptr = rhs.data();

        for (size_t i = 0; i < n_elements; i++) {
            int64_t lhs_offset = 0;
            int64_t rhs_offset = 0;
            for (size_t dim = 0; dim < ndim; dim++) {
                lhs_offset += indices[dim] * lhs_strides[dim];
                rhs_offset += indices[dim] * rhs_strides[dim];
            }

            if (lhs_ptr[lhs_offset] != rhs_ptr[rhs_offset]) {
                return false;
            }

            for (size_t dim = ndim; dim > 0; dim--) {
                auto d = dim - 1;
                indices[d]++;
                if (indices[d] < static_cast<int64_t>(shape[d])) {
                    break;
                }
                indices[d] = 0;
            }
        }

        return true;
    }

    template <typename T>
    std::vector<storage_type_t<T>> vector_from_dlpack(const DLTensor& dl_tensor) {
        auto expected_dtype = details::dtype_of<T>();
        if (dl_tensor.dtype.code != expected_dtype.code ||
            dl_tensor.dtype.bits != expected_dtype.bits ||
            dl_tensor.dtype.lanes != expected_dtype.lanes
        ) {
            throw Error(
                "DLPack dtype does not match the requested C++ type: "
                "DLPack tensor has dtype (code=" + std::to_string(dl_tensor.dtype.code)
                + ", bits=" + std::to_string(dl_tensor.dtype.bits)
                + ", lanes=" + std::to_string(dl_tensor.dtype.lanes)
                + ") which does not match the expected dtype "
                + "(code=" + std::to_string(expected_dtype.code)
                + ", bits=" + std::to_string(expected_dtype.bits)
                + ", lanes=" + std::to_string(expected_dtype.lanes) + ")"
            );
        }

        const auto* byte_ptr = static_cast<const char*>(dl_tensor.data);
        const auto* data_ptr = reinterpret_cast<const storage_type_t<T>*>(byte_ptr + dl_tensor.byte_offset);

        if (dl_tensor.ndim == 0) {
            return std::vector<storage_type_t<T>>{
                *static_cast<const storage_type_t<T>*>(dl_tensor.data),
            };
        }

        auto* shape = dl_tensor.shape;
        assert(shape != nullptr);

        auto* strides = dl_tensor.strides;
        bool allocated_strides = false;
        bool is_contiguous = true;
        if (strides == nullptr) {
            allocated_strides = true;
            // If strides is null, the tensor is assumed to be contiguous in row-major order
            strides = new int64_t[static_cast<size_t>(dl_tensor.ndim)];
            strides[dl_tensor.ndim - 1] = 1;
            for (int i = dl_tensor.ndim - 2; i >= 0; --i) {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        } else {
            auto shape_vec = std::vector<int64_t>(shape, shape + dl_tensor.ndim);
            auto strides_vec = std::vector<int64_t>(strides, strides + dl_tensor.ndim);
            is_contiguous = details::is_row_major_contiguous(shape_vec, strides_vec);
        }

        size_t num_elements = 1;
        for (int i = 0; i < dl_tensor.ndim; i++) {
            num_elements *= static_cast<size_t>(shape[i]);
        }
        auto ndim = static_cast<size_t>(dl_tensor.ndim);

        std::vector<storage_type_t<T>> data;
        if (is_contiguous) {
            // If the tensor is contiguous, we can directly use the data pointer
            data = std::vector<storage_type_t<T>>(data_ptr, data_ptr + num_elements);
        } else {
            // copy elements one by one using the shape and stride information
            data.reserve(num_elements);

            std::vector<int64_t> indices(ndim, 0);
            for (size_t i = 0; i < num_elements; i++) {
                // Calculate the offset for the current index
                int64_t offset = 0;
                for (size_t dim = 0; dim < ndim; dim++) {
                    offset += indices[dim] * strides[dim];
                }
                data.push_back(data_ptr[offset]);

                // Increment indices
                for (size_t dim =0; dim < ndim; dim++) {
                    indices[dim]++;
                    if (indices[dim] < shape[dim]) {
                        break;
                    }
                    indices[dim] = 0;
                }
            }
        }

        if (allocated_strides) {
            delete[] strides;
        }

        return data;
    }
} // namespace details


/// Read-only N-dimensional array that owns a DLPack managed tensor.
///
/// `DLPackArray<T>` takes ownership of a `DLManagedTensorVersioned*` and calls
/// its deleter on destruction. It exposes a read-only view of the underlying
/// data (`.data()`, `.shape()`, `operator()`).
///
/// Move-only: copy construction and copy assignment are deleted.
template<typename T>
class DLPackArray {
public:
    /// Create an empty `DLPackArray`
    DLPackArray() noexcept: managed_(nullptr), data_(nullptr) {}

    /// Create a `DLPackArray` that takes ownership of `managed`.
    ///
    /// Validates that the DLPack dtype matches `T` (code, bits, and
    /// `lanes == 1`). Throws `metatensor::Error` on mismatch and cleans up
    /// the managed tensor before throwing.
    explicit DLPackArray(DLManagedTensorVersioned* managed):
        managed_(managed),
        data_(nullptr)
    {
        (void)reserved_;

        if (managed_ == nullptr) {
            shape_ = {};
            strides_ = {};
            return;
        }

        auto& tensor = managed_->dl_tensor;

        if (!details::dlpack_dtype_matches<T>(tensor.dtype)) {
            // Copy dtype before calling deleter, which frees managed_
            auto dtype = tensor.dtype;
            if (managed_->deleter != nullptr) {
                managed_->deleter(managed_);
            }
            managed_ = nullptr;
            throw Error(
                "DLPackArray dtype mismatch: DLPack tensor has dtype "
                "(code=" + std::to_string(dtype.code)
                + ", bits=" + std::to_string(dtype.bits)
                + ", lanes=" + std::to_string(dtype.lanes)
                + ") which does not match the requested C++ type (sizeof="
                + std::to_string(sizeof(T)) + ")"
            );
        }

        data_ = reinterpret_cast<T*>(
            static_cast<char*>(tensor.data) + tensor.byte_offset
        );
        for (int32_t i = 0; i < tensor.ndim; ++i) {
            shape_.push_back(static_cast<size_t>(tensor.shape[i]));
        }

        if (tensor.ndim == 0) {
            strides_ = {};
        } else if (tensor.strides == nullptr) {
            strides_ = details::contiguous_strides(shape_);
        } else {
            strides_.assign(tensor.strides, tensor.strides + tensor.ndim);
        }
    }

    ~DLPackArray() noexcept {
        if (managed_ != nullptr && managed_->deleter != nullptr) {
            managed_->deleter(managed_);
        }
    }

    /// DLPackArray is not copy-constructible
    DLPackArray(const DLPackArray&) = delete;
    /// DLPackArray can not be copy-assigned
    DLPackArray& operator=(const DLPackArray&) = delete;

    /// DLPackArray is move-constructible
    DLPackArray(DLPackArray&& other) noexcept: DLPackArray() {
        *this = std::move(other);
    }

    /// DLPackArray can be move-assigned
    DLPackArray& operator=(DLPackArray&& other) noexcept {
        if (managed_ != nullptr && managed_->deleter != nullptr) {
            managed_->deleter(managed_);
        }

        managed_ = other.managed_;
        other.managed_ = nullptr;

        data_ = other.data_;
        other.data_ = nullptr;

        shape_ = std::move(other.shape_);
        strides_ = std::move(other.strides_);

        return *this;
    }

    /// Get the DLDevice for this array.
    ///
    /// Returns `{kDLCPU, 0}` if the array is empty (null managed tensor).
    DLDevice device() const {
        if (managed_ == nullptr) {
            return {kDLCPU, 0};
        }
        return managed_->dl_tensor.device;
    }

    /// Get the DLDataType for this array.
    DLDataType dtype() const {
        if (managed_ == nullptr) {
            throw Error("empty DLPackArray has no dtype");
        }
        return managed_->dl_tensor.dtype;
    }

    /// Get the value inside this `DLPackArray` at the given index
    ///
    /// ```
    /// auto array = DLPackArray<double>(...);
    ///
    /// double value = array(2, 3, 1);
    /// ```
    template<typename ...Args>
    T operator()(Args... args) const & {
        if (managed_ != nullptr && managed_->dl_tensor.device.device_type != kDLCPU) {
            throw Error(
                "can not index into a DLPackArray on a non-CPU device"
            );
        }
        auto index = std::array<size_t, sizeof... (Args)>{static_cast<size_t>(args)...};
        if (index.size() != shape_.size()) {
            throw Error(
                "expected " + std::to_string(shape_.size()) +
                " indexes in DLPackArray::operator(), got " + std::to_string(index.size())
            );
        }

        int64_t offset = 0;
        for (size_t i = 0; i < index.size(); i++) {
            offset += static_cast<int64_t>(index[i]) * strides_[i];
        }
        return data_[offset];
    }

    template<typename ...Args>
    T operator()(Args... args) && = delete;

    /// Get the data pointer for this array, i.e. the pointer to the first
    /// element.
    const T* data() const & {
        return data_;
    }

    const T* data() && = delete;

    /// Get the shape of this array
    const std::vector<size_t>& shape() const & {
        return shape_;
    }

    const std::vector<size_t>& shape() && = delete;

    /// Get the strides of this array in number of elements.
    const std::vector<int64_t>& strides() const & {
        return strides_;
    }

    const std::vector<int64_t>& strides() && = delete;

    /// Check if this array is contiguous in row-major order.
    bool is_contiguous() const {
        return details::is_row_major_contiguous(shape_, strides_);
    }

private:
    /// Owned DLPack managed tensor (may be nullptr)
    DLManagedTensorVersioned* managed_;
    /// Pointer to the data inside the managed tensor
    T* data_;
    /// Shape extracted from the DLTensor
    std::vector<size_t> shape_;
    /// Strides extracted from the DLTensor (in element counts)
    std::vector<int64_t> strides_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[16];
};

static_assert(std::is_nothrow_move_constructible_v<DLPackArray<double>>, "DLPackArray<double> must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<DLPackArray<double>>, "DLPackArray<double> must be nothrow move-assignable");

/// Compare this `DLPackArray` with another `DLPackArray`. The arrays are equal if
/// and only if both the shape and data are equal.
template<typename T>
bool operator==(const DLPackArray<T>& lhs, const DLPackArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare this `DLPackArray` with another `DLPackArray`. The arrays are equal
/// if and only if both the shape and data are equal.
template<typename T>
bool operator!=(const DLPackArray<T>& lhs, const DLPackArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Simple N-dimensional array interface
///
/// This class can either be a non-owning view inside some existing memory (for
/// example memory allocated by Rust); or own its memory (in the form of an
/// `std::vector<double>`). If the array does not own its memory, accessing it
/// is only valid for as long as the memory is kept alive.
///
/// The API of this class is very intentionally minimal to keep metatensor as
/// simple as possible. Feel free to wrap the corresponding data inside types
/// with richer API such as Eigen, Boost, etc.
template<typename T>
class NDArray {
public:
    /// Create a new empty `NDArray`.
    NDArray(): NDArray(nullptr, {}, true) {
        (void)reserved_;
    }

    /// Create a new `NDArray` using a non-owning view in `const` memory with
    /// the given `shape`.
    ///
    /// `data` must point to contiguous memory containing the right number of
    /// elements as described by the `shape`, which will be interpreted as an
    /// N-dimensional array in row-major order. The resulting `NDArray` is
    /// only valid for as long as `data` is.
    NDArray(const T* data, std::vector<size_t> shape):
        NDArray(data, std::move(shape), /*is_const*/ true) {}

    /// Create a new `NDArray` using a non-owning view in non-`const` memory
    /// with the given `shape`.
    ///
    /// `data` must point to contiguous memory containing the right number of
    /// elements as described by the `shape`, which will be interpreted as an
    /// N-dimensional array in row-major order. The resulting `NDArray` is
    /// only valid for as long as `data` is.
    NDArray(T* data, std::vector<size_t> shape):
        NDArray(data, std::move(shape), /*is_const*/ false) {}

    /// Create a new `NDArray` *owning* its `data` with the given `shape`.
    NDArray(std::vector<T> data, std::vector<size_t> shape):
        NDArray(data.data(), std::move(shape), /*is_const*/ false)
    {
        using vector_t = std::vector<T>;

        owned_data_ = reinterpret_cast<void*>(new vector_t(std::move(data)));
        deleter_ = [](void* data){
            auto data_vector = reinterpret_cast<vector_t*>(data);
            delete data_vector;
        };
    }

    ~NDArray() noexcept {
        deleter_(this->owned_data_);
    }

    /// NDArray is not copy-constructible
    NDArray(const NDArray&) = delete;
    /// NDArray can not be copy-assigned
    NDArray& operator=(const NDArray& other) = delete;

    /// NDArray is move-constructible
    NDArray(NDArray&& other) noexcept: NDArray() {
        *this = std::move(other);
    }

    /// NDArray can be move-assigned
    NDArray& operator=(NDArray&& other) noexcept {
        this->deleter_(this->owned_data_);

        this->data_ = std::move(other.data_);
        this->shape_ = std::move(other.shape_);
        this->strides_ = std::move(other.strides_);
        this->is_const_ = other.is_const_;
        this->owned_data_ = other.owned_data_;
        this->deleter_ = std::move(other.deleter_);

        other.data_ = nullptr;
        other.owned_data_ = nullptr;
        other.deleter_ = [](void*){};

        return *this;
    }

    /// Is this NDArray a view into external data?
    bool is_view() const {
        return owned_data_ == nullptr;
    }

    /// Get the value inside this `NDArray` at the given index
    ///
    /// ```
    /// auto array = NDArray(...);
    ///
    /// double value = array(2, 3, 1);
    /// ```
    template<typename ...Args>
    T operator()(Args... args) const & {
        auto index = std::array<size_t, sizeof... (Args)>{static_cast<size_t>(args)...};
        if (index.size() != shape_.size()) {
            throw Error(
                "expected " + std::to_string(shape_.size()) +
                " indexes in NDArray::operator(), got " + std::to_string(index.size())
            );
        }
        return data_[details::linear_index(shape_, index)];
    }

    /// Get a reference to the value inside this `NDArray` at the given index
    ///
    /// ```
    /// auto array = NDArray(...);
    ///
    /// array(2, 3, 1) = 5.2;
    /// ```
    template<typename ...Args>
    T& operator()(Args... args) & {
        if (is_const_) {
            throw Error("This NDArray is const, can not get non-const access to it");
        }

        auto index = std::array<size_t, sizeof... (Args)>{static_cast<size_t>(args)...};
        if (index.size() != shape_.size()) {
            throw Error(
                "expected " + std::to_string(shape_.size()) +
                " indexes in NDArray::operator(), got " + std::to_string(index.size())
            );
        }
        return data_[details::linear_index(shape_, index)];
    }

    template<typename ...Args>
    T& operator()(Args... args) && = delete;

    /// Get the data pointer for this array, i.e. the pointer to the first
    /// element.
    const T* data() const & {
        return data_;
    }

    /// Get the data pointer for this array, i.e. the pointer to the first
    /// element.
    T* data() & {
        if (is_const_) {
            throw Error("This NDArray is const, can not get non-const access to it");
        }
        return data_;
    }

    const T* data() && = delete;

    /// Get the shape of this array
    const std::vector<size_t>& shape() const & {
        return shape_;
    }

    const std::vector<size_t>& shape() && = delete;

    /// Get the strides of this array in number of elements.
    const std::vector<int64_t>& strides() const {
        return strides_;
    }

    /// Check if this array is contiguous in row-major order.
    bool is_contiguous() const {
        return true;
    }

private:
    /// Create an `NDArray` from a pointer to the (row-major) data & shape.
    ///
    /// The `is_const` parameter controls whether this class should allow
    /// non-const access to the data.
    NDArray(const T* data, std::vector<size_t> shape, bool is_const):
        data_(const_cast<T*>(data)),
        shape_(std::move(shape)),
        strides_(details::contiguous_strides(shape_)),
        is_const_(is_const),
        deleter_([](void*){})
    {
        validate();
    }

    /// Create a 2D NDArray from a vector of initializer lists. All the inner
    /// lists must have the same `size`.
    ///
    /// This allows creating an array (and in particular a set of Labels) with
    /// `NDArray({{1, 2}, {3, 4}, {5, 6}}, 2)`
    NDArray(const std::vector<std::initializer_list<T>>& data, size_t size):
        data_(nullptr),
        shape_({data.size(), size}),
        strides_(details::contiguous_strides(shape_)),
        is_const_(false),
        deleter_([](void*){})
    {
        using vector_t = std::vector<T>;
        auto vector = std::vector<T>();
        vector.reserve(data.size() * size);
        for (auto row: std::move(data)) {
            if (row.size() != size) {
                throw Error(
                    "invalid size for row: expected " + std::to_string(size) +
                    " got " + std::to_string(row.size())
                );
            }

            for (auto entry: row) {
                vector.emplace_back(entry);
            }
        }

        data_ = vector.data();
        owned_data_ = reinterpret_cast<void*>(new vector_t(std::move(vector)));
        deleter_ = [](void* data){
            auto data_vector = reinterpret_cast<vector_t*>(data);
            delete data_vector;
        };
        validate();
    }

    friend class Labels;

    void validate() const {
        static_assert(
            std::is_arithmetic_v<T>,
            "NDArray only works with integers and floating points"
        );

        if (shape_.empty()) {
            throw Error("invalid parameters to NDArray, shape should contain at least one element");
        }

        size_t size = 1;
        for (auto s: shape_) {
            size *= s;
        }

        if (size != 0 && data_ == nullptr) {
            throw Error("invalid parameters to NDArray, got null data pointer and non zero size");
        }
    }

    /// Pointer to the data used by this array
    T* data_ = nullptr;
    /// Full shape of this array
    std::vector<size_t> shape_;
    /// Row-major contiguous strides for this array
    std::vector<int64_t> strides_;
    /// Is this array const? This will dynamically prevent calling non-const
    /// function on it.
    bool is_const_ = true;
    /// Type-erased owned data for this array. This is a `nullptr` if this array
    /// is a view.
    void* owned_data_ = nullptr;
    /// Custom delete function for the `owned_data_`.
    std::function<void(void*)> deleter_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[16];
};

static_assert(std::is_nothrow_move_constructible_v<NDArray<double>>, "NDArray<double> must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<NDArray<double>>, "NDArray<double> must be nothrow move-assignable");


/// Compare this `NDArray` with another `NDArray`. The arrays are equal if
/// and only if both the shape and data are equal.
template<typename T>
bool operator==(const NDArray<T>& lhs, const NDArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare this `NDArray` with another `NDArray`. The arrays are equal if
/// and only if both the shape and data are equal.
template<typename T>
bool operator!=(const NDArray<T>& lhs, const NDArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Compare this `DLPackArray` with another `NDArray`. The arrays are equal if
/// and only if both the shape and data are equal.
template<typename T>
bool operator==(const DLPackArray<T>& lhs, const NDArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare this `DLPackArray` with another `NDArray`. The arrays are equal
/// if and only if both the shape and data are equal.
template<typename T>
bool operator!=(const DLPackArray<T>& lhs, const NDArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Compare an `NDArray` with a `DLPackArray`. The arrays are equal if
/// and only if both the shape and data are equal.
template<typename T>
bool operator==(const NDArray<T>& lhs, const DLPackArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare this `NDArray` with another `DLPackArray`. The arrays are equal
/// if and only if both the shape and data are equal.
template<typename T>
bool operator!=(const NDArray<T>& lhs, const DLPackArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// RAII wrapper around `mts_array_t` that takes ownership of the underlying
/// data and calls the appropriate destroy function when it goes out of scope.
///
/// This class also provides some convenience functions to call the function
/// pointers in `mts_array_t`.
class MtsArray final {
public:
    /// Create an `MtsArray` that takes ownership of the given `mts_array_t`.
    explicit MtsArray(mts_array_t array) noexcept: array_(array) {
        (void)reserved_;
    }

    ~MtsArray() noexcept {
        if (array_.destroy != nullptr) {
            array_.destroy(array_.ptr);
        }
    }

    /// MtsArray is copy-constructible
    MtsArray(const MtsArray& other): MtsArray({}) {
        if (other.array_.copy == nullptr) {
            throw Error("invalid mts_array_t: null copy function pointer");
        }
        mts_array_t new_array;
        details::check_status(other.array_.copy(other.array_.ptr, other.device(), &new_array));

        *this = MtsArray(new_array);
    }

    /// MtsArray can be copy-assigned
    MtsArray& operator=(const MtsArray& other) {
        if (this == &other) {
            return *this;
        }

        if (other.array_.copy == nullptr) {
            throw Error("invalid mts_array_t: null copy function pointer");
        }
        mts_array_t new_array;
        details::check_status(other.array_.copy(other.array_.ptr, other.device(), &new_array));

        *this = MtsArray(new_array);
        return *this;
    }

    /// MtsArray is move-constructible
    MtsArray(MtsArray&& other) noexcept: MtsArray({}) {
        *this = std::move(other);
    }

    /// MtsArray can be move-assigned
    MtsArray& operator=(MtsArray&& other) noexcept {
        if (array_.destroy != nullptr) {
            array_.destroy(array_.ptr);
        }

        array_ = other.array_;
        other.array_ = mts_array_t{};

        return *this;
    }

    /// Release ownership of the `mts_array_t` and return it. After this call,
    /// the `MtsArray` is empty and does not own any data.
    mts_array_t release() && {
        mts_array_t array = array_;
        array_ = mts_array_t{};
        return array;
    }

    /// Get a non-owning view of this `MtsArray` as an `mts_array_t`.
    mts_array_t as_mts_array_t() const {
        auto view = mts_array_t{};
        std::memcpy(&view, &array_, sizeof(mts_array_t));
        view.destroy = nullptr;
        return view;
    }

    /// Get the data origin for this array.
    mts_data_origin_t origin() const {
        if (array_.origin == nullptr) {
            throw Error("invalid mts_array_t: `origin` function pointer is null");
        }
        mts_data_origin_t origin;
        details::check_status(array_.origin(array_.ptr, &origin));
        return origin;
    }

    /// Get the device where this array's data resides.
    DLDevice device() const {
        if (array_.device == nullptr) {
            throw Error("invalid mts_array_t: `device` function pointer is null");
        }
        DLDevice device;
        details::check_status(array_.device(array_.ptr, &device));
        return device;
    }

    /// Get the data type of this array.
    DLDataType dtype() const {
        if (array_.dtype == nullptr) {
            throw Error("invalid mts_array_t: `dtype` function pointer is null");
        }
        DLDataType dtype;
        details::check_status(array_.dtype(array_.ptr, &dtype));

        return dtype;
    }

    /// Get a DLPack representation of this array
    ///
    /// The returned pointer is owned by the caller and should be freed
    /// using its deleter function when no longer needed.
    ///
    /// See the documentation of `mts_array_t::as_dlpack` for more details about
    /// the parameters.
    DLManagedTensorVersioned* as_dlpack(
        DLDevice device,
        const int64_t* stream,
        DLPackVersion max_version
    ) {
        if (array_.as_dlpack == nullptr) {
            throw Error("invalid mts_array_t: `as_dlpack` function pointer is null");
        }
        DLManagedTensorVersioned* dlpack;
        details::check_status(
            array_.as_dlpack(array_.ptr, &dlpack, device, stream, max_version)
        );
        return dlpack;
    }

    /// Create a new `MtsArray` from a DLPack tensor. The returned `MtsArray`
    /// takes ownership of the DLPack tensor and will call its deleter when it
    /// goes out of scope.
    MtsArray from_dlpack(
        DLManagedTensorVersioned* dl_tensor
    ) {
        if (array_.from_dlpack == nullptr) {
            throw Error("invalid mts_array_t: `from_dlpack` function pointer is null");
        }
        mts_array_t new_array;
        details::check_status(
            array_.from_dlpack(array_.ptr, dl_tensor, &new_array)
        );
        return MtsArray(new_array);
    }

    /// Get a DLPackArray corresponding to this array
    ///
    /// See the documentation of `mts_array_t::as_dlpack` for more details about
    /// the parameters.
    template <typename T>
    DLPackArray<T> as_dlpack_array(
        DLDevice device,
        const int64_t* stream,
        DLPackVersion max_version
    ) {
        return DLPackArray<T>(this->as_dlpack(device, stream, max_version));
    }

    /// Create a new array with the same options as the current one (data type,
    /// data location, etc.) and the requested `shape`.
    ///
    /// The new array should be filled with the scalar value from `fill_value`,
    /// which must be an `mts_array_t` with shape `(1,)` and the same dtype as
    /// this array. This function should call `fill_value.destroy` if the
    /// function pointer is not null when `fill_value` is no longer needed.
    MtsArray create(
        const std::vector<uintptr_t>& shape,
        MtsArray fill_value
    ) const {
        if (array_.create == nullptr) {
            throw Error("invalid mts_array_t: `create` function pointer is null");
        }
        mts_array_t new_array;
        details::check_status(
            array_.create(array_.ptr, shape.data(), shape.size(), std::move(fill_value).release(), &new_array)
        );
        return MtsArray(new_array);
    }

    /// Get the shape of this array
    std::vector<uintptr_t> shape() const {
        if (array_.shape == nullptr) {
            throw Error("invalid mts_array_t: `shape` function pointer is null");
        }
        const uintptr_t* shape;
        uintptr_t shape_count;
        details::check_status(
            array_.shape(array_.ptr, &shape, &shape_count)
        );
        return std::vector<uintptr_t>(shape, shape + shape_count);
    }

    /// Set the shape of this array to the given `shape`
    void reshape(const std::vector<uintptr_t>& shape) {
        if (array_.reshape == nullptr) {
            throw Error("invalid mts_array_t: `reshape` function pointer is null");
        }
        details::check_status(
            array_.reshape(array_.ptr, shape.data(), shape.size())
        );
    }

    /// Swap the axes `axis_1` and `axis_2` in this `array`.
    void swap_axes(uintptr_t axis_1, uintptr_t axis_2) {
        if (array_.swap_axes == nullptr) {
            throw Error("invalid mts_array_t: `swap_axes` function pointer is null");
        }
        details::check_status(
            array_.swap_axes(array_.ptr, axis_1, axis_2)
        );
    }

    /// Set entries in the current array taking data from the `input` array.
    ///
    /// This array is guaranteed to be created by calling `mts_array_t::create`
    /// with one of the arrays in the same block or tensor map as the `input`.
    ///
    /// The `moves` indicate where the data should be moved from `input` to the
    /// current DataArrayBase.
    ///
    /// This function copies data from `input[move.sample_in, ...,
    /// move.properties_start_in + i]` to `array[move.sample_out, ...,
    /// move.properties_start_out + i]` for each `move` in `moves` and `i` up to
    /// `move.properties_length`. All indexes are 0-based.
    void move_data(
        const MtsArray& input,
        std::vector<mts_data_movement_t> moves
    ) {
        if (array_.move_data == nullptr) {
            throw Error("invalid mts_array_t: `move_data` function pointer is null");
        }
        details::check_status(
            array_.move_data(array_.ptr, input.array_.ptr, moves.data(), moves.size())
        );
    }

private:
    mts_array_t array_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[24];
};

static_assert(std::is_nothrow_move_constructible_v<MtsArray>, "MtsArray must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<MtsArray>, "MtsArray must be nothrow move-assignable");

/// `DataArrayBase` manages n-dimensional arrays used as data in a block or
/// tensor map. The array itself is opaque to this library and can come from
/// multiple sources: Rust program, a C/C++ program, a Fortran program, Python
/// with numpy or torch. The data does not have to live on CPU, or even on the
/// same machine where this code is executed.
///
/// **WARNING**: all function implementations **MUST** be thread-safe, and can
/// be called from multiple threads at the same time. The `DataArrayBase` itself
/// might be moved from one thread to another.
class DataArrayBase {
public:
    DataArrayBase() = default;
    virtual ~DataArrayBase() = default;

    /// DataArrayBase can be copy-constructed
    DataArrayBase(const DataArrayBase&) = default;
    /// DataArrayBase can be copy-assigned
    DataArrayBase& operator=(const DataArrayBase&) = default;
    /// DataArrayBase can be move-constructed
    DataArrayBase(DataArrayBase&&) noexcept = default;
    /// DataArrayBase can be move-assigned
    DataArrayBase& operator=(DataArrayBase&&) noexcept = default;

    /// Convert a concrete `DataArrayBase` to a C-compatible `mts_array_t`
    ///
    /// The `mts_array_t` takes ownership of the data, which should be released
    /// with `mts_array_t::destroy`.
    static MtsArray to_mts_array(std::unique_ptr<DataArrayBase> data) {
        mts_array_t array;
        std::memset(&array, 0, sizeof(array));

        array.ptr = data.release();

        array.destroy = [](void* array) noexcept {
            auto ptr = std::unique_ptr<DataArrayBase>(static_cast<DataArrayBase*>(array));
            // let ptr go out of scope
        };

        array.origin = [](const void* array, mts_data_origin_t* origin) noexcept {
            return details::catch_exceptions([](const void* array, mts_data_origin_t* origin){
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                *origin = cxx_array->origin();
            }, array, origin);
        };

        array.device = [](const void* array, DLDevice* device) noexcept {
            return details::catch_exceptions([](const void* array, DLDevice* device){
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                *device = cxx_array->device();
            }, array, device);
        };

        array.dtype = [](const void* array, DLDataType* dtype) noexcept {
            return details::catch_exceptions([](const void* array, DLDataType* dtype){
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                *dtype = cxx_array->dtype();
            }, array, dtype);
        };

        array.copy = [](const void* array, DLDevice device, mts_array_t* new_array) noexcept {
            return details::catch_exceptions([](const void* array, DLDevice device, mts_array_t* new_array){
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                auto copy = cxx_array->copy(device);
                auto new_array_cxx = DataArrayBase::to_mts_array(std::move(copy));
                *new_array = std::move(new_array_cxx).release();
            }, array, device, new_array);
        };

        array.create = [](const void* array, const uintptr_t* shape, uintptr_t shape_count, mts_array_t fill_value, mts_array_t* new_array) noexcept {
            return details::catch_exceptions([](
                const void* array,
                const uintptr_t* shape,
                uintptr_t shape_count,
                mts_array_t fill_value,
                mts_array_t* new_array
            ) {
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                auto cxx_shape = std::vector<size_t>();
                for (size_t i=0; i<static_cast<size_t>(shape_count); i++) {
                    cxx_shape.push_back(static_cast<size_t>(shape[i]));
                }
                auto copy = cxx_array->create(std::move(cxx_shape), MtsArray(fill_value));
                auto new_array_cxx = DataArrayBase::to_mts_array(std::move(copy));
                *new_array = std::move(new_array_cxx).release();
            }, array, shape, shape_count, fill_value, new_array);
        };

        array.as_dlpack = [](
            void *array,
            DLManagedTensorVersioned **dl_tensor,
            DLDevice device,
            const int64_t *stream,
            DLPackVersion max_version
        ) noexcept {
            return details::catch_exceptions(
                [](
                    void *array,
                    DLManagedTensorVersioned **dl_tensor,
                    DLDevice device,
                    const int64_t *stream,
                    DLPackVersion max_version
                ) {
                    auto* cxx_arr = static_cast<DataArrayBase *>(array);
                    *dl_tensor = cxx_arr->as_dlpack(device, stream, max_version);
                },
                array, dl_tensor, device, stream, max_version);
        };

        array.from_dlpack = [](
            const void *array,
            DLManagedTensorVersioned *dl_tensor,
            mts_array_t *new_array
        ) noexcept {
            return details::catch_exceptions(
                [](
                    const void *array,
                    DLManagedTensorVersioned *dl_tensor,
                    mts_array_t *new_array
                ) {
                    const auto* cxx_arr = static_cast<const DataArrayBase *>(array);
                    auto new_array_ptr = cxx_arr->from_dlpack(dl_tensor);

                    auto new_array_cxx = DataArrayBase::to_mts_array(std::move(new_array_ptr));
                    *new_array = std::move(new_array_cxx).release();
                },
                array, dl_tensor, new_array);
        };

        array.shape = [](const void* array, const uintptr_t** shape, uintptr_t* shape_count) noexcept {
            return details::catch_exceptions([](const void* array, const uintptr_t** shape, uintptr_t* shape_count){
                const auto* cxx_array = static_cast<const DataArrayBase*>(array);
                const auto& cxx_shape = cxx_array->shape();
                *shape = cxx_shape.data();
                *shape_count = static_cast<uintptr_t>(cxx_shape.size());
            }, array, shape, shape_count);
        };

        array.reshape = [](void* array, const uintptr_t* shape, uintptr_t shape_count) noexcept {
            return details::catch_exceptions([](void* array, const uintptr_t* shape, uintptr_t shape_count){
                auto* cxx_array = static_cast<DataArrayBase*>(array);
                auto cxx_shape = std::vector<uintptr_t>(shape, shape + shape_count);
                cxx_array->reshape(cxx_shape);
            }, array, shape, shape_count);
        };

        array.swap_axes = [](void* array, uintptr_t axis_1, uintptr_t axis_2) noexcept {
            return details::catch_exceptions([](void* array, uintptr_t axis_1, uintptr_t axis_2){
                auto* cxx_array = static_cast<DataArrayBase*>(array);
                cxx_array->swap_axes(axis_1, axis_2);
            }, array, axis_1, axis_2);
        };

        array.move_data = [](
            void* array,
            const void* input,
            const mts_data_movement_t* moves,
            uintptr_t moves_count
        ) noexcept {
            return details::catch_exceptions([](
                void* array,
                const void* input,
                const mts_data_movement_t* moves,
                uintptr_t moves_count
            ) {
                auto* cxx_array = static_cast<DataArrayBase*>(array);
                const auto* cxx_input = static_cast<const DataArrayBase*>(input);
                auto cxx_moves = std::vector<mts_data_movement_t>(moves, moves + moves_count);

                cxx_array->move_data(*cxx_input, std::move(cxx_moves));
            }, array, input, moves, moves_count);
        };

        return MtsArray(array);
    }

    /// Get "data origin" for this array in.
    ///
    /// Users of `DataArrayBase` should register a single data
    /// origin with `mts_register_data_origin`, and use it for all compatible
    /// arrays.
    virtual mts_data_origin_t origin() const = 0;

    /// Get the device where this array's data resides.
    virtual DLDevice device() const = 0;

    /// Get the data type of this array.
    virtual DLDataType dtype() const = 0;

    /// Get a DLPack representation of this array
    ///
    /// The returned pointer is owned by the caller and should be freed
    /// using its deleter function when no longer needed.
    ///
    /// See the documentation of `mts_array_t::as_dlpack` for more details about
    /// the parameters.
    virtual DLManagedTensorVersioned* as_dlpack(
        DLDevice device,
        const int64_t* stream,
        DLPackVersion max_version
    ) = 0;

    /// Create a new `DataArrayBase` from a DLPack tensor. The returned
    /// `DataArrayBase` takes ownership of the DLPack tensor and will call its
    /// deleter when it goes out of scope.
    virtual std::unique_ptr<DataArrayBase> from_dlpack(
        DLManagedTensorVersioned* dl_tensor
    ) const = 0;

    /// Make a copy of this DataArrayBase and return the new array. The new
    /// array is expected to have the same data origin and dtype, but live on
    /// the given `device`.
    virtual std::unique_ptr<DataArrayBase> copy(DLDevice device) const = 0;

    /// Create a new array with the same options as the current one (data type,
    /// data location, etc.) and the requested `shape`.
    ///
    /// The new array should be filled with the scalar value from `fill_value`,
    /// which must be an `MtsArray` containing a single element with the same
    /// dtype as this array.
    virtual std::unique_ptr<DataArrayBase> create(
        std::vector<uintptr_t> shape,
        MtsArray fill_value
    ) const = 0;

    /// Get the shape of this array
    virtual const std::vector<uintptr_t>& shape() const & = 0;

    const std::vector<uintptr_t>& shape() && = delete;

    /// Set the shape of this array to the given `shape`
    virtual void reshape(const std::vector<uintptr_t>& shape) = 0;

    /// Swap the axes `axis_1` and `axis_2` in this `array`.
    virtual void swap_axes(uintptr_t axis_1, uintptr_t axis_2) = 0;

    /// Set entries in the current array taking data from the `input` array.
    ///
    /// This array is guaranteed to be created by calling `mts_array_t::create`
    /// with one of the arrays in the same block or tensor map as the `input`.
    ///
    /// The `moves` indicate where the data should be moved from `input` to the
    /// current DataArrayBase.
    ///
    /// This function should copy data from `input[move.sample_in, ...,
    /// move.properties_start_in + i]` to `array[move.sample_out, ...,
    /// move.properties_start_out + i]` for each `move` in `moves` and `i` up to
    /// `move.properties_length`. All indexes are 0-based.
    virtual void move_data(
        const DataArrayBase& input,
        std::vector<mts_data_movement_t> moves
    ) = 0;
};

/// Very basic implementation of DataArrayBase in C++.
///
/// This is included as an example implementation of DataArrayBase, and to make
/// metatensor usable without additional dependencies. For other use cases, it
/// might be better to implement DataArrayBase on your data, using
/// functionalities from `Eigen`, `Boost.Array`, etc.
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
class SimpleDataArray : public metatensor::DataArrayBase {
public:
    /// Storage type used to hold the data. `bool` is stored as `uint8_t`
    /// because `std::vector<bool>` does not provide a contiguous `bool*`.
    using storage_t = details::storage_type_t<T>;

    /// Create a SimpleDataArray with the given `shape`, and all elements set to
    /// `value`
    SimpleDataArray(std::vector<uintptr_t> shape, T value = T{}):
        shape_(std::move(shape)),
        strides_(details::contiguous_strides(shape_)),
        data_(std::make_shared<std::vector<storage_t>>(details::product(shape_), static_cast<storage_t>(value)))
    {
        (void)reserved_;
    }

    /// Create a SimpleDataArray with the given `shape` and `data`.
    ///
    /// The data is interpreted as a row-major n-dimensional array.
    SimpleDataArray(std::vector<uintptr_t> shape, std::vector<storage_t> data):
        shape_(std::move(shape)),
        strides_(details::contiguous_strides(shape_)),
        data_(std::make_shared<std::vector<storage_t>>(std::move(data)))
    {
        if (data_->size() != details::product(shape_)) {
            throw Error("the shape and size of the data don't match in SimpleDataArray");
        }
    }

    ~SimpleDataArray() override = default;

    /// SimpleDataArray can be copy-constructed
    SimpleDataArray(const SimpleDataArray&) = default;
    /// SimpleDataArray can be copy-assigned
    SimpleDataArray& operator=(const SimpleDataArray&) = default;
    /// SimpleDataArray can be move-constructed
    SimpleDataArray(SimpleDataArray&&) noexcept = default;
    /// SimpleDataArray can be move-assigned
    SimpleDataArray& operator=(SimpleDataArray&&) noexcept = default;

    mts_data_origin_t origin() const override {
        mts_data_origin_t origin = 0;
        mts_register_data_origin("metatensor::SimpleDataArray", &origin);
        return origin;
    }

    DLDevice device() const override {
        return {kDLCPU, 0};
    }

    DLDataType dtype() const override {
        return details::dtype_of<T>();
    }

    const std::vector<uintptr_t>& shape() const & override {
        return shape_;
    }

    void reshape(const std::vector<uintptr_t>& shape) override {
        if (details::product(shape_) != details::product(shape)) {
            throw metatensor::Error("invalid shape in reshape");
        }
        shape_ = shape;
        strides_ = details::contiguous_strides(shape_);
    }

    void swap_axes(uintptr_t axis_1, uintptr_t axis_2) override {
        if (axis_1 >= shape_.size() || axis_2 >= shape_.size()) {
            throw metatensor::Error("out of bounds axis in swap_axes");
        }

        auto new_data = std::vector<storage_t>(details::product(shape_), storage_t{});
        auto new_shape = shape_;
        std::swap(new_shape[axis_1], new_shape[axis_2]);

        for (size_t i=0; i<details::product(shape_); i++) {
            auto index = details::cartesian_index(shape_, i);
            std::swap(index[axis_1], index[axis_2]);

            new_data[details::linear_index(new_shape, index)] = (*data_)[i];
        }

        shape_ = std::move(new_shape);
        strides_ = details::contiguous_strides(shape_);
        data_ = std::make_shared<std::vector<storage_t>>(std::move(new_data));
    }

    std::unique_ptr<DataArrayBase> copy(DLDevice device) const override {
        if (device.device_type != kDLCPU) {
            throw Error("SimpleDataArray only supports copying to CPU");
        }
        return std::unique_ptr<DataArrayBase>(new SimpleDataArray(*this));
    }

    std::unique_ptr<DataArrayBase> create(
        std::vector<uintptr_t> shape,
        MtsArray fill_value
    ) const override {
        DLDevice cpu_device = {kDLCPU, 0};
        DLPackVersion max_version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
        auto fill_value_dlpack = fill_value.as_dlpack_array<T>(cpu_device, nullptr, max_version);

        // Validate fill_value shape from the DLPack tensor directly
        if (!fill_value_dlpack.shape().empty()) {
            throw Error("`fill_value` must be a single scalar");
        }

        auto scalar = fill_value_dlpack.data()[0];

        return std::unique_ptr<DataArrayBase>(new SimpleDataArray(std::move(shape), scalar));
    }

    void move_data(
        const DataArrayBase& input,
        std::vector<mts_data_movement_t> moves
    ) override {
        const auto& input_array = dynamic_cast<const SimpleDataArray<T>&>(input);
        assert(input_array.shape_.size() == this->shape_.size());

        if (moves.empty()) {
            return;
        }

        size_t property_dim = shape_.size() - 1;

        // Calculate the total number of components (product of dimensions 1 to property_dim - 1)
        size_t num_components = 1;
        for (size_t i = 1; i < property_dim; i++) {
            num_components *= shape_[i];
        }

        // The distance between two consecutive component blocks in memory
        // This is equal to the size of the property dimension
        size_t input_component_stride = input_array.shape_[property_dim];
        size_t output_component_stride = shape_[property_dim];

        // Calculate the stride for the samples (dimension 0)
        // This is the number of elements in one sample, including all components and properties
        size_t input_sample_stride = input_component_stride * num_components;
        size_t output_sample_stride = output_component_stride * num_components;

        for (const auto& move: moves) {
            size_t input_sample_offset = move.sample_in * input_sample_stride;
            size_t output_sample_offset = move.sample_out * output_sample_stride;

            if (move.properties_length == input_component_stride && move.properties_length == output_component_stride) {
                // Optimization: if we are moving the full set of properties, we can
                // move all components at once since they are contiguous in memory.
                std::copy_n(
                    input_array.data_->begin() + static_cast<std::ptrdiff_t>(input_sample_offset + move.properties_start_in),
                    input_sample_stride,
                    this->data_->begin() + static_cast<std::ptrdiff_t>(output_sample_offset + move.properties_start_out)
                );
            } else {
                for (size_t i = 0; i < num_components; i++) {
                    size_t input_offset = input_sample_offset + (i * input_component_stride) + move.properties_start_in;
                    size_t output_offset = output_sample_offset + (i * output_component_stride) + move.properties_start_out;

                    std::copy_n(
                        input_array.data_->begin() + static_cast<std::ptrdiff_t>(input_offset),
                        move.properties_length,
                        this->data_->begin() + static_cast<std::ptrdiff_t>(output_offset)
                    );
                }
            }
        }
    }

    /// Get a const view of the data managed by this SimpleDataArray
    NDArray<storage_t> view() const {
        return NDArray<storage_t>(data_->data(), shape_);
    }

    /// Get a mutable view of the data managed by this SimpleDataArray
    NDArray<storage_t> view() {
        return NDArray<storage_t>(data_->data(), shape_);
    }

    /// Extract a reference to SimpleDataArray out of an `mts_array_t`.
    ///
    /// This function fails if the `mts_array_t` does not contain a
    /// SimpleDataArray.
    static SimpleDataArray& from_mts_array(MtsArray& array) {
        auto origin = array.origin();

        std::array<char, 64> buffer = {0};
        auto status = mts_get_data_origin(origin, buffer.data(), buffer.size());
        if (status != MTS_SUCCESS || std::string(buffer.data()) != "metatensor::SimpleDataArray") {
            throw Error("this array is not a metatensor::SimpleDataArray");
        }

        auto* base = static_cast<DataArrayBase*>(array.as_mts_array_t().ptr);
        return dynamic_cast<SimpleDataArray&>(*base);
    }

    /// Extract a const reference to SimpleDataArray out of an `mts_array_t`.
    ///
    /// This function fails if the `mts_array_t` does not contain a
    /// SimpleDataArray.
    static const SimpleDataArray& from_mts_array(const MtsArray& array) {
        auto origin = array.origin();

        std::array<char, 64> buffer = {0};
        auto status = mts_get_data_origin(origin, buffer.data(), buffer.size());
        if (status != MTS_SUCCESS || std::string(buffer.data()) != "metatensor::SimpleDataArray") {
            throw Error("this array is not a metatensor::SimpleDataArray");
        }

        const auto* base = static_cast<const DataArrayBase*>(array.as_mts_array_t().ptr);
        return dynamic_cast<const SimpleDataArray&>(*base);
    }

    DLManagedTensorVersioned *as_dlpack(
        DLDevice device,
        const int64_t* stream,
        DLPackVersion max_version
    ) override {
        if (device.device_type != kDLCPU) {
            throw Error("SimpleDataArray only supports CPU device (kDLCPU)");
        }

        if (stream != nullptr) {
            throw Error("`stream` must be null for CPU data");
        }

        if (max_version.major != DLPACK_MAJOR_VERSION) {
            throw Error(
                "invalid `max_version` in SimpleDataArray::as_dlpack: "
                "we got v" + std::to_string(max_version.major) + "." +
                std::to_string(max_version.minor) + ", but we support v" +
                std::to_string(DLPACK_MAJOR_VERSION) + "." +
                std::to_string(DLPACK_MINOR_VERSION)
            );
        }

        using metatensor::details::DLPackContext;
        using metatensor::details::DLPackDeleter;
        auto ctx = std::make_unique<DLPackContext<storage_t>>();
        // fill shape
        ctx->shape.resize(this->shape_.size());
        std::transform(this->shape_.begin(), this->shape_.end(), ctx->shape.begin(),
                       [](uintptr_t s) { return static_cast<int64_t>(s); });
        // fill strides (C contiguous, element strides)
        ctx->strides.resize(this->shape_.size());
        if (!this->shape_.empty()) {
            ctx->strides.back() = 1;
            for (size_t i = this->shape_.size() - 1; i > 0; --i) {
                ctx->strides[i - 1] = ctx->strides[i] * ctx->shape[i];
            }
        }
        // point to existing data and setup manager
        ctx->data = this->data_;
        auto managed = std::make_unique<DLManagedTensorVersioned>();
        managed->version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
        managed->flags = 0;
        managed->deleter = DLPackDeleter;

        // Fill the DLTensor view
        auto &tensor = managed->dl_tensor;
        tensor.device = {kDLCPU, 0};
        tensor.dtype = details::dtype_of<T>();
        tensor.ndim = static_cast<int32_t>(this->shape_.size());
        tensor.byte_offset = 0;

        // tensor.data now points into ctx->data's underlying vector.
        tensor.data = const_cast<void*>(static_cast<const void*>(ctx->data->data()));
        if (tensor.ndim == 0) {
            tensor.shape = nullptr;
            tensor.strides = nullptr;
        } else {
            tensor.shape = ctx->shape.data();
            tensor.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
        }

        // Transfer Ownership to C pointers (release unique_ptr)
        managed->manager_ctx = static_cast<void*>(ctx.release());
        return managed.release();
    }

    std::unique_ptr<DataArrayBase> from_dlpack(DLManagedTensorVersioned *dl_managed_tensor) const override {
        // RAII guard to ensure dl_managed_tensor is deleted if any error occurs
        struct AutoDeleteDLManagedTensor {
            DLManagedTensorVersioned* ptr;
            ~AutoDeleteDLManagedTensor() noexcept {
                if (ptr != nullptr && ptr->deleter != nullptr) {
                    ptr->deleter(ptr);
                }
            }
        };

        auto dl_managed_tensor_guard = AutoDeleteDLManagedTensor{dl_managed_tensor};

        if (dl_managed_tensor == nullptr) {
            throw Error("dlpack tensor is null in SimpleDataArray::from_dlpack");
        }

        if (dl_managed_tensor->version.major != DLPACK_MAJOR_VERSION) {
            throw Error(
                "DLPack version mismatch in SimpleDataArray::from_dlpack: expected major " +
                std::to_string(DLPACK_MAJOR_VERSION) + ", got " +
                std::to_string(dl_managed_tensor->version.major) + "." +
                std::to_string(dl_managed_tensor->version.minor)
            );
        }

        auto dl_tensor = dl_managed_tensor->dl_tensor;

        if (dl_tensor.device.device_type != kDLCPU) {
            throw Error(
                "SimpleDataArray::from_dlpack only supports CPU device (kDLCPU), "
                "got device type " + std::to_string(dl_tensor.device.device_type)
            );
        }

        auto shape = std::vector<uintptr_t>();
        for (int i = 0; i < dl_tensor.ndim; i++) {
            shape.push_back(static_cast<uintptr_t>(dl_tensor.shape[i]));
        }

        auto dtype = dl_tensor.dtype;
        if (dtype.lanes != 1) {
            throw Error("SimpleDataArray::from_dlpack only supports DLPack tensors with lanes == 1");
        }

        std::unique_ptr<DataArrayBase> result;
        if (dtype.code == kDLFloat && dtype.bits == 64) {
            result = std::make_unique<SimpleDataArray<double>>(
                std::move(shape),
                details::vector_from_dlpack<double>(dl_tensor)
            );
        } else if (dtype.code == kDLFloat && dtype.bits == 32) {
            result = std::make_unique<SimpleDataArray<float>>(
                std::move(shape),
                details::vector_from_dlpack<float>(dl_tensor)
            );
        } else if (dtype.code == kDLInt && dtype.bits == 8) {
            result = std::make_unique<SimpleDataArray<int8_t>>(
                std::move(shape),
                details::vector_from_dlpack<int8_t>(dl_tensor)
            );
        } else if (dtype.code == kDLInt && dtype.bits == 16) {
            result = std::make_unique<SimpleDataArray<int16_t>>(
                std::move(shape),
                details::vector_from_dlpack<int16_t>(dl_tensor)
            );
        } else if (dtype.code == kDLInt && dtype.bits == 32) {
            result = std::make_unique<SimpleDataArray<int32_t>>(
                std::move(shape),
                details::vector_from_dlpack<int32_t>(dl_tensor)
            );
        } else if (dtype.code == kDLInt && dtype.bits == 64) {
            result = std::make_unique<SimpleDataArray<int64_t>>(
                std::move(shape),
                details::vector_from_dlpack<int64_t>(dl_tensor)
            );
        } else if (dtype.code == kDLUInt && dtype.bits == 8) {
            result = std::make_unique<SimpleDataArray<uint8_t>>(
                std::move(shape),
                details::vector_from_dlpack<uint8_t>(dl_tensor)
            );
        } else if (dtype.code == kDLUInt && dtype.bits == 16) {
            result = std::make_unique<SimpleDataArray<uint16_t>>(
                std::move(shape),
                details::vector_from_dlpack<uint16_t>(dl_tensor)
            );
        } else if (dtype.code == kDLUInt && dtype.bits == 32) {
            result = std::make_unique<SimpleDataArray<uint32_t>>(
                std::move(shape),
                details::vector_from_dlpack<uint32_t>(dl_tensor)
            );
        } else if (dtype.code == kDLUInt && dtype.bits == 64) {
            result = std::make_unique<SimpleDataArray<uint64_t>>(
                std::move(shape),
                details::vector_from_dlpack<uint64_t>(dl_tensor)
            );
        } else if (dtype.code == kDLBool && dtype.bits == 8) {
            result = std::make_unique<SimpleDataArray<bool>>(
                std::move(shape),
                details::vector_from_dlpack<bool>(dl_tensor)
            );
        } else {
            throw metatensor::Error(
                "unsupported DLDataType in SimpleDataArray::from_dlpack: code="
                + std::to_string(dtype.code) + " bits=" + std::to_string(dtype.bits)
            );
        }

        return result;
    }

    /// Get a pointer to the data managed by this SimpleDataArray
    storage_t* data() {
        return data_->data();
    }

    /// Get a const pointer to the data managed by this SimpleDataArray
    const storage_t* data() const {
        return data_->data();
    }

    /// Get the strides of this array in number of elements.
    const std::vector<int64_t>& strides() const {
        return strides_;
    }

    /// Check if this array is contiguous in row-major order.
    bool is_contiguous() const {
        return true;
    }

private:
    std::vector<uintptr_t> shape_;
    std::vector<int64_t> strides_;
    std::shared_ptr<std::vector<storage_t>> data_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[16];

    template <typename U>
    friend bool operator==(const SimpleDataArray<U>& lhs, const SimpleDataArray<U>& rhs);
};

static_assert(std::is_nothrow_move_constructible_v<SimpleDataArray<double>>, "SimpleDataArray<double> must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<SimpleDataArray<double>>, "SimpleDataArray<double> must be nothrow move-assignable");

/// Compare this `SimpleDataArray` with another `SimpleDataArray`. The arrays are
/// equal if and only if both the shape and data are equal.
template<typename T>
inline bool operator==(const SimpleDataArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return lhs.shape_ == rhs.shape_ && *lhs.data_ == *rhs.data_;
}

/// Compare this `SimpleDataArray` with another `SimpleDataArray`. The arrays are
/// equal if and only if both the shape and data are equal.
template<typename T>
inline bool operator!=(const SimpleDataArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return !(lhs == rhs);
}

/// Compare a `DLPackArray` with a `SimpleDataArray`
template<typename T>
bool operator==(const DLPackArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare a `DLPackArray` with a `SimpleDataArray`
template<typename T>
bool operator!=(const DLPackArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Compare a `SimpleDataArray` with a `DLPackArray`
template<typename T>
bool operator==(const SimpleDataArray<T>& lhs, const DLPackArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare a `SimpleDataArray` with a `DLPackArray`
template<typename T>
bool operator!=(const SimpleDataArray<T>& lhs, const DLPackArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Compare a `SimpleDataArray` with a `NDArray`
template<typename T>
bool operator==(const SimpleDataArray<T>& lhs, const NDArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare a `SimpleDataArray` with a `NDArray`
template<typename T>
bool operator!=(const SimpleDataArray<T>& lhs, const NDArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}

/// Compare a `NDArray` with a `SimpleDataArray`
template<typename T>
bool operator==(const NDArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return details::arrays_equal(lhs, rhs);
}

/// Compare a `NDArray` with a `SimpleDataArray`
template<typename T>
bool operator!=(const NDArray<T>& lhs, const SimpleDataArray<T>& rhs) {
    return !details::arrays_equal(lhs, rhs);
}


/// An implementation of `DataArrayBase` containing no data.
///
/// This class only tracks its shape, and can be used when only the metadata
/// of a `TensorBlock` is important, leaving the data unspecified.
template <typename T = double, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
class EmptyDataArray: public metatensor::DataArrayBase {
public:
    /// Create an `EmptyDataArray` with the given `shape`
    EmptyDataArray(std::vector<uintptr_t> shape):
         shape_(std::move(shape)) {}

    ~EmptyDataArray() override = default;

    /// EmptyDataArray can be copy-constructed
    EmptyDataArray(const EmptyDataArray&) = default;
    /// EmptyDataArray can be copy-assigned
    EmptyDataArray& operator=(const EmptyDataArray&) = default;
    /// EmptyDataArray can be move-constructed
    EmptyDataArray(EmptyDataArray&&) noexcept = default;
    /// EmptyDataArray can be move-assigned
    EmptyDataArray& operator=(EmptyDataArray&&) noexcept = default;

    mts_data_origin_t origin() const override {
        mts_data_origin_t origin = 0;
        mts_register_data_origin("metatensor::EmptyDataArray", &origin);
        return origin;
    }

    DLDevice device() const override {
        return {kDLCPU, 0};
    }

    DLDataType dtype() const override {
        return details::dtype_of<T>();
    }

    [[noreturn]]
    DLManagedTensorVersioned *as_dlpack(DLDevice, const int64_t*, DLPackVersion) override {
        throw metatensor::Error("can not call `as_dlpack` for an EmptyDataArray");
    }

    [[noreturn]]
    std::unique_ptr<DataArrayBase> from_dlpack(DLManagedTensorVersioned*) const override {
        throw metatensor::Error("can not call `from_dlpack` for an EmptyDataArray");
    }

    const std::vector<uintptr_t>& shape() const & override {
        return shape_;
    }

    void reshape(const std::vector<uintptr_t>& shape) override {
        if (details::product(shape_) != details::product(shape)) {
            throw metatensor::Error("invalid shape in reshape");
        }
        shape_ = shape;
    }

    void swap_axes(uintptr_t axis_1, uintptr_t axis_2) override {
        if (axis_1 >= shape_.size() || axis_2 >= shape_.size()) {
            throw metatensor::Error("out of bounds axis in swap_axes");
        }

        std::swap(shape_[axis_1], shape_[axis_2]);
    }

    std::unique_ptr<DataArrayBase> copy(DLDevice device) const override {
        if (device.device_type != kDLCPU) {
            throw Error("EmptyDataArray only supports copying to CPU");
        }
        return std::unique_ptr<DataArrayBase>(new EmptyDataArray(*this));
    }

    std::unique_ptr<DataArrayBase> create(
        std::vector<uintptr_t> shape,
        MtsArray /*fill_value*/
    ) const override {
        return std::unique_ptr<DataArrayBase>(new EmptyDataArray<T>(std::move(shape)));
    }

    [[noreturn]]
    void move_data(const DataArrayBase&, std::vector<mts_data_movement_t>) override {
        throw metatensor::Error("can not call `move_data` for an EmptyDataArray");
    }

private:
    std::vector<uintptr_t> shape_;
};

static_assert(std::is_nothrow_move_constructible_v<EmptyDataArray<double>>, "EmptyDataArray<double> must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<EmptyDataArray<double>>, "EmptyDataArray<double> must be nothrow move-assignable");

/// Create an `EmptyDataArray` with the given `shape` and runtime `dtype`.
///
/// This dispatches on `dtype` to instantiate `EmptyDataArray<T>` with the
/// matching C++ type `T`.
inline std::unique_ptr<DataArrayBase> details::create_empty_array(
    std::vector<uintptr_t> shape,
    DLDataType dtype
) {
    if (dtype.lanes != 1) {
        throw metatensor::Error(
            "unsupported DLDataType in create_empty_array: lanes=" +
            std::to_string(dtype.lanes) + " (expected 1)"
        );
    }

    if (dtype.code == kDLFloat && dtype.bits == 64) {
        return std::make_unique<EmptyDataArray<double>>(std::move(shape));
    } else if (dtype.code == kDLFloat && dtype.bits == 32) {
        return std::make_unique<EmptyDataArray<float>>(std::move(shape));
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
        return std::make_unique<EmptyDataArray<int8_t>>(std::move(shape));
    } else if (dtype.code == kDLInt && dtype.bits == 16) {
        return std::make_unique<EmptyDataArray<int16_t>>(std::move(shape));
    } else if (dtype.code == kDLInt && dtype.bits == 32) {
        return std::make_unique<EmptyDataArray<int32_t>>(std::move(shape));
    } else if (dtype.code == kDLInt && dtype.bits == 64) {
        return std::make_unique<EmptyDataArray<int64_t>>(std::move(shape));
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
        return std::make_unique<EmptyDataArray<uint8_t>>(std::move(shape));
    } else if (dtype.code == kDLUInt && dtype.bits == 16) {
        return std::make_unique<EmptyDataArray<uint16_t>>(std::move(shape));
    } else if (dtype.code == kDLUInt && dtype.bits == 32) {
        return std::make_unique<EmptyDataArray<uint32_t>>(std::move(shape));
    } else if (dtype.code == kDLUInt && dtype.bits == 64) {
        return std::make_unique<EmptyDataArray<uint64_t>>(std::move(shape));
    } else if (dtype.code == kDLBool && dtype.bits == 8) {
        return std::make_unique<EmptyDataArray<bool>>(std::move(shape));
    } else {
        throw metatensor::Error(
            "unsupported DLDataType in create_empty_array: code="
            + std::to_string(dtype.code) + " bits=" + std::to_string(dtype.bits)
        );
    }
}

/// Default callback for data array creating in `TensorMap::load`.
/// Dispatches on the `dtype` parameter to create the appropriate
/// `SimpleDataArray<T>`.
inline mts_status_t details::default_create_array(
    const uintptr_t* shape_ptr,
    uintptr_t shape_count,
    DLDataType dtype,
    mts_array_t* array
) noexcept {
    return details::catch_exceptions([](const uintptr_t* shape_ptr, uintptr_t shape_count, DLDataType dtype, mts_array_t* array){
        auto shape = std::vector<size_t>();
        for (size_t i=0; i<shape_count; i++) {
            shape.push_back(static_cast<size_t>(shape_ptr[i]));
        }

        if (dtype.lanes != 1) {
            throw metatensor::Error(
                "unsupported DLDataType in default_create_array: lanes=" +
                std::to_string(dtype.lanes) + " (expected 1)"
            );
        }

        std::unique_ptr<DataArrayBase> cxx_array;
        if (dtype.code == kDLFloat && dtype.bits == 64) {
            cxx_array = std::make_unique<SimpleDataArray<double>>(shape);
        } else if (dtype.code == kDLFloat && dtype.bits == 32) {
            cxx_array = std::make_unique<SimpleDataArray<float>>(shape);
        } else if (dtype.code == kDLInt && dtype.bits == 8) {
            cxx_array = std::make_unique<SimpleDataArray<int8_t>>(shape);
        } else if (dtype.code == kDLInt && dtype.bits == 16) {
            cxx_array = std::make_unique<SimpleDataArray<int16_t>>(shape);
        } else if (dtype.code == kDLInt && dtype.bits == 32) {
            cxx_array = std::make_unique<SimpleDataArray<int32_t>>(shape);
        } else if (dtype.code == kDLInt && dtype.bits == 64) {
            cxx_array = std::make_unique<SimpleDataArray<int64_t>>(shape);
        } else if (dtype.code == kDLUInt && dtype.bits == 8) {
            cxx_array = std::make_unique<SimpleDataArray<uint8_t>>(shape);
        } else if (dtype.code == kDLUInt && dtype.bits == 16) {
            cxx_array = std::make_unique<SimpleDataArray<uint16_t>>(shape);
        } else if (dtype.code == kDLUInt && dtype.bits == 32) {
            cxx_array = std::make_unique<SimpleDataArray<uint32_t>>(shape);
        } else if (dtype.code == kDLUInt && dtype.bits == 64) {
            cxx_array = std::make_unique<SimpleDataArray<uint64_t>>(shape);
        } else if (dtype.code == kDLBool && dtype.bits == 8) {
            cxx_array = std::make_unique<SimpleDataArray<bool>>(shape);
        } else {
            throw metatensor::Error(
                "unsupported DLDataType in default_create_array: code="
                + std::to_string(dtype.code) + " bits=" + std::to_string(dtype.bits)
            );
        }

        *array = DataArrayBase::to_mts_array(std::move(cxx_array)).release();

        return MTS_SUCCESS;
    }, shape_ptr, shape_count, dtype, array);
}

} // namespace metatensor
