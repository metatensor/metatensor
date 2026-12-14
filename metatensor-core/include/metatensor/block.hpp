#pragma once

#include <cassert>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <metatensor.h>

#include "./errors.hpp"
#include "./arrays.hpp"
#include "./labels.hpp"
#include "./io_fwd.hpp"

namespace metatensor_torch {
    class TensorBlockHolder;
}

namespace metatensor {

namespace details {
    inline mts_block_t* create_block(
        std::unique_ptr<DataArrayBase> values,
        const Labels& samples,
        const std::vector<Labels>& components,
        const Labels& properties
    ) {
        auto c_components = std::vector<const mts_labels_t*>();
        for (const auto& component: components) {
            c_components.push_back(component.as_mts_labels_t());
        }
        auto* block = mts_block(
            DataArrayBase::to_mts_array(std::move(values)).release(),
            samples.as_mts_labels_t(),
            c_components.data(),
            c_components.size(),
            properties.as_mts_labels_t()
        );

        check_pointer(block);

        return block;
    }
}

/// Basic building block for a tensor map.
///
/// A single block contains an n-dimensional `mts_array_t` (or `DataArrayBase`),
/// and n sets of `Labels` (one for each dimension). The first dimension is the
/// *samples* dimension, the last dimension is the *properties* dimension. Any
/// intermediate dimension is called a *component* dimension.
///
/// Samples should be used to describe *what* we are representing, while
/// properties should contain information about *how* we are representing it.
/// Finally, components should be used to describe vectorial or tensorial
/// components of the data.
///
/// A block can also contain gradients of the values with respect to a variety
/// of parameters. In this case, each gradient has a separate set of samples,
/// and possibly components but shares the same property labels as the values.
class TensorBlock final {
public:
    /// Create a new TensorBlock containing the given `values` array.
    ///
    /// The different dimensions of the values are described by `samples`,
    /// `components` and `properties` `Labels`
    TensorBlock(
        std::unique_ptr<DataArrayBase> values,
        const Labels& samples,
        const std::vector<Labels>& components,
        const Labels& properties
    ): TensorBlock(details::create_block(std::move(values), samples, components, properties), /*view*/ false)
    {
        (void)reserved_;
    }

    ~TensorBlock() noexcept {
        if (!is_view_) {
            mts_block_free(block_);
        }
    }

    /// TensorBlock can NOT be copy constructed, use TensorBlock::clone instead
    TensorBlock(const TensorBlock&) = delete;

    /// TensorBlock can NOT be copy assigned, use TensorBlock::clone instead
    TensorBlock& operator=(const TensorBlock& other) = delete;

    /// TensorBlock can be move constructed
    TensorBlock(TensorBlock&& other) noexcept : TensorBlock() {
        *this = std::move(other);
    }

    /// TensorBlock can be move-assigned
    TensorBlock& operator=(TensorBlock&& other) noexcept {
        if (!is_view_) {
            mts_block_free(block_);
        }

        this->block_ = other.block_;
        this->is_view_ = other.is_view_;
        other.block_ = nullptr;
        other.is_view_ = true;

        return *this;
    }

    /// Make a copy of this `TensorBlock`, including all the data contained inside
    TensorBlock clone() const {
        auto copy = TensorBlock();
        copy.is_view_ = false;
        copy.block_ = mts_block_copy(this->as_mts_block_t());
        details::check_pointer(copy.block_);
        return copy;
    }

    /// Get a copy of the metadata in this block (i.e. samples, components, and
    /// properties), ignoring the data itself.
    ///
    /// The resulting block values will be an `EmptyDataArray` instance, which
    /// does not contain any data.
    TensorBlock clone_metadata_only() const {
        auto block = TensorBlock(
            details::create_empty_array(this->values_shape(), this->dtype()),
            this->samples(),
            this->components(),
            this->properties()
        );

        for (const auto& parameter: this->gradients_list()) {
            auto gradient = this->gradient(parameter);
            block.add_gradient(parameter, gradient.clone_metadata_only());
        }

        return block;
    }

    /// Get the device of the data in this block.
    DLDevice device() const {
        DLDevice device;
        details::check_status(mts_block_device(this->as_mts_block_t(), &device));
        return device;
    }

    /// Get the data type of the values in this block.
    DLDataType dtype() const {
        DLDataType dtype;
        details::check_status(mts_block_dtype(this->as_mts_block_t(), &dtype));
        return dtype;
    }

    /// Check if this block is a view (i.e. does not own the underlying data).
    bool is_view() const {
        return is_view_;
    }

    /// Get the values in this block as a DLPackArray.
    ///
    /// By default, the data is requested on CPU via DLPack. You can
    /// specify a different `device` and/or `stream` to request data on
    /// another device (e.g. CUDA). If the underlying array lives on a
    /// different device than requested, a copy may occur.
    ///
    /// The returned DLPackArray owns the DLPack resource and keeps the
    /// data alive.
    ///
    /// @tparam T the expected element type (default: double). Throws if
    ///           the actual dtype does not match.
    /// @param device the DLPack device to request data on (default: CPU)
    /// @param stream pointer to a device stream, or nullptr for default
    template<typename T = double>
    DLPackArray<T> values(DLDevice device = {kDLCPU, 0}, const int64_t* stream = nullptr) {
        auto array = this->mts_array();
        return array.as_dlpack_array<T>(device, stream, {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION});
    }

    /// Access the sample `Labels` for this block.
    ///
    /// The entries in these labels describe the first dimension of the
    /// `values()` array.
    Labels samples() const {
        return this->labels(0);
    }

    /// Access the component `Labels` for this block.
    ///
    /// The entries in these labels describe intermediate dimensions of the
    /// `values()` array.
    std::vector<Labels> components() const {
        auto shape = this->values_shape();

        auto result = std::vector<Labels>();
        for (size_t i=1; i<shape.size() - 1; i++) {
            result.emplace_back(this->labels(i));
        }

        return result;
    }

    /// Access the property `Labels` for this block.
    ///
    /// The entries in these labels describe the last dimension of the
    /// `values()` array. The properties are guaranteed to be the same for
    /// a block and all of its gradients.
    Labels properties() const {
        auto shape = this->values_shape();
        return this->labels(shape.size() - 1);
    }

    /// Add a set of gradients with respect to `parameters` in this block.
    ///
    /// @param parameter add gradients with respect to this `parameter` (e.g.
    ///                 `"positions"`, `"cell"`, ...)
    /// @param gradient a `TensorBlock` whose values contain the gradients with
    ///                 respect to the `parameter`. The labels of the gradient
    ///                 `TensorBlock` should be organized as follows: its
    ///                 `samples` must contain `"sample"` as the first label,
    ///                 which establishes a correspondence with the `samples` of
    ///                 the original `TensorBlock`; its components must contain
    ///                 at least the same components as the original
    ///                 `TensorBlock`, with any additional component coming
    ///                 before those; its properties must match those of the
    ///                 original `TensorBlock`.
    void add_gradient(const std::string& parameter, TensorBlock gradient) {
        this->check_not_view("add_gradient");

        details::check_status(mts_block_add_gradient(
            this->as_mts_block_t(),
            parameter.c_str(),
            gradient.release()
        ));
    }

    /// Get a list of all gradients defined in this block.
    std::vector<std::string> gradients_list() const {
        const char*const * parameters = nullptr;
        uintptr_t count = 0;
        details::check_status(mts_block_gradients_list(
            this->as_mts_block_t(),
            &parameters,
            &count
        ));

        auto result = std::vector<std::string>();
        for (uint64_t i=0; i<count; i++) {
            result.emplace_back(parameters[i]);
        }

        return result;
    }

    /// Get the gradient in this block with respect to the given `parameter`.
    /// The gradient is returned as a TensorBlock itself.
    ///
    /// @param parameter check for gradients with respect to this `parameter`
    ///                  (e.g. `"positions"`, `"cell"`, ...)
    TensorBlock gradient(const std::string& parameter) const {
        mts_block_t* gradient_block = nullptr;
        details::check_status(
            mts_block_gradient(
                // const cast is fine here because we return a view,
                // which can not be modified
                const_cast<TensorBlock*>(this)->as_mts_block_t(),
                parameter.c_str(),
                &gradient_block
            )
        );
        details::check_pointer(gradient_block);
        return TensorBlock::unsafe_view_from_ptr(gradient_block);
    }

    /// Get the `mts_block_t` pointer corresponding to this block.
    ///
    /// The block pointer is still managed by the current `TensorBlock`
    mts_block_t* as_mts_block_t() & {
        if (block_ == nullptr) {
            throw Error(
                "can not access this TensorBlock, it has been released or "
                "moved inside a TensorMap or another TensorBlock"
            );
        }

        return block_;
    }

    /// Get the const `mts_block_t` pointer corresponding to this block.
    ///
    /// The block pointer is still managed by the current `TensorBlock`
    const mts_block_t* as_mts_block_t() const & {
        if (block_ == nullptr) {
            throw Error(
                "can not access this TensorBlock, it has been released or "
                "moved inside a TensorMap or another TensorBlock"
            );
        }

        return block_;
    }

    const mts_block_t* as_mts_block_t() && = delete;

    /// Create a new TensorBlock taking ownership of a raw `mts_block_t` pointer.
    static TensorBlock unsafe_from_ptr(mts_block_t* ptr) {
        return TensorBlock(ptr, /*view=*/false);
    }

    /// Create a new TensorBlock which is a view corresponding to a raw
    /// `mts_block_t` pointer.
    ///
    /// The view does not own the underlying data and will not free the
    /// corresponding memory. Callers of this functions are still responsible
    /// for freeing the block pointer when it is no longer needed.
    static TensorBlock unsafe_view_from_ptr(mts_block_t* ptr) {
        return TensorBlock(ptr, /*view=*/true);
    }

    /// Release the `mts_block_t` pointer corresponding to this `TensorBlock`.
    ///
    /// The block pointer is **no longer** managed by the current `TensorBlock`,
    /// and should manually be freed when no longer required.
    mts_block_t* release() {
        this->check_not_view("release");
        auto* ptr = block_;
        block_ = nullptr;
        is_view_ = true;
        return ptr;
    }

    /// Get a raw `MtsArray` corresponding to the values in this block.
    MtsArray mts_array() {
        mts_array_t array;
        std::memset(&array, 0, sizeof(array));

        details::check_status(
            mts_block_data(this->as_mts_block_t(), &array)
        );
        return MtsArray(array);
    }

    /// Get the labels in this block associated with the given `axis`.
    Labels labels(uintptr_t axis) const {
        const auto* ptr = mts_block_labels(this->as_mts_block_t(), axis);
        details::check_pointer(ptr);
        return Labels::unsafe_from_ptr(ptr);
    }

    /// Get the shape of the value array for this block
    std::vector<uintptr_t> values_shape() const {
        auto array = this->const_mts_array();
        return array.shape();
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Load a previously saved ``TensorBlock`` from the given path.
     *
     * This is identical to :cpp:func:`metatensor::io::load_block`, and provided
     * as a convenience API.
     *
     * \endverbatim
     */
    static TensorBlock load(
        const std::string& path,
        mts_create_array_callback_t create_array = details::default_create_array
    ) {
        return metatensor::io::load_block(path, create_array);
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Load a previously saved ``TensorBlock`` from an in-memory buffer.
     *
     * This is identical to :cpp:func:`metatensor::io::load_block_buffer`, and
     * provided as a convenience API.
     *
     * \endverbatim
     */
    static TensorBlock load_buffer(
        const uint8_t* buffer,
        size_t buffer_count,
        mts_create_array_callback_t create_array = details::default_create_array
    ) {
        return metatensor::io::load_block_buffer(buffer, buffer_count, create_array);
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Load a previously saved ``TensorBlock`` from an in-memory buffer.
     *
     * This is identical to :cpp:func:`metatensor::io::load_block_buffer`, and
     * provided as a convenience API.
     *
     * \endverbatim
     */
    template <typename Buffer>
    static TensorBlock load_buffer(
        const Buffer& buffer,
        mts_create_array_callback_t create_array = details::default_create_array
    ) {
        return metatensor::io::load_block_buffer<Buffer>(buffer, create_array);
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Save this ``TensorBlock`` to the given path.
     *
     * This is identical to :cpp:func:`metatensor::io::save`, and provided as a
     * convenience API.
     *
     * \endverbatim
     */
    void save(const std::string& path) const {
        metatensor::io::save(path, *this);
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Save this ``TensorBlock`` to an in-memory buffer.
     *
     * This is identical to :cpp:func:`metatensor::io::save_buffer`, and
     * provided as a convenience API.
     *
     * \endverbatim
     */
    std::vector<uint8_t> save_buffer() const {
        return metatensor::io::save_buffer(*this);
    }

    /*!
     * \verbatim embed:rst:leading-asterisk
     *
     * Save this ``TensorBlock`` to an in-memory buffer.
     *
     * This is identical to :cpp:func:`metatensor::io::save_buffer`, and
     * provided as a convenience API.
     *
     * \endverbatim
     */
    template <typename Buffer>
    Buffer save_buffer() const {
        return metatensor::io::save_buffer<Buffer>(*this);
    }

private:
    /// Constructor of a TensorBlock not associated with anything
    explicit TensorBlock(): TensorBlock(nullptr, /*view=*/true) {}

    /// Create a C++ TensorBlock from a C `mts_block_t` pointer. The C++
    /// block takes ownership of the C pointer if `view` is false.
    explicit TensorBlock(mts_block_t* block, bool view): block_(block), is_view_(view) {}

    /// Get the `MtsArray` for this block.
    ///
    /// The returned `MtsArray` should only be used in a const context
    MtsArray const_mts_array() const {
        mts_array_t array;
        std::memset(&array, 0, sizeof(array));

        details::check_status(
            mts_block_data(
                const_cast<TensorBlock*>(this)->as_mts_block_t(),
                &array
            )
        );
        return MtsArray(array);
    }

    void check_not_view(const char* method_name) const {
        if (is_view_) {
            throw Error(
                "can not call TensorBlock::" + std::string(method_name) +
                " on this block since it is inside a TensorMap or another TensorBlock"
            );
        }
    }

    friend class TensorMap;
    friend class metatensor_torch::TensorBlockHolder;
    friend TensorBlock metatensor::io::load_block(
        const std::string& path,
        mts_create_array_callback_t create_array
    );
    friend TensorBlock metatensor::io::load_block_buffer(
        const uint8_t* buffer,
        size_t buffer_count,
        mts_create_array_callback_t create_array
    );

    mts_block_t* block_;
    bool is_view_;

    /// reserve some space for future expansion of the class without breaking
    /// ABI
    uint8_t reserved_[16];
};

static_assert(std::is_nothrow_move_constructible_v<TensorBlock>, "TensorBlock must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<TensorBlock>, "TensorBlock must be nothrow move-assignable");

} // namespace metatensor
