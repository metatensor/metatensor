#pragma once

#include <cstring>
#include <cstdio>

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include <metatensor.h>

namespace metatensor {
    /// Exception class used for all errors in metatensor
    class Error: public std::runtime_error {
    public:
        /// Create a new Error with the given `message`
        Error(const std::string& message): std::runtime_error(message) {}
    };

    namespace details {
        /// Check if a return status from the C API indicates an error, and if it is
        /// the case, throw an exception of type `metatensor::Error` with the last
        /// error message from the library.
        inline void check_status(mts_status_t status) {
            if (status == MTS_SUCCESS) {
                return;
            } else if (status == MTS_CALLBACK_ERROR) {
                const char* message = nullptr;
                const char* origin = nullptr;
                void* data = nullptr;
                mts_last_error(&message, &origin, &data);
                if (origin != nullptr &&std::strcmp(origin, "C++ exception") == 0 && data != nullptr) {
                    std::rethrow_exception(*static_cast<std::exception_ptr*>(data));
                } else {
                    throw Error(message == nullptr ? "unknown error" : message);
                }
            } else {
                const char* message = nullptr;
                mts_last_error(&message, nullptr, nullptr);
                throw Error(message == nullptr ? "unknown error" : message);
            }
        }

        /// Call the given `function` with the given `args` (the function should
        /// return an `mts_status_t`), catching any C++ exception, and translating
        /// them to negative metatensor error code.
        ///
        /// This is required to prevent callbacks unwinding through the C API.
        template<typename Function, typename ...Args>
        inline mts_status_t catch_exceptions(Function function, Args ...args) noexcept {
            try {
                function(std::move(args)...);
                return MTS_SUCCESS;
            } catch (...) {
                auto current_exception = std::current_exception();

                const char* message = nullptr;
                try {
                    std::rethrow_exception(current_exception);
                } catch (const std::exception& e) {
                    message = e.what();
                } catch (...) {
                    message = "C++ code threw an exception that was not a std::exception";
                }

                std::exception_ptr* exception_ptr = nullptr;
                try {
                    exception_ptr = new std::exception_ptr(current_exception);
                } catch (...) {
                    // if we can not allocate memory for the exception, we
                    // still report the error message below, and `check_status`
                    // will throw a `metatensor::Error` instead of the original
                    // exception.
                    exception_ptr = nullptr;
                }

                auto status = mts_set_last_error(
                    message,
                    "C++ exception",
                    exception_ptr,
                    [](void *ptr) noexcept { delete static_cast<std::exception_ptr*>(ptr); }
                );

                if (status != MTS_SUCCESS) {
                    // If we failed to set the error, we are in a very bad state,
                    // but we should still try to report the original error
                    // message if possible.
                    std::fprintf(stderr, "INTERNAL ERROR: unable to set last error after C++ callback failure (status: %d). ", status);
                    if (message != nullptr) {
                        fprintf(stderr, "C++ error was: %s\n", message);
                    } else {
                        fprintf(stderr, "Unknown C++ error\n");
                    }
                    delete exception_ptr;
                }

                return MTS_CALLBACK_ERROR;
            }
        }

        /// Check if a pointer allocated by the C API is null, and if it is the
        /// case, throw an exception of type `metatensor::Error` with the last
        /// error message from the library.
        inline void check_pointer(const void* pointer) {
            if (pointer == nullptr) {
                const char* message = nullptr;
                const char* origin = nullptr;
                void* data = nullptr;
                mts_last_error(&message, &origin, &data);
                if (std::strcmp(origin, "C++ exception") == 0 && data != nullptr) {
                    std::rethrow_exception(*static_cast<std::exception_ptr*>(data));
                } else {
                    throw Error(message);
                }
            }
        }
    } // namespace details
} // namespace metatensor
