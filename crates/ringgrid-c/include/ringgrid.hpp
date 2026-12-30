/*
 * ringgrid.hpp — thin, header-only C++ convenience layer over the ringgrid C
 * ABI (ringgrid.h). RAII handle, std::string results, exceptions instead of
 * status codes, and an ABI-version guard. This is sugar over the C surface —
 * the C ABI in ringgrid.h remains the source of truth.
 *
 * Requires C++17.
 */
#ifndef RINGGRID_HPP
#define RINGGRID_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ringgrid.h"

namespace ringgrid {

/// Thrown when a C ABI call returns a non-OK status. `what()` says what went
/// wrong in that call: which argument, key or value.
class Error : public std::runtime_error {
public:
    Error(RinggridStatus status, const char* message)
        : std::runtime_error(message), status_(status) {}

    RinggridStatus status() const noexcept { return status_; }

private:
    RinggridStatus status_;
};

namespace detail {

inline void check(RinggridStatus status) {
    if (status != RINGGRID_STATUS_OK) {
        throw Error(status, ringgrid_last_error_message());
    }
}

struct StringDeleter {
    void operator()(char* owned) const noexcept { ringgrid_string_free(owned); }
};

/// Run a `char**`-out C call and return its payload as a std::string. The
/// library's string is freed even when copying it throws.
template <class F>
inline std::string owned_string(F&& call) {
    char* out = nullptr;
    check(call(&out));
    const std::unique_ptr<char, StringDeleter> owned(out);
    return std::string(owned.get());
}

}  // namespace detail

// ── Images ──────────────────────────────────────────────────────────

/// Channel layout of an 8-bit image. Alpha is ignored.
enum class PixelFormat : RinggridPixelFormat {
    Gray = RINGGRID_PIXEL_FORMAT_GRAY,
    Rgb = RINGGRID_PIXEL_FORMAT_RGB,
    Rgba = RINGGRID_PIXEL_FORMAT_RGBA,
};

/// A view of the caller's 8-bit pixels, row by row from the top. It does not
/// own them: they must stay alive during the call the view is passed to.
class ImageView {
public:
    /// `row_stride` is the number of bytes from the start of one row to the
    /// start of the next; 0 means that rows follow each other without padding.
    ImageView(const std::uint8_t* data, std::uint32_t width, std::uint32_t height,
              PixelFormat format = PixelFormat::Gray, std::size_t row_stride = 0) noexcept
        : image_{data, width, height, row_stride, static_cast<RinggridPixelFormat>(format)} {}

    const RinggridImage* raw() const noexcept { return &image_; }

private:
    RinggridImage image_;
};

// ── Free functions ──────────────────────────────────────────────────

/// Library version string.
inline std::string version() {
    return detail::owned_string([](char** out) { return ringgrid_version(out); });
}

/// Runtime ABI version of the linked library.
inline std::uint32_t abi_version() { return ringgrid_abi_version(); }

/// The default coded-hex target as `ringgrid.target.v6` JSON.
inline std::string default_target_json() {
    return detail::owned_string([](char** out) { return ringgrid_default_target_json(out); });
}

/// The 24×24 plain-rect target (with origin dots) as JSON.
inline std::string rect_24x24_target_json() {
    return detail::owned_string([](char** out) { return ringgrid_rect_24x24_target_json(out); });
}

/// The default detection config for a target, as JSON.
inline std::string default_config_json(const std::string& target_json) {
    return detail::owned_string(
        [&](char** out) { return ringgrid_default_config_json(target_json.c_str(), out); });
}

/// The four-tier-wide scale-tier preset as JSON (`[{"prior": {...}}, ...]`),
/// the `tiers` value of a `{"scale": {"mode": "tiers", "tiers": ...}}` config.
inline std::string scale_tiers_four_tier_wide_json() {
    return detail::owned_string(
        [](char** out) { return ringgrid_scale_tiers_four_tier_wide_json(out); });
}

/// The two-tier-standard scale-tier preset as JSON.
inline std::string scale_tiers_two_tier_standard_json() {
    return detail::owned_string(
        [](char** out) { return ringgrid_scale_tiers_two_tier_standard_json(out); });
}

// ── Detector ────────────────────────────────────────────────────────

/// Owning, move-only RAII wrapper over a `RinggridDetector*`.
///
/// Detection methods take an `ImageView` (`{data, width, height}` for packed
/// grayscale pixels) and return the JSON result as a `std::string`, throwing
/// `Error` on failure. The
/// detection strategy is the config's `scale` (`fixed`, `adaptive` or
/// `tiers`): pick it with `with_config` or `update_config`.
class Detector {
public:
    /// Construct from a target layout JSON string (`ringgrid.target.v6`).
    explicit Detector(const std::string& target_json) {
        check_abi();
        detail::check(ringgrid_detector_new(target_json.c_str(), &handle_));
    }

    /// Construct from a target and a (possibly partial) `DetectConfig` JSON,
    /// e.g. `{"scale": {"mode": "adaptive"}}`.
    static Detector with_config(const std::string& target_json, const std::string& config_json) {
        check_abi();
        RinggridDetector* h = nullptr;
        detail::check(
            ringgrid_detector_with_config(target_json.c_str(), config_json.c_str(), &h));
        return Detector(h);
    }

    ~Detector() {
        if (handle_ != nullptr) {
            ringgrid_detector_free(handle_);
        }
    }

    Detector(Detector&& other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }
    Detector& operator=(Detector&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                ringgrid_detector_free(handle_);
            }
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    // ── Config ──────────────────────────────────────────────────────

    std::string config_json() const {
        return detail::owned_string(
            [&](char** out) { return ringgrid_detector_config_json(handle_, out); });
    }

    void update_config(const std::string& overlay_json) {
        detail::check(ringgrid_detector_update_config(handle_, overlay_json.c_str()));
    }

    // ── Detection ───────────────────────────────────────────────────

    std::string detect(const ImageView& image) const {
        return detail::owned_string(
            [&](char** out) { return ringgrid_detect(handle_, image.raw(), out); });
    }

    /// Two-pass detection through a known lens model (`lens_json`, see
    /// `ringgrid_detect_with_mapper`). Needs the `fixed` scale mode and no
    /// `self_undistort`.
    std::string detect_with_mapper(const ImageView& image, const std::string& lens_json) const {
        return detail::owned_string([&](char** out) {
            return ringgrid_detect_with_mapper(handle_, image.raw(), lens_json.c_str(), out);
        });
    }

    /// `detect` plus diagnostics: `{"result": ..., "diagnostics": ...}`.
    std::string detect_with_diagnostics(const ImageView& image) const {
        return detail::owned_string([&](char** out) {
            return ringgrid_detect_with_diagnostics(handle_, image.raw(), nullptr, out);
        });
    }

    /// `detect_with_mapper` plus diagnostics.
    std::string detect_with_diagnostics(const ImageView& image,
                                        const std::string& lens_json) const {
        return detail::owned_string([&](char** out) {
            return ringgrid_detect_with_diagnostics(handle_, image.raw(), lens_json.c_str(), out);
        });
    }

    // ── Proposals + heatmap ─────────────────────────────────────────

    std::string propose_with_heatmap(const ImageView& image) {
        return detail::owned_string([&](char** out) {
            return ringgrid_propose_with_heatmap(handle_, image.raw(), out);
        });
    }

    /// The last heatmap, copied out of the handle's borrowed buffer.
    std::vector<float> heatmap() const {
        const float* ptr = nullptr;
        std::size_t len = 0;
        detail::check(ringgrid_heatmap_data(handle_, &ptr, &len));
        return std::vector<float>(ptr, ptr + len);
    }

    std::uint32_t heatmap_width() const { return ringgrid_heatmap_width(handle_); }
    std::uint32_t heatmap_height() const { return ringgrid_heatmap_height(handle_); }

    /// The underlying C handle (borrowed; still owned by this object).
    RinggridDetector* raw() const noexcept { return handle_; }

private:
    explicit Detector(RinggridDetector* handle) : handle_(handle) {}

    static void check_abi() {
        if (ringgrid_abi_version() != RINGGRID_ABI_VERSION) {
            throw std::runtime_error(
                "ringgrid ABI version mismatch between ringgrid.h and the linked library");
        }
    }

    RinggridDetector* handle_ = nullptr;
};

}  // namespace ringgrid

#endif  // RINGGRID_HPP
