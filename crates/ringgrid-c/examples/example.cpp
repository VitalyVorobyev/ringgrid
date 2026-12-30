/*
 * example.cpp — minimal C++ consumer using the RAII convenience header.
 *
 * Demonstrates the ringgrid::Detector RAII wrapper, a std::string result, and
 * the exception path on invalid input.
 */
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "ringgrid.hpp"

int main() {
    try {
        std::cout << "ringgrid " << ringgrid::version() << " (ABI " << ringgrid::abi_version()
                  << ")\n";

        ringgrid::Detector detector(ringgrid::default_target_json());

        const std::uint32_t width = 64, height = 48;
        std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height, 0);
        const ringgrid::ImageView image(pixels.data(), width, height);
        std::string result = detector.detect(image);
        std::cout << "detect: " << result.size() << " bytes\n";
        if (result.find("detected_markers") == std::string::npos) {
            std::cerr << "missing detected_markers\n";
            return 1;
        }

        // Colour pixels with padded rows: the same picture, the same result.
        const std::size_t row_stride = 3 * static_cast<std::size_t>(width) + 5;
        std::vector<std::uint8_t> rgb(row_stride * height, 0);
        const ringgrid::ImageView rgb_image(rgb.data(), width, height, ringgrid::PixelFormat::Rgb,
                                            row_stride);
        if (detector.detect(rgb_image) != result) {
            std::cerr << "RGB and gray results differ\n";
            return 1;
        }

        // The scale strategy is config: an adaptive detector, then diagnostics.
        ringgrid::Detector adaptive = ringgrid::Detector::with_config(
            ringgrid::default_target_json(), R"({"scale": {"mode": "adaptive"}})");
        std::string combined = adaptive.detect_with_diagnostics(image);
        if (combined.find("\"diagnostics\"") == std::string::npos) {
            std::cerr << "missing diagnostics\n";
            return 1;
        }
        std::cout << "adaptive detect_with_diagnostics: " << combined.size() << " bytes\n";

        // A known lens works with the fixed scale mode (the default); with any
        // other it is an error, not an ignored setting.
        const std::string lens =
            R"({"kind": "division", "lambda": -1e-6, "cx": 32.0, "cy": 24.0})";
        detector.detect_with_mapper(image, lens);
        try {
            adaptive.detect_with_mapper(image, lens);
            std::cerr << "expected an exception for a mapper with the adaptive scale\n";
            return 1;
        } catch (const ringgrid::Error& e) {
            std::cout << "expected error for mapper + adaptive: " << e.what() << "\n";
        }

        // `what()` names the offending config field.
        try {
            detector.update_config(R"({"advanced": {"decode": {"n_radial_rings": 0}}})");
            std::cerr << "expected an exception for an invalid config\n";
            return 1;
        } catch (const ringgrid::Error& e) {
            std::cout << "expected error for invalid config: " << e.what() << "\n";
            if (e.status() != RINGGRID_STATUS_ERR_BAD_CONFIG ||
                std::string(e.what()).find("n_radial_rings") == std::string::npos) {
                return 1;
            }
        }

        // The exception path: invalid target JSON must throw ringgrid::Error.
        try {
            ringgrid::Detector bad("not json");
            std::cerr << "expected an exception for invalid JSON\n";
            return 1;
        } catch (const ringgrid::Error& e) {
            std::cout << "expected error for invalid JSON: " << e.what() << "\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "unexpected error: " << e.what() << "\n";
        return 1;
    }
}
