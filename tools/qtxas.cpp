#include "qtxc/qtxc.hpp"
#include "log.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>

// The output is written only when the whole assembly has succeeded. On any
// failure an output file left by an earlier run is removed, so what is on
// disk is never an old kernel's words (unless the output path names the
// input or the profile, which are left alone).
int main(int argc, char** argv) {
    if (argc != 4) {
        nanosm::err("usage: qtxas DEVICE.json INPUT.asm OUTPUT.hex");
        return 2;
    }
    const std::filesystem::path output_path = argv[3];
    const int status = nanosm::run_main([&] {
        const auto profile = nanosm::load_device_profile(argv[1]);
        const auto kernel = nanosm::assemble_asm_file(argv[2], profile);
        const auto text = nanosm::emit_hex(kernel, &profile.mma_shapes);
        std::ofstream output(output_path);
        if (!output) throw std::runtime_error("cannot create output hex '" + output_path.string() + "'");
        output << text;
        output.close();
        if (!output) throw std::runtime_error("cannot write output hex '" + output_path.string() + "'");
        return 0;
    });
    if (status != 0) {
        std::error_code error;
        const bool own = !std::filesystem::equivalent(output_path, argv[1], error) &&
            !std::filesystem::equivalent(output_path, argv[2], error);
        if (own) std::filesystem::remove(output_path, error);
    }
    return status;
}
