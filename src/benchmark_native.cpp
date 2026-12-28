#include "spiking_network_unified.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --synthetic          Use deterministic in-memory synthetic weights\n"
              << "  --data-dir <path>    Load binary weights from <path>\n"
              << "  --iters <N>          Timed iterations per sparsity level (default: 100000)\n"
              << "  --samples <N>        Alias for --iters\n"
              << "  --help               Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    bool use_synthetic = false;
    std::string data_dir;
    int runs = 100000;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--synthetic") {
            use_synthetic = true;
        } else if (arg == "--data-dir" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if ((arg == "--iters" || arg == "--samples") && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
            if (runs <= 0) {
                std::cerr << "Error: iteration count must be positive." << std::endl;
                return 1;
            }
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!use_synthetic && data_dir.empty()) {
        std::cout << "No --data-dir specified; defaulting to --synthetic mode.\n";
        use_synthetic = true;
    }

    const int input_size = 1024;
    const int hidden_size = 1024;
    const int output_size = 100;
    const float threshold_f = 1.0f;
    const int threshold_q = 383;
    const int timesteps = 1;

    SpikingNetwork net_f(input_size, hidden_size, output_size,
                         threshold_f, 0.0f, 0, 0, timesteps, false);
    SpikingNetwork net_q(input_size, hidden_size, output_size,
                         0.0f, 0.0f, threshold_q, 0, timesteps, true);

    if (use_synthetic) {
        net_f.init_synthetic_weights(42);
        net_q.init_synthetic_weights(42);
    } else {
        if (!net_f.load_weights(data_dir)) {
            std::cerr << "Error: failed to load Float32 weights from " << data_dir << std::endl;
            return 1;
        }
        if (!net_q.load_weights(data_dir)) {
            std::cerr << "Error: failed to load Quantized weights from " << data_dir << std::endl;
            return 1;
        }
    }

    const std::vector<float> sparsities = {0.99f, 0.98f, 0.95f, 0.90f, 0.80f, 0.50f, 0.20f};
    const int warmup_runs = std::min(5000, std::max(100, runs / 10));

    std::cout << "====================================================\n"
              << " Native C++ Benchmark (" << (use_synthetic ? "synthetic" : data_dir)
              << ", iters=" << runs << ")\n"
              << "====================================================\n"
              << "| Sparsity | Active Spikes | Float32 C++ (us) | Quantized C++ (us) |\n"
              << "|----------|---------------|------------------|--------------------|\n";

    std::mt19937 gen(42);
    volatile int sink = 0;

    for (float sparsity : sparsities) {
        int num_active = std::max(1, static_cast<int>(input_size * (1.0f - sparsity)));

        std::vector<int> all_indices(input_size);
        std::iota(all_indices.begin(), all_indices.end(), 0);
        std::shuffle(all_indices.begin(), all_indices.end(), gen);
        std::vector<int> active_indices(all_indices.begin(), all_indices.begin() + num_active);

        for (int r = 0; r < warmup_runs; ++r) {
            sink += net_f.forward(active_indices.data(), num_active);
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < runs; ++r) {
            sink += net_f.forward(active_indices.data(), num_active);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double latency_f = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
                           / static_cast<double>(runs) / 1000.0;

        for (int r = 0; r < warmup_runs; ++r) {
            sink += net_q.forward(active_indices.data(), num_active);
        }
        t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < runs; ++r) {
            sink += net_q.forward(active_indices.data(), num_active);
        }
        t1 = std::chrono::high_resolution_clock::now();
        double latency_q = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
                           / static_cast<double>(runs) / 1000.0;

        std::printf("| %5.1f%%   | %4d          | %8.3f us       | %8.3f us         |\n",
                    sparsity * 100.0f, num_active, latency_f, latency_q);
    }
    (void)sink;
    return 0;
}
