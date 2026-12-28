#include "spiking_network_unified.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --synthetic          Run deterministic synthetic self-validation\n"
              << "  --data-dir <path>    Binary weights directory\n"
              << "  --dataset <path>     Binary validation dataset file (cifar100_val.bin)\n"
              << "  --samples <N>        Synthetic sample count (default: 512)\n"
              << "  --passes <N>         Passes per sweep (default: 20 synthetic, 100 dataset)\n"
              << "  --help               Show this help message\n";
}

void thread_worker(int passes, bool use_quantized, bool disable_blas,
                   std::atomic<int>& next_pass, const SpikingNetwork& master,
                   const float* images, const int* labels, int num_images,
                   float edge_threshold, int input_size, int hidden_size, int output_size,
                   float threshold_f, int threshold_q,
                   int* correct_count, int* first_pass_preds) {
    SpikingNetwork net(input_size, hidden_size, output_size,
                       threshold_f, 0.0f, threshold_q, 0, 1, use_quantized, disable_blas);
    net.share_weights_from(master);

    int local_correct = 0;
    int p;
    while ((p = next_pass.fetch_add(1)) < passes) {
        for (int i = 0; i < num_images; ++i) {
            int pred = net.forward_raw(&images[i * input_size], edge_threshold);
            if (p == 0 && first_pass_preds != nullptr) {
                first_pass_preds[i] = pred;
            }
            if (pred == labels[i]) {
                local_correct++;
            }
        }
    }
    *correct_count = local_correct;
}

double run_parallel_benchmark(int num_threads, int passes, bool use_quantized, bool disable_blas,
                              const SpikingNetwork& master,
                              const float* images, const int* labels, int num_images,
                              float edge_threshold, int input_size, int hidden_size, int output_size,
                              float threshold_f, int threshold_q,
                              double& avg_accuracy_out, int* first_pass_preds = nullptr) {
    std::vector<std::thread> threads;
    std::vector<int> correct_counts(num_threads, 0);
    std::atomic<int> next_pass(0);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back(thread_worker, passes, use_quantized, disable_blas,
                             std::ref(next_pass), std::cref(master),
                             images, labels, num_images, edge_threshold,
                             input_size, hidden_size, output_size, threshold_f, threshold_q,
                             &correct_counts[t], first_pass_preds);
    }
    for (auto& th : threads) {
        if (th.joinable()) th.join();
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double wall_time = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6;
    long long total_correct = 0;
    for (int c : correct_counts) total_correct += c;
    avg_accuracy_out = static_cast<double>(total_correct) / (static_cast<long long>(num_images) * passes) * 100.0;
    return wall_time;
}

} // namespace

int main(int argc, char** argv) {
    bool use_synthetic = false;
    std::string data_dir;
    std::string dataset_path;
    int num_images = 512;
    int passes = -1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--synthetic") {
            use_synthetic = true;
        } else if (arg == "--data-dir" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--dataset" && i + 1 < argc) {
            dataset_path = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            num_images = std::atoi(argv[++i]);
        } else if (arg == "--passes" && i + 1 < argc) {
            passes = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!use_synthetic && (data_dir.empty() || dataset_path.empty())) {
        std::cout << "No --data-dir/--dataset specified; defaulting to --synthetic mode.\n";
        use_synthetic = true;
    }

    const int input_size = 1024;
    const int hidden_size = 1024;
    const int output_size = 100;
    const float threshold_f = 1.0f;
    const int threshold_q = 383;
    const float edge_threshold = 0.2f;

    if (passes <= 0) {
        passes = use_synthetic ? 20 : 100;
    }

    std::vector<float> images;
    std::vector<int> labels;

    SpikingNetwork master_f(input_size, hidden_size, output_size,
                            threshold_f, 0.0f, threshold_q, 0, 1, false, false);
    SpikingNetwork master_q(input_size, hidden_size, output_size,
                            threshold_f, 0.0f, threshold_q, 0, 1, true, false);

    std::cout << "====================================================\n"
              << "  Native C++ HPC Parallel SNN Validator\n"
              << "====================================================\n";

    if (use_synthetic) {
        std::mt19937 gen(12345);
        std::uniform_real_distribution<float> pix_dist(0.0f, 1.0f);
        std::uniform_int_distribution<int> lbl_dist(0, output_size - 1);
        images.resize(static_cast<size_t>(num_images) * input_size);
        labels.resize(num_images);
        for (float& px : images) px = pix_dist(gen);
        for (int& lbl : labels) lbl = lbl_dist(gen);

        master_f.init_synthetic_weights(42);
        master_q.init_synthetic_weights(42);
        std::cout << "Mode: synthetic (" << num_images << " images, " << passes << " passes)\n";
    } else {
        num_images = 10000;
        if (!master_f.load_weights(data_dir) || !master_q.load_weights(data_dir)) {
            std::cerr << "Error: failed to load weights from " << data_dir << std::endl;
            return 1;
        }
        std::ifstream file(dataset_path, std::ios::binary);
        if (!file) {
            std::cerr << "Error: could not open dataset file at " << dataset_path << std::endl;
            return 1;
        }
        images.resize(static_cast<size_t>(num_images) * input_size);
        labels.resize(num_images);
        file.read(reinterpret_cast<char*>(images.data()), images.size() * sizeof(float));
        file.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int));
        if (!file) {
            std::cerr << "Error: failed reading dataset binary " << dataset_path << std::endl;
            return 1;
        }
        std::cout << "Mode: dataset (" << dataset_path << ", " << num_images << " images)\n";
    }

    // Check 1-thread vs 1-thread baseline predictions (self-consistency for synthetic)
    double acc_f = 0.0, acc_q = 0.0;
    std::vector<int> preds_f_ref(num_images, -1);
    std::vector<int> preds_q_ref(num_images, -1);
    run_parallel_benchmark(1, 1, false, false, master_f, images.data(), labels.data(), num_images,
                           edge_threshold, input_size, hidden_size, output_size,
                           threshold_f, threshold_q, acc_f, preds_f_ref.data());
    run_parallel_benchmark(1, 1, true, false, master_q, images.data(), labels.data(), num_images,
                           edge_threshold, input_size, hidden_size, output_size,
                           threshold_f, threshold_q, acc_q, preds_q_ref.data());

    std::printf("  * Float32 Accuracy   : %.2f%%\n", acc_f);
    std::printf("  * Quantized Accuracy : %.2f%%\n", acc_q);

    // Check multi-threaded predictions elementwise against single-threaded reference (pass 0)
    double acc_f_mt = 0.0, acc_q_mt = 0.0;
    std::vector<int> preds_f_mt(num_images, -1);
    std::vector<int> preds_q_mt(num_images, -1);
    run_parallel_benchmark(4, 4, false, true, master_f, images.data(), labels.data(), num_images,
                           edge_threshold, input_size, hidden_size, output_size,
                           threshold_f, threshold_q, acc_f_mt, preds_f_mt.data());
    run_parallel_benchmark(4, 4, true, false, master_q, images.data(), labels.data(), num_images,
                           edge_threshold, input_size, hidden_size, output_size,
                           threshold_f, threshold_q, acc_q_mt, preds_q_mt.data());

    for (int i = 0; i < num_images; ++i) {
        if (preds_f_mt[i] != preds_f_ref[i]) {
            std::cerr << "FAIL: Float32 1T vs 4T prediction mismatch at sample " << i
                      << " (ref=" << preds_f_ref[i] << ", mt=" << preds_f_mt[i] << ")" << std::endl;
            return 1;
        }
        if (preds_q_mt[i] != preds_q_ref[i]) {
            std::cerr << "FAIL: Quantized 1T vs 4T prediction mismatch at sample " << i
                      << " (ref=" << preds_q_ref[i] << ", mt=" << preds_q_mt[i] << ")" << std::endl;
            return 1;
        }
    }
    if (std::abs(acc_f_mt - acc_f) > 1e-4 || std::abs(acc_q_mt - acc_q) > 1e-4) {
        std::cerr << "FAIL: Multi-threaded accuracy mismatch (f32: " << acc_f_mt << " vs " << acc_f
                  << ", q: " << acc_q_mt << " vs " << acc_q << ")" << std::endl;
        return 1;
    }
    std::cout << "  => 1T vs 4T Elementwise Parity Check (" << num_images << " samples): PASSED\n";

    const std::vector<int> threads_to_test = {1, 2, 4, 8};
    const long long total_inferences = static_cast<long long>(num_images) * passes;

    std::cout << "\n--- Float32 SNN Thread Scaling (" << total_inferences << " inferences) ---\n"
              << "| Threads | Wall Time (s) | Throughput (img/sec) | Speedup | Efficiency |\n"
              << "|---------|---------------|----------------------|---------|------------|\n";
    double base_time = 1.0;
    for (int nt : threads_to_test) {
        double dummy_acc = 0.0;
        double wt = run_parallel_benchmark(nt, passes, false, (nt > 1), master_f,
                                           images.data(), labels.data(), num_images,
                                           edge_threshold, input_size, hidden_size, output_size,
                                           threshold_f, threshold_q, dummy_acc);
        if (nt == 1) base_time = wt;
        double tp = (wt > 0.0) ? (total_inferences / wt) : 0.0;
        double sp = (wt > 0.0) ? (base_time / wt) : 0.0;
        std::printf("|    %d    |  %8.3f     |     %10.1f       |  %5.2fx  |   %5.1f%%   |\n",
                    nt, wt, tp, sp, (sp / nt) * 100.0);
    }

    std::cout << "\n--- Quantized SNN Thread Scaling (" << total_inferences << " inferences) ---\n"
              << "| Threads | Wall Time (s) | Throughput (img/sec) | Speedup | Efficiency |\n"
              << "|---------|---------------|----------------------|---------|------------|\n";
    for (int nt : threads_to_test) {
        double dummy_acc = 0.0;
        double wt = run_parallel_benchmark(nt, passes, true, false, master_q,
                                           images.data(), labels.data(), num_images,
                                           edge_threshold, input_size, hidden_size, output_size,
                                           threshold_f, threshold_q, dummy_acc);
        if (nt == 1) base_time = wt;
        double tp = (wt > 0.0) ? (total_inferences / wt) : 0.0;
        double sp = (wt > 0.0) ? (base_time / wt) : 0.0;
        std::printf("|    %d    |  %8.3f     |     %10.1f       |  %5.2fx  |   %5.1f%%   |\n",
                    nt, wt, tp, sp, (sp / nt) * 100.0);
    }

    std::cout << "====================================================\n"
              << "  Validation Completed Successfully!\n"
              << "====================================================\n";
    return 0;
}
