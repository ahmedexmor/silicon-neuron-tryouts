#include "spiking_network_unified.h"
#include "simd_utils.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define HAS_ACCELERATE
#endif

// -----------------------------------------------------------------------------
// Float32 Vector Addition Helper
// -----------------------------------------------------------------------------
inline void add_row_float32(float* accumulator, const float* row, int size) {
#if defined(ARCH_ARM_NEON)
    int i = 0;
    if (size % 16 == 0) {
        for (; i < size; i += 16) {
            float32x4_t a0 = vld1q_f32(accumulator + i);
            float32x4_t a1 = vld1q_f32(accumulator + i + 4);
            float32x4_t a2 = vld1q_f32(accumulator + i + 8);
            float32x4_t a3 = vld1q_f32(accumulator + i + 12);

            float32x4_t r0 = vld1q_f32(row + i);
            float32x4_t r1 = vld1q_f32(row + i + 4);
            float32x4_t r2 = vld1q_f32(row + i + 8);
            float32x4_t r3 = vld1q_f32(row + i + 12);

            vst1q_f32(accumulator + i, vaddq_f32(a0, r0));
            vst1q_f32(accumulator + i + 4, vaddq_f32(a1, r1));
            vst1q_f32(accumulator + i + 8, vaddq_f32(a2, r2));
            vst1q_f32(accumulator + i + 12, vaddq_f32(a3, r3));
        }
    } else if (size % 4 == 0) {
        for (; i < size; i += 4) {
            float32x4_t a = vld1q_f32(accumulator + i);
            float32x4_t r = vld1q_f32(row + i);
            vst1q_f32(accumulator + i, vaddq_f32(a, r));
        }
    } else if (size == 10) {
        float32x4_t a0 = vld1q_f32(accumulator);
        float32x4_t a1 = vld1q_f32(accumulator + 4);
        float32x4_t r0 = vld1q_f32(row);
        float32x4_t r1 = vld1q_f32(row + 4);
        vst1q_f32(accumulator, vaddq_f32(a0, r0));
        vst1q_f32(accumulator + 4, vaddq_f32(a1, r1));
        accumulator[8] += row[8];
        accumulator[9] += row[9];
        i = 10;
    } else {
        for (; i <= size - 4; i += 4) {
            float32x4_t a = vld1q_f32(accumulator + i);
            float32x4_t r = vld1q_f32(row + i);
            vst1q_f32(accumulator + i, vaddq_f32(a, r));
        }
    }
    for (; i < size; ++i) {
        accumulator[i] += row[i];
    }
#elif defined(ARCH_X86_AVX2)
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 a = _mm256_loadu_ps(accumulator + i);
        __m256 r = _mm256_loadu_ps(row + i);
        _mm256_storeu_ps(accumulator + i, _mm256_add_ps(a, r));
    }
    for (; i < size; ++i) {
        accumulator[i] += row[i];
    }
#else
    for (int i = 0; i < size; ++i) {
        accumulator[i] += row[i];
    }
#endif
}

// -----------------------------------------------------------------------------
// SpikingNetwork Unified Class Implementation
// -----------------------------------------------------------------------------
SpikingNetwork::SpikingNetwork(int input_size, int hidden_size, int output_size,
                               float threshold_f, float leak_decay_f,
                               int threshold_q, int leak_shift,
                               int timesteps, bool use_quantized, bool disable_blas)
    : input_size_(input_size), hidden_size_(hidden_size), output_size_(output_size),
      timesteps_(timesteps), use_quantized_(use_quantized), disable_blas_(disable_blas),
      owns_weights_(true), threshold_f_(threshold_f),
      threshold_q_(threshold_q), leak_shift_(leak_shift) {
    (void)leak_decay_f;
    w_hidden_f_ = nullptr;
    w_output_f_ = nullptr;
    b_hidden_f_ = nullptr;
    b_output_f_ = nullptr;
    hidden_potentials_f_ = nullptr;
    output_potentials_f_ = nullptr;
    inputs_dense_f_ = nullptr;
    hidden_dense_f_ = nullptr;
    hidden_spikes_f_ = nullptr;

    w_hidden_q_ = nullptr;
    w_output_q_ = nullptr;
    b_hidden_q_ = nullptr;
    b_output_q_ = nullptr;
    hidden_potentials_q_ = nullptr;
    output_potentials_q_ = nullptr;
    inputs_dense_q_ = nullptr;
    hidden_dense_q_ = nullptr;
    hidden_spikes_q_ = nullptr;

    if (!use_quantized_) {
        w_hidden_f_ = new float[input_size_ * hidden_size_];
        w_output_f_ = new float[hidden_size_ * output_size_];
        b_hidden_f_ = new float[hidden_size_];
        b_output_f_ = new float[output_size_];

        hidden_potentials_f_ = new float[hidden_size_];
        output_potentials_f_ = new float[output_size_];
        inputs_dense_f_ = new float[input_size_];
        hidden_dense_f_ = new float[hidden_size_];
        hidden_spikes_f_ = new int[hidden_size_];
    } else {
        w_hidden_q_ = new int8_t[input_size_ * hidden_size_];
        w_output_q_ = new int8_t[hidden_size_ * output_size_];
        b_hidden_q_ = new int16_t[hidden_size_];
        b_output_q_ = new int16_t[output_size_];

        hidden_potentials_q_ = new int16_t[hidden_size_];
        output_potentials_q_ = new int16_t[output_size_];
        inputs_dense_q_ = new int8_t[input_size_];
        hidden_dense_q_ = new int8_t[hidden_size_];
        hidden_spikes_q_ = new int[hidden_size_];
    }
}

SpikingNetwork::~SpikingNetwork() {
    if (owns_weights_) {
        delete[] w_hidden_f_;
        delete[] w_output_f_;
        delete[] b_hidden_f_;
        delete[] b_output_f_;
        delete[] w_hidden_q_;
        delete[] w_output_q_;
        delete[] b_hidden_q_;
        delete[] b_output_q_;
    }
    delete[] hidden_potentials_f_;
    delete[] output_potentials_f_;
    delete[] inputs_dense_f_;
    delete[] hidden_dense_f_;
    delete[] hidden_spikes_f_;

    delete[] hidden_potentials_q_;
    delete[] output_potentials_q_;
    delete[] inputs_dense_q_;
    delete[] hidden_dense_q_;
    delete[] hidden_spikes_q_;
}

bool SpikingNetwork::load_weights(const std::string& folder_path) {
    std::string sep = "/";
    if (folder_path.empty() || folder_path.back() == '/' || folder_path.back() == '\\') {
        sep = "";
    }

    auto load_binary = [](const std::string& path, void* dest, size_t num_bytes) -> bool {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::cerr << "[C++ SpikingNetwork] Error: Failed to open weights file: "
                      << path << std::endl;
            return false;
        }
        size_t read = std::fread(dest, 1, num_bytes, f);
        std::fclose(f);
        if (read != num_bytes) {
            std::cerr << "[C++ SpikingNetwork] Error: Expected " << num_bytes
                      << " bytes, read " << read << " from " << path << std::endl;
            return false;
        }
        return true;
    };

    if (!use_quantized_) {
        if (!load_binary(folder_path + sep + "w_hidden.bin", w_hidden_f_,
                         static_cast<size_t>(input_size_) * hidden_size_ * sizeof(float))) return false;
        if (!load_binary(folder_path + sep + "b_hidden.bin", b_hidden_f_,
                         static_cast<size_t>(hidden_size_) * sizeof(float))) return false;
        if (!load_binary(folder_path + sep + "w_output.bin", w_output_f_,
                         static_cast<size_t>(hidden_size_) * output_size_ * sizeof(float))) return false;
        if (!load_binary(folder_path + sep + "b_output.bin", b_output_f_,
                         static_cast<size_t>(output_size_) * sizeof(float))) return false;
    } else {
        if (!load_binary(folder_path + sep + "w_hidden_q.bin", w_hidden_q_,
                         static_cast<size_t>(input_size_) * hidden_size_ * sizeof(int8_t))) return false;
        if (!load_binary(folder_path + sep + "b_hidden_q.bin", b_hidden_q_,
                         static_cast<size_t>(hidden_size_) * sizeof(int16_t))) return false;
        if (!load_binary(folder_path + sep + "w_output_q.bin", w_output_q_,
                         static_cast<size_t>(hidden_size_) * output_size_ * sizeof(int8_t))) return false;
        if (!load_binary(folder_path + sep + "b_output_q.bin", b_output_q_,
                         static_cast<size_t>(output_size_) * sizeof(int16_t))) return false;
    }
    return true;
}

void SpikingNetwork::init_synthetic_weights(uint32_t seed) {
    std::mt19937 gen(seed);
    if (!use_quantized_) {
        std::uniform_real_distribution<float> w_dist(-0.08f, 0.08f);
        std::uniform_real_distribution<float> b_dist(-0.05f, 0.05f);
        for (int i = 0; i < input_size_ * hidden_size_; ++i) w_hidden_f_[i] = w_dist(gen);
        for (int i = 0; i < hidden_size_; ++i) b_hidden_f_[i] = b_dist(gen);
        for (int i = 0; i < hidden_size_ * output_size_; ++i) w_output_f_[i] = w_dist(gen);
        for (int i = 0; i < output_size_; ++i) b_output_f_[i] = b_dist(gen);
    } else {
        std::uniform_int_distribution<int> w_dist(-16, 16);
        std::uniform_int_distribution<int> b_dist(-10, 10);
        for (int i = 0; i < input_size_ * hidden_size_; ++i) {
            w_hidden_q_[i] = static_cast<int8_t>(w_dist(gen));
        }
        for (int i = 0; i < hidden_size_; ++i) {
            b_hidden_q_[i] = static_cast<int16_t>(b_dist(gen));
        }
        for (int i = 0; i < hidden_size_ * output_size_; ++i) {
            w_output_q_[i] = static_cast<int8_t>(w_dist(gen));
        }
        for (int i = 0; i < output_size_; ++i) {
            b_output_q_[i] = static_cast<int16_t>(b_dist(gen));
        }
    }
}

int SpikingNetwork::forward(const int* active_input_indices, int num_active) {
    if (!use_quantized_) {
        // =====================================================================
        // FLOAT32 HYBRID ENGINE
        // =====================================================================
        std::memcpy(hidden_potentials_f_, b_hidden_f_, hidden_size_ * sizeof(float));

        bool use_dense = (num_active >= input_size_ * 0.15f) && !disable_blas_;
        if (!use_dense) {
            for (int k = 0; k < num_active; ++k) {
                int idx = active_input_indices[k];
                if (idx >= 0 && idx < input_size_) {
                    add_row_float32(hidden_potentials_f_, &w_hidden_f_[idx * hidden_size_], hidden_size_);
                }
            }
        } else {
            std::memset(inputs_dense_f_, 0, input_size_ * sizeof(float));
            for (int k = 0; k < num_active; ++k) {
                int idx = active_input_indices[k];
                if (idx >= 0 && idx < input_size_) {
                    inputs_dense_f_[idx] = 1.0f;
                }
            }
#if defined(HAS_ACCELERATE)
            cblas_sgemv(CblasColMajor, CblasNoTrans, hidden_size_, input_size_, 1.0f,
                        w_hidden_f_, hidden_size_, inputs_dense_f_, 1, 1.0f, hidden_potentials_f_, 1);
#else
            for (int j = 0; j < hidden_size_; ++j) {
                float sum = 0.0f;
                for (int i = 0; i < input_size_; ++i) {
                    sum += inputs_dense_f_[i] * w_hidden_f_[i * hidden_size_ + j];
                }
                hidden_potentials_f_[j] += sum;
            }
#endif
        }

        int num_hidden_spikes = 0;
        for (int j = 0; j < hidden_size_; ++j) {
            if (hidden_potentials_f_[j] >= threshold_f_) {
                hidden_spikes_f_[num_hidden_spikes++] = j;
            }
        }

        std::memcpy(output_potentials_f_, b_output_f_, output_size_ * sizeof(float));
        bool use_dense_hidden = (num_hidden_spikes >= hidden_size_ * 0.15f) && !disable_blas_;
        if (!use_dense_hidden) {
            for (int k = 0; k < num_hidden_spikes; ++k) {
                int idx = hidden_spikes_f_[k];
                if (idx >= 0 && idx < hidden_size_) {
                    add_row_float32(output_potentials_f_, &w_output_f_[idx * output_size_], output_size_);
                }
            }
        } else {
            std::memset(hidden_dense_f_, 0, hidden_size_ * sizeof(float));
            for (int k = 0; k < num_hidden_spikes; ++k) {
                hidden_dense_f_[hidden_spikes_f_[k]] = 1.0f;
            }
#if defined(HAS_ACCELERATE)
            cblas_sgemv(CblasColMajor, CblasNoTrans, output_size_, hidden_size_, 1.0f,
                        w_output_f_, output_size_, hidden_dense_f_, 1, 1.0f, output_potentials_f_, 1);
#else
            for (int j = 0; j < output_size_; ++j) {
                float sum = 0.0f;
                for (int i = 0; i < hidden_size_; ++i) {
                    sum += hidden_dense_f_[i] * w_output_f_[i * output_size_ + j];
                }
                output_potentials_f_[j] += sum;
            }
#endif
        }

        int max_idx = 0;
        float max_val = output_potentials_f_[0];
        for (int j = 1; j < output_size_; ++j) {
            if (output_potentials_f_[j] > max_val) {
                max_val = output_potentials_f_[j];
                max_idx = j;
            }
        }
        return max_idx;
    }

    // =========================================================================
    // QUANTIZED INT8/INT16 LIF SNN ENGINE
    // =========================================================================
    std::memset(hidden_potentials_q_, 0, hidden_size_ * sizeof(int16_t));
    std::memset(output_potentials_q_, 0, output_size_ * sizeof(int16_t));

    bool use_dense = (num_active >= input_size_ * 0.15f);
    if (use_dense) {
        std::memset(inputs_dense_q_, 0, input_size_ * sizeof(int8_t));
        for (int k = 0; k < num_active; ++k) {
            int idx = active_input_indices[k];
            if (idx >= 0 && idx < input_size_) {
                inputs_dense_q_[idx] = 1;
            }
        }
    }

    for (int t = 0; t < timesteps_; ++t) {
        if (t > 0) {
            simd_apply_leak_int16(hidden_potentials_q_, hidden_size_, leak_shift_);
        }

        for (int j = 0; j < hidden_size_; ++j) {
            hidden_potentials_q_[j] = saturating_add_i16(hidden_potentials_q_[j], b_hidden_q_[j]);
        }

        if (use_dense) {
            for (int i = 0; i < input_size_; ++i) {
                if (inputs_dense_q_[i]) {
#if defined(ARCH_ARM_NEON) || defined(ARCH_X86_AVX2)
                    if (i + 1 < input_size_) {
                        __builtin_prefetch(&w_hidden_q_[(i + 1) * hidden_size_], 0, 3);
                    }
#endif
                    simd_add_row_int8_to_int16(hidden_potentials_q_,
                                               &w_hidden_q_[i * hidden_size_], hidden_size_);
                }
            }
        } else {
            for (int k = 0; k < num_active; ++k) {
                int idx = active_input_indices[k];
                if (idx >= 0 && idx < input_size_) {
                    simd_add_row_int8_to_int16(hidden_potentials_q_,
                                               &w_hidden_q_[idx * hidden_size_], hidden_size_);
                }
            }
        }

        int num_hidden_spikes = 0;
        for (int j = 0; j < hidden_size_; ++j) {
            if (hidden_potentials_q_[j] >= threshold_q_) {
                hidden_spikes_q_[num_hidden_spikes++] = j;
                hidden_potentials_q_[j] -= threshold_q_; // Soft reset
            }
        }

        if (t > 0) {
            simd_apply_leak_int16(output_potentials_q_, output_size_, leak_shift_);
        }

        for (int j = 0; j < output_size_; ++j) {
            output_potentials_q_[j] = saturating_add_i16(output_potentials_q_[j], b_output_q_[j]);
        }

        bool use_dense_hidden = (num_hidden_spikes >= hidden_size_ * 0.15f);
        if (use_dense_hidden) {
            std::memset(hidden_dense_q_, 0, hidden_size_ * sizeof(int8_t));
            for (int k = 0; k < num_hidden_spikes; ++k) {
                hidden_dense_q_[hidden_spikes_q_[k]] = 1;
            }
            for (int i = 0; i < hidden_size_; ++i) {
                if (hidden_dense_q_[i]) {
#if defined(ARCH_ARM_NEON) || defined(ARCH_X86_AVX2)
                    if (i + 1 < hidden_size_) {
                        __builtin_prefetch(&w_output_q_[(i + 1) * output_size_], 0, 3);
                    }
#endif
                    simd_add_row_int8_to_int16(output_potentials_q_,
                                               &w_output_q_[i * output_size_], output_size_);
                }
            }
        } else {
            for (int k = 0; k < num_hidden_spikes; ++k) {
                int idx = hidden_spikes_q_[k];
                if (idx >= 0 && idx < hidden_size_) {
                    simd_add_row_int8_to_int16(output_potentials_q_,
                                               &w_output_q_[idx * output_size_], output_size_);
                }
            }
        }
    }

    int max_idx = 0;
    int16_t max_val = output_potentials_q_[0];
    for (int j = 1; j < output_size_; ++j) {
        if (output_potentials_q_[j] > max_val) {
            max_val = output_potentials_q_[j];
            max_idx = j;
        }
    }
    return max_idx;
}

int SpikingNetwork::forward_raw(const float* raw_image_pixels, float edge_threshold) {
    int width = static_cast<int>(std::sqrt(input_size_));
    int height = width;

    std::vector<int> active_indices(input_size_);
    int num_active = 0;

    auto get_pixel = [&](int row, int col) -> float {
        if (row < 0) row = 0;
        if (row >= height) row = height - 1;
        if (col < 0) col = 0;
        if (col >= width) col = width - 1;
        return raw_image_pixels[row * width + col];
    };

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            float gx = -get_pixel(r - 1, c - 1) + get_pixel(r - 1, c + 1)
                       - 2.0f * get_pixel(r, c - 1) + 2.0f * get_pixel(r, c + 1)
                       - get_pixel(r + 1, c - 1) + get_pixel(r + 1, c + 1);

            float gy = -get_pixel(r - 1, c - 1) - 2.0f * get_pixel(r - 1, c) - get_pixel(r - 1, c + 1)
                       + get_pixel(r + 1, c - 1) + 2.0f * get_pixel(r + 1, c) + get_pixel(r + 1, c + 1);

            float mag = std::sqrt(gx * gx + gy * gy);

            if (mag > edge_threshold) {
                active_indices[num_active++] = r * width + c;
            }
        }
    }

    return forward(active_indices.data(), num_active);
}

void SpikingNetwork::share_weights_from(const SpikingNetwork& master) {
    if (master.use_quantized_ != use_quantized_ ||
        master.input_size_ != input_size_ ||
        master.hidden_size_ != hidden_size_ ||
        master.output_size_ != output_size_) {
        std::cerr << "[C++ SpikingNetwork] Error: share_weights_from requires matching "
                  << "quantization mode and dimensions." << std::endl;
        throw std::invalid_argument("share_weights_from: incompatible network configuration");
    }

    if (owns_weights_) {
        if (!use_quantized_) {
            delete[] w_hidden_f_;
            delete[] w_output_f_;
            delete[] b_hidden_f_;
            delete[] b_output_f_;
            w_hidden_f_ = nullptr;
            w_output_f_ = nullptr;
            b_hidden_f_ = nullptr;
            b_output_f_ = nullptr;
        } else {
            delete[] w_hidden_q_;
            delete[] w_output_q_;
            delete[] b_hidden_q_;
            delete[] b_output_q_;
            w_hidden_q_ = nullptr;
            w_output_q_ = nullptr;
            b_hidden_q_ = nullptr;
            b_output_q_ = nullptr;
        }
    }
    owns_weights_ = false;

    if (!use_quantized_) {
        w_hidden_f_ = master.w_hidden_f_;
        w_output_f_ = master.w_output_f_;
        b_hidden_f_ = master.b_hidden_f_;
        b_output_f_ = master.b_output_f_;
    } else {
        w_hidden_q_ = master.w_hidden_q_;
        w_output_q_ = master.w_output_q_;
        b_hidden_q_ = master.b_hidden_q_;
        b_output_q_ = master.b_output_q_;
    }
}

// --- Flat C Bindings ---

SpikingNetworkHandle create_spiking_network(int input_size, int hidden_size, int output_size,
                                            float threshold_f, float leak_decay_f,
                                            int threshold_q, int leak_shift,
                                            int timesteps, bool use_quantized, bool disable_blas) {
    return reinterpret_cast<SpikingNetworkHandle>(new SpikingNetwork(
        input_size, hidden_size, output_size,
        threshold_f, leak_decay_f, threshold_q, leak_shift,
        timesteps, use_quantized, disable_blas
    ));
}

void destroy_spiking_network(SpikingNetworkHandle handle) {
    delete reinterpret_cast<SpikingNetwork*>(handle);
}

bool spiking_network_load_weights(SpikingNetworkHandle handle, const char* folder_path) {
    if (!handle || !folder_path) return false;
    return reinterpret_cast<SpikingNetwork*>(handle)->load_weights(folder_path);
}

void spiking_network_init_synthetic_weights(SpikingNetworkHandle handle, uint32_t seed) {
    if (!handle) return;
    reinterpret_cast<SpikingNetwork*>(handle)->init_synthetic_weights(seed);
}

int spiking_network_forward(SpikingNetworkHandle handle, const int* active_input_indices, int num_active) {
    if (!handle) return -1;
    return reinterpret_cast<SpikingNetwork*>(handle)->forward(active_input_indices, num_active);
}

int spiking_network_forward_raw(SpikingNetworkHandle handle, const float* raw_image_pixels, float edge_threshold) {
    if (!handle) return -1;
    return reinterpret_cast<SpikingNetwork*>(handle)->forward_raw(raw_image_pixels, edge_threshold);
}

bool spiking_network_get_output_f(SpikingNetworkHandle handle, float* out_buffer, int buffer_len) {
    if (!handle || !out_buffer) return false;
    auto* net = reinterpret_cast<SpikingNetwork*>(handle);
    if (!net->output_potentials_f() || buffer_len < net->output_size()) return false;
    std::memcpy(out_buffer, net->output_potentials_f(),
                static_cast<size_t>(net->output_size()) * sizeof(float));
    return true;
}

bool spiking_network_get_output_q(SpikingNetworkHandle handle, int16_t* out_buffer, int buffer_len) {
    if (!handle || !out_buffer) return false;
    auto* net = reinterpret_cast<SpikingNetwork*>(handle);
    if (!net->output_potentials_q() || buffer_len < net->output_size()) return false;
    std::memcpy(out_buffer, net->output_potentials_q(),
                static_cast<size_t>(net->output_size()) * sizeof(int16_t));
    return true;
}
