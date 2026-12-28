#ifndef SPIKING_NETWORK_UNIFIED_H
#define SPIKING_NETWORK_UNIFIED_H

#include <stdint.h>
#include <string>

class SpikingNetwork {
public:
    SpikingNetwork(int input_size, int hidden_size, int output_size,
                   float threshold_f, float leak_decay_f,
                   int threshold_q, int leak_shift,
                   int timesteps, bool use_quantized, bool disable_blas = false);
    ~SpikingNetwork();

    bool load_weights(const std::string& folder_path);
    void init_synthetic_weights(uint32_t seed = 42);
    int forward(const int* active_input_indices, int num_active);
    // Requires square input_size_ (w * w == input_size_).
    int forward_raw(const float* raw_image_pixels, float edge_threshold);
    // Throws std::invalid_argument if master mode or layer dimensions do not match.
    void share_weights_from(const SpikingNetwork& master);

    const float* output_potentials_f() const { return output_potentials_f_; }
    const int16_t* output_potentials_q() const { return output_potentials_q_; }
    int output_size() const { return output_size_; }

private:
    int input_size_;
    int hidden_size_;
    int output_size_;
    int timesteps_;
    bool use_quantized_;
    bool disable_blas_;
    bool owns_weights_;

    // --- Float32 SNN Parameters & Buffers ---
    float* w_hidden_f_;      // shape (input_size, hidden_size) row-major in active-index lookup
    float* w_output_f_;      // shape (hidden_size, output_size)
    float* b_hidden_f_;      // size: hidden_size
    float* b_output_f_;      // size: output_size
    float threshold_f_;

    float* hidden_potentials_f_;
    float* output_potentials_f_;
    float* inputs_dense_f_;
    float* hidden_dense_f_;
    int* hidden_spikes_f_;

    // --- Quantized SNN Parameters & Buffers ---
    int8_t* w_hidden_q_;     // shape (input_size, hidden_size)
    int8_t* w_output_q_;     // shape (hidden_size, output_size)
    int16_t* b_hidden_q_;    // size: hidden_size
    int16_t* b_output_q_;    // size: output_size
    int threshold_q_;
    int leak_shift_;

    int16_t* hidden_potentials_q_;
    int16_t* output_potentials_q_;
    int8_t* inputs_dense_q_;
    int8_t* hidden_dense_q_;
    int* hidden_spikes_q_;
};

// --- Flat C Bindings ---
#ifdef __cplusplus
extern "C" {
#endif

typedef void* SpikingNetworkHandle;

SpikingNetworkHandle create_spiking_network(int input_size, int hidden_size, int output_size,
                                            float threshold_f, float leak_decay_f,
                                            int threshold_q, int leak_shift,
                                            int timesteps, bool use_quantized, bool disable_blas);

void destroy_spiking_network(SpikingNetworkHandle handle);

bool spiking_network_load_weights(SpikingNetworkHandle handle, const char* folder_path);

void spiking_network_init_synthetic_weights(SpikingNetworkHandle handle, uint32_t seed);

int spiking_network_forward(SpikingNetworkHandle handle, const int* active_input_indices, int num_active);

int spiking_network_forward_raw(SpikingNetworkHandle handle, const float* raw_image_pixels, float edge_threshold);

bool spiking_network_get_output_f(SpikingNetworkHandle handle, float* out_buffer, int buffer_len);

bool spiking_network_get_output_q(SpikingNetworkHandle handle, int16_t* out_buffer, int buffer_len);

#ifdef __cplusplus
}
#endif

#endif // SPIKING_NETWORK_UNIFIED_H
