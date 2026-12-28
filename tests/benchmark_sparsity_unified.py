import argparse
import ctypes
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


def load_library(lib_path=None):
    if lib_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        lib_name = "libneuron_unified.dylib" if os.uname().sysname == "Darwin" else "libneuron_unified.so"
        for candidate in (os.path.join(project_root, lib_name), os.path.join(".", lib_name)):
            if os.path.exists(candidate):
                lib_path = candidate
                break
    if not lib_path or not os.path.exists(lib_path):
        raise FileNotFoundError("Shared library not found. Run `make all` or pass --lib <path>.")

    lib = ctypes.CDLL(lib_path)
    lib.create_spiking_network.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_bool, ctypes.c_bool,
    ]
    lib.create_spiking_network.restype = ctypes.c_void_p
    lib.destroy_spiking_network.argtypes = [ctypes.c_void_p]
    lib.destroy_spiking_network.restype = None
    lib.spiking_network_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.spiking_network_load_weights.restype = ctypes.c_bool
    lib.spiking_network_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.spiking_network_forward.restype = ctypes.c_int
    return lib


class RetinalEdgeFilter(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x):
        x_pad = nn.functional.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = nn.functional.conv2d(x_pad, self.kx)
        gy = nn.functional.conv2d(x_pad, self.ky)
        return torch.sqrt(gx ** 2 + gy ** 2)


class SpikingNet(nn.Module):
    def __init__(self, input_size=1024, hidden_size=1024, output_size=100, threshold=1.0):
        super().__init__()
        self.fc_hidden = nn.Linear(input_size, hidden_size, bias=True)
        self.fc_output = nn.Linear(hidden_size, output_size, bias=True)
        self.threshold = threshold

    def forward(self, x):
        v_hidden = self.fc_hidden(x)
        s_hidden = (v_hidden - self.threshold >= 0.0).float()
        return self.fc_output(s_hidden)


def main():
    parser = argparse.ArgumentParser(description="Sparsity latency sweep for silicon-neuron.")
    parser.add_argument("--lib", default=None, help="Path to libneuron_unified.{dylib,so}")
    parser.add_argument("--data-dir", required=True, help="Directory containing trained weights and metadata.json")
    parser.add_argument("--dataset-dir", default="./data", help="Root directory for CIFAR-100 download/cache")
    parser.add_argument("--runs", type=int, default=5000, help="Timed iterations per threshold")
    args = parser.parse_args()

    from torchvision import datasets, transforms

    lib = load_library(args.lib)
    with open(os.path.join(args.data_dir, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    input_size = meta["input_size"]
    hidden_size = meta["hidden_size"]
    output_size = meta["output_size"]
    threshold_f = meta.get("hidden_threshold_f", 1.0)
    threshold_q = meta["hidden_threshold_q"]

    torch.set_num_threads(1)

    model = SpikingNet(input_size, hidden_size, output_size, threshold_f)
    w_hidden_np = np.fromfile(os.path.join(args.data_dir, "w_hidden.bin"), dtype=np.float32).reshape(input_size, hidden_size).T
    b_hidden_np = np.fromfile(os.path.join(args.data_dir, "b_hidden.bin"), dtype=np.float32)
    w_output_np = np.fromfile(os.path.join(args.data_dir, "w_output.bin"), dtype=np.float32).reshape(hidden_size, output_size).T
    b_output_np = np.fromfile(os.path.join(args.data_dir, "b_output.bin"), dtype=np.float32)
    model.load_state_dict({
        "fc_hidden.weight": torch.from_numpy(w_hidden_np),
        "fc_hidden.bias": torch.from_numpy(b_hidden_np),
        "fc_output.weight": torch.from_numpy(w_output_np),
        "fc_output.bias": torch.from_numpy(b_output_np),
    })
    model.eval()

    cpp_f = lib.create_spiking_network(input_size, hidden_size, output_size, threshold_f, 0.0, 0, 0, 1, False, False)
    cpp_q = lib.create_spiking_network(input_size, hidden_size, output_size, 0.0, 0.0, threshold_q, 0, 1, True, False)
    if not lib.spiking_network_load_weights(cpp_f, args.data_dir.encode("utf-8")):
        raise RuntimeError("Failed to load Float32 weights.")
    if not lib.spiking_network_load_weights(cpp_q, args.data_dir.encode("utf-8")):
        raise RuntimeError("Failed to load Quantized weights.")

    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    dataset = datasets.CIFAR100(root=args.dataset_dir, train=False, download=True, transform=transform)
    image, _ = dataset[0]

    retina = RetinalEdgeFilter()
    retina.eval()

    print("\nSparsity Latency Sweep")
    print("| Edge Threshold | Active Spikes | Active Density (%) | PyTorch (us) | Float32 C++ (us) | Quantized C++ (us) | Float32 Speedup | Quantized Speedup |")
    print("|----------------|---------------|--------------------|--------------|------------------|--------------------|-----------------|-------------------|")

    thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.90, 0.92, 0.95, 0.98]
    for th in thresholds:
        with torch.no_grad():
            edges = retina(image.unsqueeze(0))
            edges_np = edges.view(-1).numpy().astype(np.float32)

        active_indices = np.where(edges_np > th)[0].astype(np.int32)
        num_active = len(active_indices)
        active_density = (num_active / input_size) * 100.0
        active_indices_c = active_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        py_input = (edges > th).float().view(1, -1)

        with torch.no_grad():
            for _ in range(200):
                model(py_input)
            t0 = time.perf_counter()
            for _ in range(args.runs):
                model(py_input)
            py_lat = ((time.perf_counter() - t0) / args.runs) * 1e6

        for _ in range(200):
            lib.spiking_network_forward(cpp_f, active_indices_c, num_active)
        t0 = time.perf_counter()
        for _ in range(args.runs):
            lib.spiking_network_forward(cpp_f, active_indices_c, num_active)
        cpp_lat_f = ((time.perf_counter() - t0) / args.runs) * 1e6

        for _ in range(200):
            lib.spiking_network_forward(cpp_q, active_indices_c, num_active)
        t0 = time.perf_counter()
        for _ in range(args.runs):
            lib.spiking_network_forward(cpp_q, active_indices_c, num_active)
        cpp_lat_q = ((time.perf_counter() - t0) / args.runs) * 1e6

        print(
            f"| {th:.2f}           | {num_active:4d}          | {active_density:17.2f}% "
            f"| {py_lat:11.2f}  | {cpp_lat_f:15.2f}  | {cpp_lat_q:17.2f}  "
            f"| {py_lat / cpp_lat_f:14.2f}x | {py_lat / cpp_lat_q:16.2f}x |"
        )

    lib.destroy_spiking_network(cpp_f)
    lib.destroy_spiking_network(cpp_q)


if __name__ == "__main__":
    main()
