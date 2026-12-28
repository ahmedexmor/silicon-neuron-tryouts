import argparse
import ctypes
import json
import os
import tempfile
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
    lib.spiking_network_forward_raw.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_float]
    lib.spiking_network_forward_raw.restype = ctypes.c_int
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


def simulate_quantized_snn(inputs_dense, w_hidden_q, b_hidden_q, w_output_q, b_output_q, threshold_q):
    v_hidden = np.dot(inputs_dense.astype(np.int32), w_hidden_q.astype(np.int32).T) + b_hidden_q
    s_hidden = (v_hidden >= threshold_q).astype(np.int32)
    v_output = np.dot(s_hidden, w_output_q.astype(np.int32).T) + b_output_q
    return np.argmax(v_output, axis=1)


def _run_synthetic(lib, samples):
    input_size, hidden_size, output_size = 1024, 1024, 100
    threshold_f, threshold_q, edge_threshold = 1.0, 383, 0.2
    rng = np.random.default_rng(42)

    w_h_f = rng.uniform(-0.08, 0.08, (input_size, hidden_size)).astype(np.float32)
    b_h_f = rng.uniform(-0.05, 0.05, (hidden_size,)).astype(np.float32)
    w_o_f = rng.uniform(-0.08, 0.08, (hidden_size, output_size)).astype(np.float32)
    b_o_f = rng.uniform(-0.05, 0.05, (output_size,)).astype(np.float32)

    w_h_q = rng.integers(-16, 17, (input_size, hidden_size), dtype=np.int8)
    b_h_q = rng.integers(-10, 11, (hidden_size,), dtype=np.int16)
    w_o_q = rng.integers(-16, 17, (hidden_size, output_size), dtype=np.int8)
    b_o_q = rng.integers(-10, 11, (output_size,), dtype=np.int16)

    model = SpikingNet(input_size, hidden_size, output_size, threshold_f)
    model.load_state_dict({
        "fc_hidden.weight": torch.from_numpy(w_h_f.T.copy()),
        "fc_hidden.bias": torch.from_numpy(b_h_f.copy()),
        "fc_output.weight": torch.from_numpy(w_o_f.T.copy()),
        "fc_output.bias": torch.from_numpy(b_o_f.copy()),
    })
    model.eval()
    retina = RetinalEdgeFilter()
    retina.eval()

    with tempfile.TemporaryDirectory() as wdir:
        w_h_f.tofile(os.path.join(wdir, "w_hidden.bin"))
        b_h_f.tofile(os.path.join(wdir, "b_hidden.bin"))
        w_o_f.tofile(os.path.join(wdir, "w_output.bin"))
        b_o_f.tofile(os.path.join(wdir, "b_output.bin"))
        w_h_q.tofile(os.path.join(wdir, "w_hidden_q.bin"))
        b_h_q.tofile(os.path.join(wdir, "b_hidden_q.bin"))
        w_o_q.tofile(os.path.join(wdir, "w_output_q.bin"))
        b_o_q.tofile(os.path.join(wdir, "b_output_q.bin"))

        hf = lib.create_spiking_network(input_size, hidden_size, output_size, threshold_f, 0.0, 0, 0, 1, False, False)
        hq = lib.create_spiking_network(input_size, hidden_size, output_size, 0.0, 0.0, threshold_q, 0, 1, True, False)
        lib.spiking_network_load_weights(hf, wdir.encode("utf-8"))
        lib.spiking_network_load_weights(hq, wdir.encode("utf-8"))

        matches_f = 0
        matches_q = 0
        for _ in range(samples):
            img = rng.uniform(0.0, 1.0, (1, 1, 32, 32)).astype(np.float32)
            flat = img.reshape(-1)
            with torch.no_grad():
                spikes = (retina(torch.from_numpy(img)) > edge_threshold).float().view(1, -1)
                py_pred = int(model(spikes).argmax(dim=1).item())
            sim_pred = int(simulate_quantized_snn(spikes.numpy(), w_h_q.T, b_h_q, w_o_q.T, b_o_q, threshold_q)[0])
            cpp_f = lib.spiking_network_forward_raw(hf, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(edge_threshold))
            cpp_q = lib.spiking_network_forward_raw(hq, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(edge_threshold))
            if py_pred == cpp_f:
                matches_f += 1
            if sim_pred == cpp_q:
                matches_q += 1

        lib.destroy_spiking_network(hf)
        lib.destroy_spiking_network(hq)

    print(f"Synthetic parity ({samples} images):")
    print(f"  Float32 match   : {matches_f}/{samples} ({matches_f / samples * 100.0:.2f}%)")
    print(f"  Quantized match : {matches_q}/{samples} ({matches_q / samples * 100.0:.2f}%)")
    if matches_f != samples or matches_q != samples:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Validate silicon-neuron C++ library against PyTorch.")
    parser.add_argument("--lib", default=None, help="Path to libneuron_unified.{dylib,so}")
    parser.add_argument("--data-dir", default=None, help="Directory containing trained weights and metadata.json")
    parser.add_argument("--dataset-dir", default="./data", help="Root directory for CIFAR-100 download/cache")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic parity check with zero external datasets")
    parser.add_argument("--samples", type=int, default=64, help="Sample count for --synthetic mode")
    args = parser.parse_args()

    torch.set_num_threads(1)
    lib = load_library(args.lib)

    if args.synthetic or not args.data_dir:
        _run_synthetic(lib, args.samples)
        return

    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    weights_dir = args.data_dir
    with open(os.path.join(weights_dir, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    input_size = meta["input_size"]
    hidden_size = meta["hidden_size"]
    output_size = meta["output_size"]
    threshold_f = meta.get("hidden_threshold_f", 1.0)
    threshold_q = meta["hidden_threshold_q"]
    edge_threshold = meta["edge_threshold"]

    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    val_dataset = datasets.CIFAR100(root=args.dataset_dir, train=False, download=True, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    retina = RetinalEdgeFilter()
    retina.eval()

    model = SpikingNet(input_size, hidden_size, output_size, threshold_f)
    w_hidden_np = np.fromfile(os.path.join(weights_dir, "w_hidden.bin"), dtype=np.float32).reshape(input_size, hidden_size).T
    b_hidden_np = np.fromfile(os.path.join(weights_dir, "b_hidden.bin"), dtype=np.float32)
    w_output_np = np.fromfile(os.path.join(weights_dir, "w_output.bin"), dtype=np.float32).reshape(hidden_size, output_size).T
    b_output_np = np.fromfile(os.path.join(weights_dir, "b_output.bin"), dtype=np.float32)
    model.load_state_dict({
        "fc_hidden.weight": torch.from_numpy(w_hidden_np),
        "fc_hidden.bias": torch.from_numpy(b_hidden_np),
        "fc_output.weight": torch.from_numpy(w_output_np),
        "fc_output.bias": torch.from_numpy(b_output_np),
    })
    model.eval()

    w_hidden_q = np.fromfile(os.path.join(weights_dir, "w_hidden_q.bin"), dtype=np.int8).reshape(input_size, hidden_size).T
    b_hidden_q = np.fromfile(os.path.join(weights_dir, "b_hidden_q.bin"), dtype=np.int16)
    w_output_q = np.fromfile(os.path.join(weights_dir, "w_output_q.bin"), dtype=np.int8).reshape(hidden_size, output_size).T
    b_output_q = np.fromfile(os.path.join(weights_dir, "b_output_q.bin"), dtype=np.int16)

    cpp_f = lib.create_spiking_network(input_size, hidden_size, output_size, threshold_f, 0.0, 0, 0, 1, False, False)
    cpp_q = lib.create_spiking_network(input_size, hidden_size, output_size, 0.0, 0.0, threshold_q, 0, 1, True, False)
    if not lib.spiking_network_load_weights(cpp_f, weights_dir.encode("utf-8")):
        raise RuntimeError("Failed to load Float32 weights.")
    if not lib.spiking_network_load_weights(cpp_q, weights_dir.encode("utf-8")):
        raise RuntimeError("Failed to load Quantized weights.")

    py_ok = cpp_f_ok = parity_f = sim_ok = cpp_q_ok = parity_q = 0
    total = len(val_loader)
    t0 = time.time()
    for image, label in val_loader:
        with torch.no_grad():
            spikes = (retina(image) > edge_threshold).float()
            py_pred = model(spikes.view(1, -1)).argmax(dim=1).item()
        sim_pred = int(simulate_quantized_snn(spikes.view(1, -1).numpy(), w_hidden_q, b_hidden_q, w_output_q, b_output_q, threshold_q)[0])
        flat = image.view(-1).numpy()
        ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cf = lib.spiking_network_forward_raw(cpp_f, ptr, ctypes.c_float(edge_threshold))
        cq = lib.spiking_network_forward_raw(cpp_q, ptr, ctypes.c_float(edge_threshold))
        lbl = label.item()
        py_ok += (py_pred == lbl)
        cpp_f_ok += (cf == lbl)
        parity_f += (py_pred == cf)
        sim_ok += (sim_pred == lbl)
        cpp_q_ok += (cq == lbl)
        parity_q += (sim_pred == cq)

    elapsed = time.time() - t0
    print(f"Validated {total} images in {elapsed:.2f}s")
    print(f"Float32   | PyTorch: {py_ok/total*100:.2f}% | C++: {cpp_f_ok/total*100:.2f}% | Parity: {parity_f/total*100:.2f}%")
    print(f"Quantized | PySim:   {sim_ok/total*100:.2f}% | C++: {cpp_q_ok/total*100:.2f}% | Parity: {parity_q/total*100:.2f}%")

    lib.destroy_spiking_network(cpp_f)
    lib.destroy_spiking_network(cpp_q)


if __name__ == "__main__":
    main()
