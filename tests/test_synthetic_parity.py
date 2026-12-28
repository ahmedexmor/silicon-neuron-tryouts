import ctypes
import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _default_lib_path():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(tests_dir)
    lib_name = "libneuron_unified.dylib" if os.uname().sysname == "Darwin" else "libneuron_unified.so"
    for candidate in (os.path.join(repo_root, lib_name), os.path.join(".", lib_name)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"{lib_name} not found. Run `make all` first.")


def _load_library(lib_path=None):
    lib = ctypes.CDLL(lib_path or _default_lib_path())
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
    lib.spiking_network_get_output_f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.spiking_network_get_output_f.restype = ctypes.c_bool
    lib.spiking_network_get_output_q.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int]
    lib.spiking_network_get_output_q.restype = ctypes.c_bool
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
    def __init__(self, input_size, hidden_size, output_size, threshold):
        super().__init__()
        self.fc_hidden = nn.Linear(input_size, hidden_size, bias=True)
        self.fc_output = nn.Linear(hidden_size, output_size, bias=True)
        self.threshold = threshold

    def forward(self, x):
        v_hidden = self.fc_hidden(x)
        s_hidden = (v_hidden - self.threshold >= 0.0).float()
        return self.fc_output(s_hidden)


class TestSyntheticParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.lib = _load_library()
        cls.input_size = 256  # 16x16 for forward_raw
        cls.hidden_size = 128
        cls.output_size = 100
        cls.threshold_f = 0.5
        cls.threshold_q = 64

        rng = np.random.default_rng(2026)
        cls.w_hidden_f = rng.uniform(-0.1, 0.1, size=(cls.input_size, cls.hidden_size)).astype(np.float32)
        cls.b_hidden_f = rng.uniform(-0.05, 0.05, size=(cls.hidden_size,)).astype(np.float32)
        cls.w_output_f = rng.uniform(-0.1, 0.1, size=(cls.hidden_size, cls.output_size)).astype(np.float32)
        cls.b_output_f = rng.uniform(-0.05, 0.05, size=(cls.output_size,)).astype(np.float32)

        cls.w_hidden_q = rng.integers(-12, 13, size=(cls.input_size, cls.hidden_size), dtype=np.int8)
        cls.b_hidden_q = rng.integers(-16, 17, size=(cls.hidden_size,), dtype=np.int16)
        cls.w_output_q = rng.integers(-12, 13, size=(cls.hidden_size, cls.output_size), dtype=np.int8)
        cls.b_output_q = rng.integers(-16, 17, size=(cls.output_size,), dtype=np.int16)

        cls.tmpdir = tempfile.TemporaryDirectory()
        wdir = cls.tmpdir.name
        cls.w_hidden_f.tofile(os.path.join(wdir, "w_hidden.bin"))
        cls.b_hidden_f.tofile(os.path.join(wdir, "b_hidden.bin"))
        cls.w_output_f.tofile(os.path.join(wdir, "w_output.bin"))
        cls.b_output_f.tofile(os.path.join(wdir, "b_output.bin"))
        cls.w_hidden_q.tofile(os.path.join(wdir, "w_hidden_q.bin"))
        cls.b_hidden_q.tofile(os.path.join(wdir, "b_hidden_q.bin"))
        cls.w_output_q.tofile(os.path.join(wdir, "w_output_q.bin"))
        cls.b_output_q.tofile(os.path.join(wdir, "b_output_q.bin"))

        cls.model = SpikingNet(cls.input_size, cls.hidden_size, cls.output_size, cls.threshold_f)
        cls.model.load_state_dict({
            "fc_hidden.weight": torch.from_numpy(cls.w_hidden_f.T.copy()),
            "fc_hidden.bias": torch.from_numpy(cls.b_hidden_f.copy()),
            "fc_output.weight": torch.from_numpy(cls.w_output_f.T.copy()),
            "fc_output.bias": torch.from_numpy(cls.b_output_f.copy()),
        })
        cls.model.eval()
        cls.retina = RetinalEdgeFilter()
        cls.retina.eval()

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _run_float32_case(self, active_indices, disable_blas=False):
        handle = self.lib.create_spiking_network(
            self.input_size, self.hidden_size, self.output_size,
            self.threshold_f, 0.0, 0, 0, 1, False, disable_blas,
        )
        try:
            self.assertTrue(self.lib.spiking_network_load_weights(handle, self.tmpdir.name.encode("utf-8")))
            idx_arr = np.asarray(active_indices, dtype=np.int32)
            pred_cpp = self.lib.spiking_network_forward(
                handle,
                idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                len(idx_arr),
            )
            out_cpp = np.empty(self.output_size, dtype=np.float32)
            self.assertTrue(
                self.lib.spiking_network_get_output_f(
                    handle,
                    out_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.output_size,
                )
            )
        finally:
            self.lib.destroy_spiking_network(handle)

        x = torch.zeros(1, self.input_size, dtype=torch.float32)
        if len(idx_arr) > 0:
            x[0, idx_arr] = 1.0
        with torch.no_grad():
            out_torch = self.model(x).squeeze(0)
        out_cpp_t = torch.from_numpy(out_cpp)
        max_abs_diff = float((out_cpp_t - out_torch).abs().max().item())
        return pred_cpp, int(out_torch.argmax().item()), max_abs_diff, out_cpp_t, out_torch

    def test_float32_sparse_and_dense_parity(self):
        rng = np.random.default_rng(7)
        cases = [
            ("sparse_5pct", np.sort(rng.choice(self.input_size, size=12, replace=False)), False),
            ("dense_40pct_blas", np.sort(rng.choice(self.input_size, size=102, replace=False)), False),
            ("dense_40pct_noblas", np.sort(rng.choice(self.input_size, size=102, replace=False)), True),
        ]
        worst_diff = 0.0
        for name, active, disable_blas in cases:
            pred_cpp, pred_torch, diff, out_cpp_t, out_torch = self._run_float32_case(active, disable_blas)
            worst_diff = max(worst_diff, diff)
            self.assertTrue(
                torch.allclose(out_cpp_t, out_torch, rtol=1e-4, atol=1e-5),
                f"{name}: max_abs_diff={diff:.3e}",
            )
            self.assertEqual(pred_cpp, pred_torch, f"{name}: argmax mismatch")
        print(f"[parity] Float32 torch.allclose PASSED | max_abs_diff={worst_diff:.3e}")

    def test_quantized_sparse_and_dense_parity(self):
        rng = np.random.default_rng(13)
        handle = self.lib.create_spiking_network(
            self.input_size, self.hidden_size, self.output_size,
            0.0, 0.0, self.threshold_q, 0, 1, True, False,
        )
        try:
            self.assertTrue(self.lib.spiking_network_load_weights(handle, self.tmpdir.name.encode("utf-8")))
            worst_diff = 0
            for num_active in (12, 102):
                active = np.sort(rng.choice(self.input_size, size=num_active, replace=False)).astype(np.int32)
                pred_cpp = self.lib.spiking_network_forward(
                    handle,
                    active.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(active),
                )
                out_cpp = np.empty(self.output_size, dtype=np.int16)
                self.assertTrue(
                    self.lib.spiking_network_get_output_q(
                        handle,
                        out_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        self.output_size,
                    )
                )
                x_dense = np.zeros(self.input_size, dtype=np.int32)
                x_dense[active] = 1
                v_h = x_dense @ self.w_hidden_q.astype(np.int32) + self.b_hidden_q.astype(np.int32)
                s_h = (v_h >= self.threshold_q).astype(np.int32)
                v_o = s_h @ self.w_output_q.astype(np.int32) + self.b_output_q.astype(np.int32)
                diff = int(np.max(np.abs(out_cpp.astype(np.int32) - v_o)))
                worst_diff = max(worst_diff, diff)
                self.assertEqual(diff, 0)
                self.assertEqual(pred_cpp, int(np.argmax(v_o)))
        finally:
            self.lib.destroy_spiking_network(handle)
        print(f"[parity] Quantized INT8/INT16 PASSED | max_abs_diff={worst_diff}")

    def test_forward_raw_sobel_parity(self):
        rng = np.random.default_rng(99)
        img = rng.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32)
        edge_threshold = 0.25

        with torch.no_grad():
            edges = self.retina(torch.from_numpy(img).view(1, 1, 16, 16))
            spikes = (edges > edge_threshold).float().view(1, -1)
            out_torch = self.model(spikes).squeeze(0)

        handle = self.lib.create_spiking_network(
            self.input_size, self.hidden_size, self.output_size,
            self.threshold_f, 0.0, 0, 0, 1, False, False,
        )
        try:
            self.assertTrue(self.lib.spiking_network_load_weights(handle, self.tmpdir.name.encode("utf-8")))
            flat = img.reshape(-1)
            pred_cpp = self.lib.spiking_network_forward_raw(
                handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_float(edge_threshold),
            )
            out_cpp = np.empty(self.output_size, dtype=np.float32)
            self.assertTrue(
                self.lib.spiking_network_get_output_f(
                    handle,
                    out_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.output_size,
                )
            )
        finally:
            self.lib.destroy_spiking_network(handle)

        diff = float((torch.from_numpy(out_cpp) - out_torch).abs().max().item())
        self.assertTrue(torch.allclose(torch.from_numpy(out_cpp), out_torch, rtol=1e-4, atol=1e-5))
        self.assertEqual(pred_cpp, int(out_torch.argmax().item()))
        print(f"[parity] forward_raw Sobel PASSED | max_abs_diff={diff:.3e}")

    def test_citation_cff_valid(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cff_path = os.path.join(repo_root, "CITATION.cff")
        self.assertTrue(os.path.exists(cff_path), "CITATION.cff missing")
        if yaml is None:
            self.skipTest("PyYAML not installed")
        with open(cff_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data.get("cff-version"), "1.2.0")
        self.assertEqual(data.get("license"), "Apache-2.0")
        self.assertEqual(data.get("type"), "software")
        self.assertNotIn("doi", data)
        authors = data.get("authors", [])
        self.assertGreaterEqual(len(authors), 1)
        self.assertEqual(authors[0].get("orcid"), "https://orcid.org/0009-0006-0365-4589")
        self.assertEqual(
            data.get("repository-code"),
            "https://github.com/ahmedexmor/silicon-neuron-tryouts",
        )


if __name__ == "__main__":
    unittest.main()
