# External Datasets

No raw datasets or trained model weight binaries are distributed in this repository.

## Synthetic Mode (No Datasets Required)

The native binaries and parity tests run out of the box using deterministic synthetic weights and inputs:

```bash
./benchmark_native --synthetic
./validate_native --synthetic
python3 -m unittest discover -s tests -v
```

## Optional External Datasets

To evaluate with real image datasets, download them externally via `torchvision` into a local directory (for example `./data`):

- **FashionMNIST** (`28x28` grayscale, 10 classes): `torchvision.datasets.FashionMNIST(root="./data", train=False, download=True)`
- **CIFAR-10** (`32x32` RGB -> grayscale edge maps, 10 classes): `torchvision.datasets.CIFAR10(root="./data", train=False, download=True)`
- **CIFAR-100** (`32x32` RGB -> grayscale edge maps, 100 classes): `torchvision.datasets.CIFAR100(root="./data", train=False, download=True)`

### Exporting CIFAR-100 Validation Binary

Use the helper script in `tests/export_cifar100.py`:

```bash
python3 tests/export_cifar100.py --data-dir ./data --out-dir ./data
```

This writes `cifar100_val.bin` (10,000 `32x32` float32 grayscale images followed by 10,000 `int32` labels).

### Expected Weight Directory Layout

When passing `--data-dir <weights_dir>` to `benchmark_native`, `validate_native`, or `tests/validate_unified.py`, the directory should contain:

- `w_hidden.bin` (`float32`, shape `input_size x hidden_size`)
- `b_hidden.bin` (`float32`, length `hidden_size`)
- `w_output.bin` (`float32`, shape `hidden_size x output_size`)
- `b_output.bin` (`float32`, length `output_size`)
- `w_hidden_q.bin` (`int8`, shape `input_size x hidden_size`)
- `b_hidden_q.bin` (`int16`, length `hidden_size`)
- `w_output_q.bin` (`int8`, shape `hidden_size x output_size`)
- `b_output_q.bin` (`int16`, length `output_size`)
- `metadata.json` (required by Python validation/benchmark scripts)
