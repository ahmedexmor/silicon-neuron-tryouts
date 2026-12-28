import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Export CIFAR-100 validation split to flat binary format.")
    parser.add_argument("--data-dir", default="./data", help="Directory where torchvision downloads CIFAR-100")
    parser.add_argument("--out-dir", default="./data", help="Output directory for cifar100_val.bin")
    args = parser.parse_args()

    from torchvision import datasets, transforms

    os.makedirs(args.out_dir, exist_ok=True)
    output_bin = os.path.join(args.out_dir, "cifar100_val.bin")

    print(f"Loading CIFAR-100 validation set from {args.data_dir}...")
    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    val_dataset = datasets.CIFAR100(root=args.data_dir, train=False, download=True, transform=transform)

    num_images = len(val_dataset)
    image_dim = 1024  # 32x32
    images_np = np.zeros((num_images, image_dim), dtype=np.float32)
    labels_np = np.zeros(num_images, dtype=np.int32)

    for idx in range(num_images):
        img, label = val_dataset[idx]
        images_np[idx] = img.view(-1).numpy()
        labels_np[idx] = int(label)

    with open(output_bin, "wb") as f:
        f.write(images_np.tobytes())
        f.write(labels_np.tobytes())

    size_mb = os.path.getsize(output_bin) / (1024 * 1024)
    print(f"Wrote {output_bin} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
