"""DINO ViT-S/16 features of CIFAR-10-C corruptions (Hendrycks & Dietterich, ICLR 2019), for the shift evaluation.

G3 final project, Trustworthy AI (NYCU 536904). Each CIFAR-10-C file `<corruption>.npy` holds the 10,000
CIFAR-10 test images at severities 1..5 stacked in order (50,000 x 32 x 32 x 3, uint8); `labels.npy` repeats the
test labels five times. Preprocessing is exactly that of extract_features.py (bicubic 224, ImageNet
normalisation, fp32), so clean and corrupted features are directly comparable.

Usage: python extract_c10c.py --c10c data/CIFAR-10-C --cache cache
Output: <cache>/dino_vits16_cifar10c.npz with one (50000, 384) array per corruption.
"""
import argparse
import os
import time

import numpy as np
import torch

from extract_features import features_of, load_dino

CORRUPTIONS = ["gaussian_noise", "defocus_blur", "contrast", "jpeg_compression"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--c10c", default="data/CIFAR-10-C")
    p.add_argument("--cache", default="cache")
    p.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.cache, exist_ok=True)
    model = load_dino().to(device).eval()
    out = {}
    for c in args.corruptions:
        t0 = time.time()
        images = np.load(os.path.join(args.c10c, f"{c}.npy"))       # (50000, 32, 32, 3) uint8
        out[c] = features_of(model, images, args.batch, device)
        print(f"{c}: {out[c].shape} in {time.time() - t0:.0f} s", flush=True)
    np.savez(os.path.join(args.cache, "dino_vits16_cifar10c.npz"), **out)
    print("saved", os.path.join(args.cache, "dino_vits16_cifar10c.npz"))


if __name__ == "__main__":
    main()
