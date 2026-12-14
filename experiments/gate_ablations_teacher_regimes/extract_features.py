"""Extract frozen DINO ViT-S/16 features for the whole CIFAR-10 dataset, once (CPU or GPU).

Part of the G3 (Trustworthy AI, NYCU 536904) re-run of the uncertainty-gated weak-to-strong
experiment. The student in every method is a small MLP head on top of these frozen features, so
the features do not depend on the seed, the split or the training method: extracting them once for
all 50,000 training images and all 10,000 test images lets every seed and every method reuse them.

Preprocessing is identical to the group pilot (`pilot/pilot.py`, Djamel, 16 Nov 2026):
  uint8 32x32 RGB -> float in [0, 1] -> bicubic upsampling to 224x224 -> ImageNet mean/std
  normalisation -> DINO ViT-S/16 (facebookresearch/dino, self-supervised on ImageNet-1k, no labels)
  -> 384-d CLS embedding.
One difference: the pilot ran on a GPU under fp16 autocast; this script runs in fp32 on CPU, so the
features differ from the pilot's at the level of fp16 rounding.

The work is split into chunks saved to disk as they finish, so an interrupted run resumes where it
stopped instead of starting again.

Usage (WSL, CPU PyTorch):
    python extract_features.py --cifar data --cache cache
Output:
    <cache>/dino_vits16_cifar10.npz with train_x (50000, 384), train_y, test_x (10000, 384), test_y
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def load_cifar(root, download=False):
    """Return (train_images, train_labels), (test_images, test_labels) as numpy arrays.

    torchvision reads the `cifar-10-batches-py` folder under `root`. By default nothing is downloaded,
    so the script never writes into an existing data folder; pass --download on a fresh machine
    (e.g. Colab) to fetch CIFAR-10 (~170 MB) first.
    """
    from torchvision.datasets import CIFAR10
    train = CIFAR10(root, train=True, download=download)
    test = CIFAR10(root, train=False, download=download)
    # .data is uint8 with shape (N, 32, 32, 3); .targets is a list of ints in 0..9
    return (train.data, np.array(train.targets)), (test.data, np.array(test.targets))


def load_dino():
    """DINO ViT-S/16 from torch.hub (cached in ~/.cache/torch/hub after the first call)."""
    return torch.hub.load("facebookresearch/dino:main", "dino_vits16",
                          trust_repo=True, skip_validation=True)


@torch.no_grad()
def features_of(model, images, batch, device):
    """384-d CLS features of a uint8 NHWC image array, computed in mini-batches (fp32)."""
    # ImageNet statistics used by DINO's own training transforms
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(images), batch):
        # NHWC uint8 -> NCHW float in [0, 1]
        x = torch.from_numpy(images[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
        # 32x32 -> 224x224, the resolution the ViT was trained at (same call as the pilot)
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        out.append(model((x - mean) / std).cpu())      # forward returns the CLS embedding
    return torch.cat(out).numpy().astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cifar", default="data",
                   help="folder that contains cifar-10-batches-py")
    p.add_argument("--cache", default="cache",
                   help="where the chunks and the final .npz are written")
    p.add_argument("--chunk", type=int, default=2500, help="images per saved chunk")
    p.add_argument("--batch", type=int, default=64, help="images per forward pass")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--limit", type=int, default=0, help="only the first N images (speed test)")
    p.add_argument("--download", action="store_true", help="download CIFAR-10 into --cifar first")
    args = p.parse_args()
    # a GPU (e.g. Colab) makes extraction take minutes instead of ~45 min on a laptop CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.threads:
        torch.set_num_threads(args.threads)
    final = os.path.join(args.cache, "dino_vits16_cifar10.npz")
    if os.path.exists(final) and not args.limit:
        print(f"already done: {final}")
        return
    parts = os.path.join(args.cache, "parts")
    os.makedirs(parts, exist_ok=True)

    (tr_img, tr_y), (te_img, te_y) = load_cifar(args.cifar, args.download)
    model = load_dino().to(device).eval()
    print(f"torch {torch.__version__}, device {device}, threads {torch.get_num_threads()}", flush=True)

    feats = {}
    for split, images in (("train", tr_img), ("test", te_img)):
        n = args.limit or len(images)
        chunks = []
        for start in range(0, n, args.chunk):
            path = os.path.join(parts, f"{split}_{start:05d}.npy")
            if os.path.exists(path) and not args.limit:  # resume: this chunk is already on disk
                chunks.append(np.load(path))
                continue
            t0 = time.time()
            f = features_of(model, images[start:min(start + args.chunk, n)], args.batch, device)
            if not args.limit:
                np.save(path, f)
            chunks.append(f)
            rate = len(f) / (time.time() - t0)
            print(f"{split} {start + len(f)}/{n}  {rate:.1f} img/s", flush=True)
        feats[split] = np.concatenate(chunks)
        if args.limit:
            print("speed test only, nothing saved")
            return

    np.savez(final, train_x=feats["train"], train_y=tr_y, test_x=feats["test"], test_y=te_y)
    print(f"saved {final}  train {feats['train'].shape}  test {feats['test'].shape}")


if __name__ == "__main__":
    main()
