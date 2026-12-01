"""Inference time of one 224 x 224 image on CPU (batch 1, eager, median of 30 runs after one warm-up run).

  python bench_cnn.py --threads 4
"""
import argparse
import time

import numpy as np
import torch

from train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    x = torch.randn(1, 3, 224, 224)
    for arch in ("resnet18", "mobilenet_v3_small"):
        m = build_model(arch, pretrained=False).eval()
        with torch.no_grad():
            m(x)
            ts = []
            for _ in range(a.n):
                t = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t) * 1e3)
        print(f"{arch}: median {np.median(ts):.1f} ms, p95 {np.percentile(ts, 95):.1f} ms")


if __name__ == "__main__":
    main()
