import argparse
import json
import random
import runpy
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
import updated_osediff as model_module


def tensor_bytes(module):
    seen = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) not in seen:
            seen.add(id(tensor))
            total += tensor.numel() * tensor.element_size()
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio", type=float, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args, inference_args = parser.parse_known_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pruning GPU benchmarks")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be at least one")

    def seed_all():
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    metrics = {
        "pruning_ratio": args.ratio,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "seed": args.seed,
        "images": [],
    }
    original_model = model_module.OSEDiff_test

    class BenchModel(original_model):
        def __init__(self, model_args):
            seed_all()
            super().__init__(model_args)
            self.eval()
            metrics["model_tensor_bytes"] = tensor_bytes(self)
            metrics["unet_tensor_bytes"] = tensor_bytes(self.unet)

        @torch.no_grad()
        def forward(self, lq, prompt):
            for _ in range(args.warmup):
                seed_all()
                warmup_result = super().forward(lq, prompt)
                del warmup_result

            torch.cuda.synchronize()
            latencies_ms = []
            peak_allocated_bytes = []
            peak_reserved_bytes = []
            result = None
            for index in range(args.repeats):
                seed_all()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = super().forward(lq, prompt)
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - start) * 1000)
                peak_allocated_bytes.append(torch.cuda.max_memory_allocated())
                peak_reserved_bytes.append(torch.cuda.max_memory_reserved())
                if not torch.isfinite(result).all():
                    raise RuntimeError("Inference produced non-finite output values")
                if index < args.repeats - 1:
                    del result

            metrics["images"].append(
                {
                    "input_shape": list(lq.shape),
                    "prompt": prompt,
                    "latency_ms": latencies_ms,
                    "median_latency_ms": statistics.median(latencies_ms),
                    "peak_allocated_bytes": max(peak_allocated_bytes),
                    "peak_reserved_bytes": max(peak_reserved_bytes),
                }
            )
            return result

    model_module.OSEDiff_test = BenchModel
    seed_all()
    sys.argv = ["updated_test_osediff.py", *inference_args]
    runpy.run_path(
        str(PROJECT_DIR / "updated_test_osediff.py"),
        run_name="__main__",
    )
    if not metrics["images"]:
        raise RuntimeError("The benchmark did not process any images")
    args.metrics.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
