import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
PRUNING_RATIOS = {0: 0.0, 5: 0.05, 10: 0.10, 20: 0.20}
SSIM_WINDOW_SIZE = 7


def _load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _box_mean_valid(values, window_size):
    integral = np.pad(
        values.cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0), (0, 0)),
    )
    window_sum = (
        integral[window_size:, window_size:]
        - integral[:-window_size, window_size:]
        - integral[window_size:, :-window_size]
        + integral[:-window_size, :-window_size]
    )
    return window_sum / (window_size**2)


def _compare_images(reference, prediction):
    if reference.shape != prediction.shape:
        raise ValueError(
            f"Image sizes do not match: {reference.shape} vs {prediction.shape}"
        )
    if reference.ndim != 3 or reference.shape[-1] != 3:
        raise ValueError("Expected RGB images with three channels")
    if min(reference.shape[:2]) < SSIM_WINDOW_SIZE:
        raise ValueError(
            f"Images must be at least {SSIM_WINDOW_SIZE}x{SSIM_WINDOW_SIZE} "
            "to calculate SSIM"
        )

    ref = reference.astype(np.float64)
    pred = prediction.astype(np.float64)
    mse = np.mean((ref - pred) ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10((255**2) / mse)

    mean_ref = _box_mean_valid(ref, SSIM_WINDOW_SIZE)
    mean_pred = _box_mean_valid(pred, SSIM_WINDOW_SIZE)
    covariance_norm = SSIM_WINDOW_SIZE**2 / (SSIM_WINDOW_SIZE**2 - 1)
    variance_ref = (
        _box_mean_valid(ref * ref, SSIM_WINDOW_SIZE) - mean_ref**2
    ) * covariance_norm
    variance_pred = (
        _box_mean_valid(pred * pred, SSIM_WINDOW_SIZE) - mean_pred**2
    ) * covariance_norm
    covariance = (
        _box_mean_valid(ref * pred, SSIM_WINDOW_SIZE) - mean_ref * mean_pred
    ) * covariance_norm

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ssim_map = (
        (2 * mean_ref * mean_pred + c1) * (2 * covariance + c2)
    ) / (
        (mean_ref**2 + mean_pred**2 + c1)
        * (variance_ref + variance_pred + c2)
    )
    ssim = float(ssim_map.mean())
    return float(psnr), float(ssim)


def run_pruning_benchmarks(
    osediff_dir,
    hr_dir=None,
    warmup=2,
    repeats=5,
    seed=42,
):
    osediff_dir = Path(osediff_dir).resolve()
    python = osediff_dir / "osediff-venv" / "bin" / "python"
    input_dir = osediff_dir / "preset/datasets/test_dataset/input"
    output_root = osediff_dir / "preset/datasets/test_dataset/output"
    model_path = osediff_dir / "preset/models/osediff.pkl"
    sd_path = osediff_dir / "snapshot/preset/models/sd21-base"
    ram_ft_path = osediff_dir / "preset/models/DAPE.pth"
    ram_path = osediff_dir / "snapshot/preset/models/ram_swin_large_14m.pth"
    runner_path = Path(__file__).with_name("benchmark_runner.py")
    required_paths = (
        python,
        input_dir,
        model_path,
        sd_path,
        ram_ft_path,
        ram_path,
        runner_path,
    )
    for required_path in required_paths:
        if not required_path.exists():
            raise FileNotFoundError(f"Required benchmark input is missing: {required_path}")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be at least one")

    input_files = sorted(input_dir.glob("*.png"))
    if not input_files:
        raise FileNotFoundError(f"No PNG inputs found in {input_dir}")
    if hr_dir is not None:
        hr_dir = Path(hr_dir).resolve()
        if not hr_dir.is_dir():
            raise NotADirectoryError(f"HR directory does not exist: {hr_dir}")

    results_dir = PROJECT_DIR / "results" / "pruning-metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    variant_metrics = []
    output_dirs = {}

    for percent, ratio in PRUNING_RATIOS.items():
        output_dir = output_root / f"output_pruned_{percent}"
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = results_dir / f"pruned_{percent}_metrics.json"
        metrics_path.unlink(missing_ok=True)
        quality_baseline_dir = output_dir if percent == 0 else output_dirs[0]
        command = [
            str(python),
            str(runner_path),
            "--ratio",
            str(ratio),
            "--metrics",
            str(metrics_path),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
            "--seed",
            str(seed),
            "--quality-input-dir",
            str(input_dir),
            "--quality-output-dir",
            str(output_dir),
            "--quality-baseline-dir",
            str(quality_baseline_dir),
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "--osediff_path",
            str(model_path),
            "--pretrained_model_name_or_path",
            str(sd_path),
            "--ram_ft_path",
            str(ram_ft_path),
            "--ram_path",
            str(ram_path),
            "--mixed_precision",
            "fp16",
            "--merge_and_unload_lora",
            "True",
            "--prune_ffn_ratio",
            str(ratio),
            "--prune_ffn_alignment",
            "32",
        ]
        if hr_dir is not None:
            command.extend(["--hr-dir", str(hr_dir)])
        start = time.perf_counter()
        subprocess.run(command, cwd=osediff_dir, check=True)
        elapsed_seconds = time.perf_counter() - start
        data = json.loads(metrics_path.read_text())
        actual_outputs = {path.name for path in output_dir.glob("*.png")}
        expected_outputs = {path.name for path in input_files}
        if actual_outputs != expected_outputs:
            raise RuntimeError(
                f"Unexpected output files for {percent}% pruning: "
                f"expected {sorted(expected_outputs)}, got {sorted(actual_outputs)}"
            )
        data["pruning_percent"] = percent
        data["process_wall_seconds"] = elapsed_seconds
        data["output_dir"] = str(output_dir)
        metrics_path.write_text(json.dumps(data, indent=2))
        variant_metrics.append(data)
        output_dirs[percent] = output_dir

    quality_rows = []
    baseline_dir = output_dirs[0]
    lpips_by_key = {
        (data["pruning_percent"], row["image"]): row
        for data in variant_metrics
        for row in data["quality"]
    }

    for input_file in input_files:
        baseline_image = _load_rgb(baseline_dir / input_file.name)
        hr_image = _load_rgb(hr_dir / input_file.name) if hr_dir else None
        for percent, output_dir in output_dirs.items():
            prediction = _load_rgb(output_dir / input_file.name)
            psnr, ssim = _compare_images(baseline_image, prediction)
            row = {
                "pruning_percent": percent,
                "image": input_file.name,
                "psnr_vs_baseline": psnr,
                "ssim_vs_baseline": ssim,
            }
            lpips_metrics = lpips_by_key[(percent, input_file.name)]
            row["lpips_vs_baseline"] = lpips_metrics["lpips_vs_baseline"]
            if hr_image is not None:
                hr_psnr, hr_ssim = _compare_images(hr_image, prediction)
                row["psnr_vs_hr"] = hr_psnr
                row["ssim_vs_hr"] = hr_ssim
                row["lpips_vs_hr"] = lpips_metrics["lpips_vs_hr"]
            quality_rows.append(row)

    quality = pd.DataFrame(quality_rows)
    quality.to_csv(results_dir / "quality_per_image.csv", index=False)
    quality_summary = quality.groupby("pruning_percent", as_index=False).mean(
        numeric_only=True
    )
    summary_rows = []
    for data in variant_metrics:
        image_metrics = data["images"]
        summary_rows.append(
            {
                "pruning_percent": data["pruning_percent"],
                "Pruning": f"{data['pruning_percent']}%",
                "Overall model size (MiB)": data["model_tensor_bytes"] / 2**20,
                "U-Net size (MiB)": data["unet_tensor_bytes"] / 2**20,
                "Peak allocated GPU memory (MiB)": max(
                    item["peak_allocated_bytes"] for item in image_metrics
                )
                / 2**20,
                "Peak reserved GPU memory (MiB)": max(
                    item["peak_reserved_bytes"] for item in image_metrics
                )
                / 2**20,
                "Inference latency (ms)": float(
                    np.median(
                        [item["median_latency_ms"] for item in image_metrics]
                    )
                ),
                "Execution time (s)": data["process_wall_seconds"],
            }
        )
    summary = pd.DataFrame(summary_rows)
    baseline = summary.loc[summary["pruning_percent"] == 0].iloc[0]
    reduction_columns = {
        "Overall model size (MiB)": "Model reduction (%)",
        "U-Net size (MiB)": "U-Net reduction (%)",
        "Peak allocated GPU memory (MiB)": "Allocated reduction (%)",
        "Peak reserved GPU memory (MiB)": "Reserved reduction (%)",
        "Inference latency (ms)": "Latency reduction (%)",
        "Execution time (s)": "Run time reduction (%)",
    }
    for metric, reduction in reduction_columns.items():
        baseline_value = baseline[metric]
        summary[reduction] = (
            (baseline_value - summary[metric]) / baseline_value * 100
        )
    summary = summary.merge(
        quality_summary,
        on="pruning_percent",
        how="left",
    )
    summary = summary.drop(columns=["pruning_percent"]).rename(
        columns={
            "Overall model size (MiB)": "Model MiB",
            "Model reduction (%)": "Model reduction %",
            "U-Net size (MiB)": "U-Net MiB",
            "U-Net reduction (%)": "U-Net reduction %",
            "Peak allocated GPU memory (MiB)": "Allocated MiB",
            "Allocated reduction (%)": "Allocated reduction %",
            "Peak reserved GPU memory (MiB)": "Reserved MiB",
            "Reserved reduction (%)": "Reserved reduction %",
            "Inference latency (ms)": "Latency ms",
            "Latency reduction (%)": "Latency reduction %",
            "Execution time (s)": "Run sec",
            "Run time reduction (%)": "Run reduction %",
            "psnr_vs_baseline": "PSNR vs baseline",
            "ssim_vs_baseline": "SSIM vs baseline",
            "lpips_vs_baseline": "LPIPS vs baseline",
            "psnr_vs_hr": "PSNR vs HR",
            "ssim_vs_hr": "SSIM vs HR",
            "lpips_vs_hr": "LPIPS vs HR",
        }
    )
    summary = summary.round(2)
    columns = [
        "Pruning",
        "Model MiB",
        "Model reduction %",
        "U-Net MiB",
        "U-Net reduction %",
        "Allocated MiB",
        "Allocated reduction %",
        "Reserved MiB",
        "Reserved reduction %",
        "Latency ms",
        "Latency reduction %",
        "Run sec",
        "Run reduction %",
        "PSNR vs baseline",
        "SSIM vs baseline",
        "LPIPS vs baseline",
    ]
    if "PSNR vs HR" in summary.columns:
        columns.extend(["PSNR vs HR", "SSIM vs HR", "LPIPS vs HR"])
    summary = summary[columns]
    summary.to_csv(results_dir / "summary.csv", index=False)
    with (results_dir / "benchmark_metrics.json").open("w") as metrics_file:
        json.dump(variant_metrics, metrics_file, indent=2)

    return summary, quality, results_dir
