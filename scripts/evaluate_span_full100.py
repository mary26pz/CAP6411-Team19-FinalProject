#!/usr/bin/env python3
"""Paired full100 evaluation; requires explicit MPS, never falls back to CPU."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from evaluation_metrics import quality_metrics

TEAM = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def footprint(model):
    # Logical tensor bytes: deduplicate tensor objects, not storage capacities.
    # Registered parameters and buffers only; includes non-trainable eval_conv.
    params = list(model.parameters())
    buffers = list(model.buffers())
    unique = {id(t): t for t in params + buffers}
    return {
        'parameter_count': sum(t.numel() for t in params),
        'parameter_bytes': sum(t.numel() * t.element_size() for t in params),
        'buffer_bytes': sum(t.numel() * t.element_size() for t in buffers),
        'unique_parameter_buffer_logical_bytes': sum(t.numel() * t.element_size() for t in unique.values()),
        'unique_parameter_tensors': len(params), 'unique_buffer_tensors': len(buffers),
        'definition': 'Unique registered parameter/buffer tensor objects, numel * element_size. Excludes activations, allocator overhead and unregistered attributes (mean and fusion aliases). Not peak GPU memory.',
        'peak_gpu_memory_bytes': None,
    }


def read_rgb(path):
    with Image.open(path) as im:
        assert im.mode == 'RGB', (path, im.mode)
        return np.array(im)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, choices=['mps'])
    parser.add_argument('--project', type=Path, default=TEAM.parent)
    parser.add_argument('--data', type=Path, default=TEAM.parent / 'data/realsr_osediff')
    parser.add_argument('--manifest', type=Path, default=TEAM / 'manifests/realsr_full100.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=[100], default=100)
    args = parser.parse_args()
    assert git(TEAM, 'branch', '--show-current') == 'aisha/evaluation'
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable. Run outside sandbox; no CPU fallback permitted.')
    torch.set_num_threads(1)  # CPU metrics; recorded and outside forward timing.
    args.output = args.output.resolve()
    assert args.output.is_relative_to(TEAM), 'All outputs must remain inside TEAM'
    args.output.mkdir(parents=True, exist_ok=False)  # Never overwrite an existing run.
    manifest = json.loads(args.manifest.read_text())
    assert len(manifest['pairs']) == 100
    pairs = manifest['pairs']
    assert len({p['filename'] for p in pairs}) == 100
    # Check every selected pair's identity before loading the network.
    for pair in pairs:
        for kind in ('lr', 'hr'):
            entry = pair[kind]; path = args.data / entry['path']
            assert path.name == pair['filename']
            assert sha256(path) == entry['sha256'], str(path)
            with Image.open(path) as im:
                assert list(im.size) == entry['dimensions_wh'] and im.mode == entry['mode']
        assert pair['hr']['dimensions_wh'] == [4*v for v in pair['lr']['dimensions_wh']]
    architecture = args.project / 'SPAN/basicsr/archs/span_arch.py'
    checkpoint = args.project / 'span_unzipped/spanx4_ch48.pth'
    source = architecture.read_text()
    assert source.count('from basicsr.utils.registry import ARCH_REGISTRY') == 1
    assert source.count('@ARCH_REGISTRY.register()') == 1
    source = source.replace('from basicsr.utils.registry import ARCH_REGISTRY', '').replace('@ARCH_REGISTRY.register()', '')
    namespace = {'__name__': 'span_inference'}
    exec(compile(source, str(architecture), 'exec'), namespace)
    model = namespace['SPAN'](num_in_ch=3, num_out_ch=3, feature_channels=48,
                              upscale=4, img_range=255.0,
                              rgb_mean=(0.4488, 0.4371, 0.4040))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    loaded = model.load_state_dict(state['params_ema'], strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    model.eval().to(device=args.device, dtype=torch.float32)
    metadata = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'command_argv': [sys.executable] + sys.argv,
        'cwd': str(Path.cwd()), 'sys_executable': sys.executable,
        'python': sys.version, 'machine': platform.machine(), 'platform': platform.platform(),
        'macos': platform.mac_ver()[0], 'device': args.device, 'mps_available': True,
        'torch_version': torch.__version__, 'torch_file': torch.__file__,
        'numpy_version': np.__version__, 'pillow_version': pillow_version,
        'packages': {d.metadata['Name']: d.version for d in distributions()},
        'cpu_metric_threads': torch.get_num_threads(),
        'architecture_commit': git(args.project / 'SPAN', 'rev-parse', 'HEAD'),
        'architecture_git_status': git(args.project / 'SPAN', 'status', '--porcelain'),
        'architecture_path': str(architecture), 'architecture_sha256': sha256(architecture),
        'architecture_adaptation': 'Only registry import/decorator removed in memory; forward and repeated weight fusion unchanged.',
        'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_file_bytes': checkpoint.stat().st_size,
        'checkpoint_container': 'params_ema', 'strict_load': True,
        'configuration': {'feature_channels':48, 'upscale':4, 'img_range':255.0,
                          'rgb_mean':[0.4488,0.4371,0.4040], 'batch':1, 'dtype':'float32'},
        'manifest_sha256': sha256(args.manifest), 'dataset_source_commit': manifest['dataset_source_commit'],
        'evaluator_sha256': sha256(Path(__file__)),
        'metrics_module_sha256': sha256(Path(__file__).with_name('evaluation_metrics.py')),
        'metric_protocol': 'docs/evaluation_protocol.md; both methods measured from reloaded RGB uint8 PNGs',
        'lpips': {'available':False, 'value':None,
                  'reason':'Calculated separately in .venv-metrics from these saved PNGs; see sibling LPIPS results.'},
        'timing': {'warmups_per_image':5, 'measured_forwards_per_image':30,
                   'synchronize_before_after_each_forward':True,
                   'scope':'FP32 batch-1 inference_mode forward including existing repeated fusion; excludes loading, preprocessing, transfer, metrics and PNG saving.'},
        'footprint': footprint(model),
    }
    write_json(args.output / 'environment.json', metadata)
    rows = []
    for method in ('bicubic', 'span'):
        (args.output / method).mkdir()
    for pair_index, pair in enumerate(pairs, 1):
        name = pair['filename']
        print(f'Processing {pair_index}/100: {name}', flush=True)
        lr, hr = read_rgb(args.data / pair['lr']['path']), read_rgb(args.data / pair['hr']['path'])
        bicubic = np.array(Image.fromarray(lr).resize((hr.shape[1], hr.shape[0]), Image.Resampling.BICUBIC))
        Image.fromarray(bicubic).save(args.output / 'bicubic' / name)
        # Transfers completed before timed forwards.
        x = torch.from_numpy(lr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(args.device)
        with torch.inference_mode():
            output = model(x)
            torch.mps.synchronize()
            raw = output.cpu().numpy()
            assert raw.shape == (1, 3, hr.shape[0], hr.shape[1])
            assert np.isfinite(raw).all()
            pixels = np.rint(np.clip(raw[0].transpose(1,2,0), 0, 1) * 255).astype(np.uint8)
            Image.fromarray(pixels).save(args.output / 'span' / name)
            for _ in range(5):
                torch.mps.synchronize(); model(x); torch.mps.synchronize()
            timings = []
            for _ in range(30):
                torch.mps.synchronize()
                start = time.perf_counter()
                model(x)
                torch.mps.synchronize()
                timings.append((time.perf_counter() - start) * 1000)
        row = {'filename':name, 'scene_id':pair['scene_id'], 'pair_verified':True,
               'lr_sha256':pair['lr']['sha256'], 'hr_sha256':pair['hr']['sha256'],
               'raw_span_shape':list(raw.shape), 'raw_span_finite':True,
               'raw_span_min':float(raw.min()), 'raw_span_max':float(raw.max()),
               'span_forward_ms':timings, 'span_median_ms':float(np.median(timings)), 'methods':{}}
        for method in ('bicubic', 'span'):
            path = args.output / method / name
            saved = read_rgb(path)
            assert saved.shape == hr.shape
            if method == 'bicubic':
                assert np.array_equal(saved, bicubic)
            else:
                assert np.array_equal(saved, pixels)
            row['methods'][method] = {**quality_metrics(saved, hr), 'prediction_sha256':sha256(path)}
        rows.append(row)
        # Durable per-image evidence if later processing fails.
        write_json(args.output / 'per_image.json', rows)
        print(name, row['methods'], 'median_ms', row['span_median_ms'], flush=True)
    means = {method:{key:float(np.mean([r['methods'][method][key] for r in rows]))
                     for key in ('psnr_y_db','ssim_y')} for method in ('bicubic','span')}
    for method in means:
        means[method]['lpips'] = None
    summary = {'pairs':len(rows), 'quality_mean':means,
               'span_median_of_image_medians_ms':float(np.median([r['span_median_ms'] for r in rows])),
               'footprint':footprint(model), 'checkpoint_file_bytes':checkpoint.stat().st_size,
               'all_outputs_verified':True, 'timing_record_count':sum(len(r['span_forward_ms']) for r in rows)}
    assert all(len(r['span_forward_ms']) == 30 and all(np.isfinite(t) and t>0 for t in r['span_forward_ms']) for r in rows)
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
