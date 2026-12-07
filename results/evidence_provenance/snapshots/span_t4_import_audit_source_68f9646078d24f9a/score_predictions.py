"""Score arbitrary named PNG predictions using the frozen paired manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import platform
from importlib.metadata import distributions
import numpy as np
from PIL import Image
import torch
from evaluation_metrics import quality_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(manifest, data):
    pairs = manifest['pairs']
    assert len({p['filename'] for p in pairs}) == len(pairs)
    for pair in pairs:
        for key in ('lr', 'hr'):
            entry = pair[key]; path = data / entry['path']
            assert path.resolve().is_relative_to(data.resolve())
            assert path.name == pair['filename'] and digest(path) == entry['sha256'], str(path)
            with Image.open(path) as im:
                assert list(im.size) == entry['dimensions_wh'] and im.mode == 'RGB'
    return pairs


def read_rgb(path):
    with Image.open(path) as im:
        assert im.mode == 'RGB' and im.format == 'PNG', str(path)
        return np.array(im)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--prediction', action='append', required=True, help='label=/directory; repeatable')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--lpips-only', action='store_true')
    p.add_argument('--torch-cache', type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(a.manifest.read_text())
    pairs = verify_manifest(manifest, a.data)
    directories = dict(s.split('=', 1) for s in a.prediction)
    names = {pair['filename'] for pair in pairs}
    for directory in directories.values():
        assert {f.name for f in Path(directory).glob('*.png')} == names
    a.output.mkdir(parents=True, exist_ok=False)
    model = None
    metadata = {'sys_executable':sys.executable, 'python':sys.version, 'platform':platform.platform(),
                'argv':sys.argv, 'device':'cpu', 'packages':{d.metadata['Name']:d.version for d in distributions()},
                'manifest_sha256':digest(a.manifest), 'script_sha256':digest(Path(__file__)),
                'shared_metrics_sha256':digest(Path(__file__).with_name('evaluation_metrics.py'))}
    if a.lpips_only:
        import lpips
        assert a.torch_cache is not None, 'Explicit external weight cache required'
        torch.hub.set_dir(str(a.torch_cache))
        model = lpips.LPIPS(net='alex', version='0.1', pretrained=True,
                            pnet_rand=False, spatial=False, eval_mode=True).cpu().eval()
        weights = [Path(lpips.__file__).parent / 'weights/v0.1/alex.pth']
        weights += sorted((a.torch_cache / 'checkpoints').glob('alexnet-*.pth'))
        assert len(weights) >= 2, 'Pretrained trunk and calibration weights must be present'
        metadata['lpips_protocol'] = {'backbone':'pretrained AlexNet', 'version':'0.1',
            'pretrained':True, 'eval':True, 'spatial':False, 'dtype':'float32',
            'input':'RGB uint8 PNG -> float32 NCHW /255 *2 -1; normalize=False',
            'crop':0, 'resize':False, 'aggregation':'spatial=False learned channel weighting, spatial average at each feature layer, sum of layer distances; arithmetic mean across images',
            'equivalence':'Explicit LPIPS protocol; exact PyIQA equivalence not asserted',
            'weights_sha256':{str(w):digest(w) for w in weights}}
    rows = []
    identities = []
    for pair in pairs:
        hr = read_rgb(a.data / pair['hr']['path'])
        row = {'filename':pair['filename'], 'hr_sha256':pair['hr']['sha256'], 'methods':{}}
        if model is not None:
            ref = torch.from_numpy(hr.copy()).permute(2,0,1).unsqueeze(0).float() / 255 * 2 - 1
            with torch.inference_mode():
                identity = model(ref, ref, normalize=False).item()
            assert np.isfinite(identity) and abs(identity) < 1e-6
            identities.append(identity)
        for label, directory in directories.items():
            path = Path(directory) / pair['filename']; pred = read_rgb(path)
            assert pred.shape == hr.shape
            if model is not None:
                x = torch.from_numpy(pred.copy()).permute(2,0,1).unsqueeze(0).float() / 255 * 2 - 1
                with torch.inference_mode(): value = model(x, ref, normalize=False).item()
                assert np.isfinite(value) and value >= -1e-7
                metrics = {'lpips':value}
            else:
                metrics = quality_metrics(pred, hr)
            row['methods'][label] = {**metrics, 'prediction_sha256':digest(path)}
        rows.append(row)
    keys = ['lpips'] if model is not None else ['psnr_y_db','ssim_y']
    summary = {'pairs':len(rows), 'means':{label:{k:float(np.mean([r['methods'][label][k] for r in rows])) for k in keys} for label in directories}}
    if identities:
        metadata['identity_distances'] = identities
        metadata['identity_tolerance'] = 1e-6
    for name, data in [('per_image',rows),('summary',summary),('environment',metadata)]:
        (a.output / (name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
