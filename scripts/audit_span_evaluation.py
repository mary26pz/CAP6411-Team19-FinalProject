"""Audit frozen identities, saved predictions, all metrics, and raw timings."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
import torch
from evaluation_metrics import quality_metrics, rgb_tensor
from validate_evaluation_metrics import reference_namespace

TEAM = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    root = TEAM/'results/realsr_pilot10'
    manifest = json.loads((TEAM/'manifests/realsr_pilot10.json').read_text())
    rows = json.loads((root/'per_image.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    env = json.loads((root/'environment.json').read_text())
    names = [f'{camera}_{n:03}_LR4.png' for camera in ('Canon','Nikon') for n in range(1,6)]
    assert [p['filename'] for p in manifest['pairs']] == names
    assert [r['filename'] for r in rows] == names
    assert summary['pairs'] == 10 and summary['timing_record_count'] == 300
    ref = reference_namespace()
    psnr = ref['PSNR'](test_y_channel=True, color_space='ycbcr')
    ssim = ref['SSIM'](test_y_channel=True, color_space='ycbcr')
    evidence = []
    for method in ('bicubic','span'):
        assert sorted(p.name for p in (root/method).glob('*.png')) == sorted(names)
    for pair,row in zip(manifest['pairs'],rows):
        t = row['span_forward_ms']
        assert len(t) == 30 and np.isfinite(t).all() and min(t)>0
        assert row['span_median_ms'] == float(np.median(t))
        assert row['raw_span_finite'] and row['raw_span_shape'] == [1,3,512,512]
        for kind in ('lr','hr'):
            p=TEAM.parent/'data/realsr_osediff'/pair[kind]['path']
            assert hashlib.sha256(p.read_bytes()).hexdigest() == pair[kind]['sha256']
        with Image.open(TEAM.parent/'data/realsr_osediff'/pair['hr']['path']) as im:
            hr=np.array(im)
        with Image.open(TEAM.parent/'data/realsr_osediff'/pair['lr']['path']) as im:
            bicubic=np.array(im.resize((512,512),Image.Resampling.BICUBIC))
        for method in ('bicubic','span'):
            p=root/method/pair['filename']
            with Image.open(p) as im:
                assert im.mode=='RGB' and im.format=='PNG' and im.size==(512,512)
                pixels=np.array(im)
            if method=='bicubic': assert np.array_equal(pixels,bicubic)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==row['methods'][method]['prediction_sha256']
            metrics=quality_metrics(pixels,hr)
            with torch.inference_mode():
                expected={'psnr_y_db':psnr(rgb_tensor(pixels),rgb_tensor(hr)).item(),
                          'ssim_y':ssim(rgb_tensor(pixels),rgb_tensor(hr)).item()}
            for key,value in expected.items():
                assert abs(metrics[key]-value)<1e-12
                assert row['methods'][method][key]==metrics[key]
            assert row['methods'][method]['lpips'] is None
        evidence.append({'filename':pair['filename'],'pair_identity_and_prediction_hashes_verified':True,
                         'both_metrics_match_pinned_reference':True,'bicubic_exact':True,
                         'timing_count':len(t),'span_median_ms':row['span_median_ms']})
    for method in ('bicubic','span'):
        for key in ('psnr_y_db','ssim_y'):
            assert summary['quality_mean'][method][key] == float(np.mean([r['methods'][method][key] for r in rows]))
    assert summary['span_median_of_image_medians_ms']==float(np.median([r['span_median_ms'] for r in rows]))
    assert hashlib.sha256((TEAM/'manifests/realsr_pilot10.json').read_bytes()).hexdigest()==env['manifest_sha256']
    assert hashlib.sha256((TEAM/'scripts/evaluate_span.py').read_bytes()).hexdigest()==env['evaluator_sha256']
    assert hashlib.sha256((TEAM/'scripts/evaluation_metrics.py').read_bytes()).hexdigest()==env['metrics_module_sha256']
    for path,key in ((env['checkpoint_path'],'checkpoint_sha256'),(env['architecture_path'],'architecture_sha256')):
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==env[key]
    audit={'passed':True,'pairs':10,'predictions':20,'timings':300,'images':evidence,
           'hardware':{'chip':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                       'unified_memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True))},
           'limitations':['LPIPS unavailable','Peak GPU memory unavailable','Ten-scene pilot only']}
    path=root/'audit.json'; assert not path.exists()
    path.write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__': main()
