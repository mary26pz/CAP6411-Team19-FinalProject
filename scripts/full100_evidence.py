"""Read-only validation shared by import audits and resumable pruning runs."""
import hashlib,json,math,statistics
from pathlib import Path
from PIL import Image
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def inventory(root):
    root=Path(root)
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def write_new(path,data):
    with Path(path).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def dataset_check(manifest,data,exact=False):
    m=load(manifest);data=Path(data)
    assert len(m['pairs'])==100 and len({p['filename'] for p in m['pairs']})==100
    for pair in m['pairs']:
        for key in ('lr','hr'):
            info=pair[key];p=data/info['path']
            assert p.resolve().is_relative_to(data.resolve()) and p.name==pair['filename']
            assert sha(p)==info['sha256']
            with Image.open(p) as im:
                assert im.mode=='RGB' and list(im.size)==info['dimensions_wh']
                assert im.size==((128,128) if key=='lr' else (512,512));im.verify()
    if exact:
        for folder in ('test_LR','test_HR'):
            assert {p.name for p in (data/folder).glob('*.png')}=={p['filename'] for p in m['pairs']}
    return m

def validate_variant(out,metrics,names,prompts,source,runner=None,allow_legacy=False):
    out,metrics,source=Path(out),Path(metrics),Path(source)
    d=load(metrics)
    assert d['seed']==42 and d['warmup']==2 and d['repeats']==5 and d['precision']=='fp16' and d['merge_lora'] is True
    assert d['gpu']=='Tesla T4' and d['torch']=='2.0.1+cu117'
    expected={n:h for n,h in inventory(source).items() if n.endswith('.py')}
    assert d['source_sha256']==expected,'Recorded/actual Farhan source mismatch'
    if runner is not None:
        if not allow_legacy:assert d['runner_sha256']==sha(runner),'Executed runner differs'
        elif 'runner_sha256' in d:assert d['runner_sha256']==sha(runner)
    assert [r['filename'] for r in d['images']]==names
    assert {p.name for p in out.glob('*.png')}==set(names)
    assert {p.name for p in (out/'txt').glob('*.txt')}=={Path(n).stem+'.txt' for n in names}
    assert set(d['prediction_sha256'])==set(names)
    for i,(name,row) in enumerate(zip(names,d['images'])):
        assert row['index']==i and row['input_tensor_shape']==[1,3,512,512]
        assert row['prompt']==prompts[name]==(out/'txt'/(Path(name).stem+'.txt')).read_text()
        ts=row['latency_ms'];assert len(ts)==5 and all(math.isfinite(t) and t>0 for t in ts)
        assert row['median_latency_ms']==statistics.median(ts)
        for raw,maximum in [('allocated_bytes_per_forward','peak_allocated_bytes'),('reserved_bytes_per_forward','peak_reserved_bytes')]:
            assert len(row[raw])==5 and all(type(x) is int and x>0 for x in row[raw])
            assert row[maximum]==max(row[raw])
        assert all(a<=b for a,b in zip(row['allocated_bytes_per_forward'],row['reserved_bytes_per_forward']))
        with Image.open(out/name) as im:assert im.mode=='RGB' and im.format=='PNG' and im.size==(512,512);im.verify()
        assert sha(out/name)==d['prediction_sha256'][name]
    assert d['model_tensor_bytes']>0 and d['unet_tensor_bytes']>0
    return d

def compare_pixels(first,second):
    with Image.open(first) as im:a=np.asarray(im.convert('RGB'),dtype=np.float64)
    with Image.open(second) as im:b=np.asarray(im.convert('RGB'),dtype=np.float64)
    assert a.shape==b.shape
    delta=np.abs(a-b);mse=float(np.mean((a-b)**2))
    return {'first_sha256':sha(first),'second_sha256':sha(second),'identical_pixels':bool(np.array_equal(a,b)),
            'max_channel_difference':float(delta.max()),'mean_absolute_channel_difference':float(delta.mean()),
            'fraction_changed_channels':float(np.mean(delta>0)),
            'agreement_psnr_rgb_db':None if mse==0 else float(10*np.log10(255**2/mse)),
            'identity_psnr_note':'null means identical (infinite agreement PSNR)' if mse==0 else None,
            'interpretation':'Diagnostic repeat/control comparison, not a quality acceptance gate or proof of cause.'}
