"""Safe additive import and structural audit of the paired Colab archive."""
from pathlib import Path, PurePosixPath
import hashlib,json,math,statistics,stat,zipfile,ast
from PIL import Image

TEAM=Path(__file__).resolve().parents[1]
PROJECT=TEAM.parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 archive=PROJECT/'osediff_paired_20261207_010354_aa353c41.zip'
 dest=TEAM/'results/osediff_paired10'
 assert not dest.exists()
 manifest_path=TEAM/'manifests/realsr_pilot10.json'
 m=json.loads(manifest_path.read_text());names=sorted(p['filename'] for p in m['pairs'])
 with zipfile.ZipFile(archive) as z:
  infos=z.infolist();seen=set();total=0
  for info in infos:
   n=info.filename;p=PurePosixPath(n)
   assert n and '\\' not in n and '\x00' not in n and not p.is_absolute() and '..' not in p.parts and ':' not in p.parts[0], n
   assert n not in seen,n;seen.add(n)
   assert not stat.S_ISLNK(info.external_attr>>16),n
   total+=info.file_size
  assert total<100*1024**2 and z.testzip() is None
  # Extraction is only permitted after all entries pass path/type checks.
  dest.mkdir()
  for info in infos:
   if '__pycache__' in PurePosixPath(info.filename).parts: continue
   target=dest/info.filename
   assert target.resolve().is_relative_to(dest.resolve())
   if info.is_dir(): target.mkdir(parents=True,exist_ok=True)
   else:
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as f: f.write(z.read(info))
 audit_dir=dest/'audit';audit_dir.mkdir()
 assert (dest/'manifests/realsr_pilot10.json').read_bytes()==manifest_path.read_bytes()
 config=json.loads((dest/'config.json').read_text())
 expected={'commit':'cdd3b7b04850fa9bb7faf8f2187edd279cc96507','manifest_sha256':sha(manifest_path),
           'seed':42,'precision':'fp16','upscale':4,'process_size':512,'align_method':'adain',
           'merge_lora':True,'warmup':2,'repeats':5}
 for k,v in expected.items(): assert config[k]==v,(k,config[k],v)
 env=json.loads((dest/'environment.json').read_text())
 assert env['upstream_commit']==expected['commit']
 assert env['input_zip_sha256']==sha(PROJECT/'osediff_paired_input.zip')
 assert env['shared_metrics_sha256']==sha(TEAM/'scripts/evaluation_metrics.py')
 for n in ('score_predictions.py','evaluation_metrics.py'):
  assert (dest/'scripts'/n).read_bytes()==(TEAM/'scripts'/n).read_bytes()
 # Prove runner's recorded call order: images carry indices/prompts, not names.
 runner=dest/'quant_benchmark.py';ast.parse(runner.read_text())
 assert "runpy.run_path('test_osediff.py',run_name='__main__')" in runner.read_text()
 exported=json.loads((dest/'shared_quality/per_image.json').read_text())
 assert [r['filename'] for r in exported]==names
 table={r['filename']:r for r in exported}
 data={k:json.loads((dest/(k+'_metrics.json')).read_text()) for k in ('baseline','int8')}
 report={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'extracted_file_sha256':{},
         'archive_paths_validated':True,'excluded':'__pycache__ entries','config_verified':expected,
         'timing_identity_limitation':'Raw benchmark images have indices, not filenames. Filename mapping is inferred from pinned sorted-PNG runner order and cross-checked against every saved caption; not cryptographic proof of runtime execution.',
         'variants':{},'discrepancies':[]}
 for variant,label in [('baseline','original'),('int8','packed_int8')]:
  d=data[variant];assert d['mode']==variant and d['experiment_config']==config
  for key in ('warmup','repeats','seed','merge_lora'): assert d[key]==config[key]
  assert len(d['images'])==10
  assert sorted(p.name for p in (dest/variant).glob('*.png'))==names
  assert sorted(p.name for p in (dest/variant/'txt').glob('*.txt'))==[Path(n).stem+'.txt' for n in names]
  records=[]
  for i,(name,r) in enumerate(zip(names,d['images'])):
   assert r['index']==i and r['input_tensor_shape']==[1,3,512,512]
   t=r['latency_ms'];assert len(t)==5 and all(math.isfinite(v) and v>0 for v in t)
   assert r['median_latency_ms']==statistics.median(t)
   assert 0<r['peak_allocated_bytes']<=r['peak_reserved_bytes']
   prompt=(dest/variant/'txt'/(Path(name).stem+'.txt')).read_text()
   assert prompt==r['prompt']==data['baseline']['images'][i]['prompt']
   p=dest/variant/name
   with Image.open(p) as im: assert im.mode=='RGB' and im.size==(512,512) and im.format=='PNG';im.verify()
   assert sha(p)==table[name]['methods'][label]['prediction_sha256']
   records.append({'filename':name,'prediction_sha256':sha(p),'prompt':prompt,'latency_ms':t,
                   'median_latency_ms':statistics.median(t)})
  report['variants'][variant]={'predictions':10,'timings':50,'median_of_image_medians_ms':statistics.median(r['median_latency_ms'] for r in d['images']),
                               'records':records,'model_tensor_bytes':d['model_tensor_bytes'],'unet_tensor_bytes':d['unet_tensor_bytes']}
 assert data['baseline']['gpu']==data['int8']['gpu'] and data['baseline']['torch']==data['int8']['torch']
 for p in dest.rglob('*'):
  if p.is_file() and not p.is_relative_to(audit_dir): report['extracted_file_sha256'][str(p.relative_to(dest))]=sha(p)
 (audit_dir/'import_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Imported safely:',dest,'20 predictions and 100 raw timings validated; prompts/configurations matched.')

if __name__=='__main__':main()
