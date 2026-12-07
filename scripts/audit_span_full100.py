"""Audit full100 SPAN/bicubic PNGs, metrics and every raw timing; no inference."""
from pathlib import Path
import hashlib,json,statistics
import numpy as np
from PIL import Image
from evaluation_metrics import quality_metrics
import torch
from evidence_paths import resolve_repo_path
TEAM=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(resolve_repo_path(p).read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1)
 root=TEAM/'results/realsr_final100';manifest=TEAM/'manifests/realsr_full100.json'
 m=json.loads(manifest.read_text());rows=json.loads((root/'per_image.json').read_text());e=json.loads((root/'environment.json').read_text());s=json.loads((root/'summary.json').read_text())
 names=[p['filename'] for p in m['pairs']]
 assert len(names)==len(set(names))==100 and [r['filename'] for r in rows]==names
 assert sha(manifest)==e['manifest_sha256'] and sha(TEAM/'scripts/evaluate_span_full100.py')==e['evaluator_sha256']
 assert sha(TEAM/'scripts/evaluation_metrics.py')==e['metrics_module_sha256']
 assert e['device']=='mps' and e['mps_available'] and e['strict_load']
 assert sha(Path(e['checkpoint_path']))==e['checkpoint_sha256'] and sha(Path(e['architecture_path']))==e['architecture_sha256']
 assert s['timing_record_count']==3000 and s['pairs']==100
 for method in ['bicubic','span']:assert {p.name for p in resolve_repo_path(root/method).glob('*.png')}==set(names)
 for i,(pair,row) in enumerate(zip(m['pairs'],rows),1):
  for key in ['lr','hr']:
   path=TEAM.parent/'data/realsr_osediff'/pair[key]['path'];assert sha(path)==pair[key]['sha256']
  with Image.open(TEAM.parent/'data/realsr_osediff'/pair['hr']['path']) as im:hr=np.array(im)
  with Image.open(TEAM.parent/'data/realsr_osediff'/pair['lr']['path']) as im:bc=np.array(im.resize((512,512),Image.Resampling.BICUBIC))
  assert row['raw_span_shape']==[1,3,512,512] and row['raw_span_finite']
  timings=row['span_forward_ms'];assert len(timings)==30 and np.isfinite(timings).all() and min(timings)>0
  assert row['span_median_ms']==float(np.median(timings))
  for method in ['bicubic','span']:
   path=resolve_repo_path(root/method/pair['filename'])
   with Image.open(path) as im:assert im.mode=='RGB' and im.format=='PNG' and im.size==(512,512);pixels=np.array(im)
   assert sha(path)==row['methods'][method]['prediction_sha256']
   if method=='bicubic':assert np.array_equal(bc,pixels)
   metrics=quality_metrics(pixels,hr)
   for key in ['psnr_y_db','ssim_y']:assert abs(metrics[key]-row['methods'][method][key])<1e-12
  if i%20==0:print(f'Audited {i}/100 pairs',flush=True)
 for method in ['bicubic','span']:
  for key in ['psnr_y_db','ssim_y']:assert s['quality_mean'][method][key]==float(np.mean([r['methods'][method][key] for r in rows]))
 assert s['span_median_of_image_medians_ms']==float(np.median([r['span_median_ms'] for r in rows]))
 # Existing pilot evidence remains intact; method source is unchanged.
 previous=json.loads((TEAM/'manifests/pre_lpips_preservation.json').read_text())
 assert all(sha(TEAM/n)==h for n,h in previous.items())
 report={'passed':True,'pairs':100,'predictions':200,'raw_timings':3000,'saved_metrics_recomputed':True,'bicubic_exact':True,
         'span_quality_wins':{key:sum(r['methods']['span'][key]>r['methods']['bicubic'][key] for r in rows) for key in ['psnr_y_db','ssim_y']},
         'manifest_sha256':sha(manifest),'pilot_evidence_preserved':True,'gpu_inference_rerun':False}
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
