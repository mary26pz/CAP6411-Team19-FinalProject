"""Verify compact tables against owner-provided archives; no model inference."""
import hashlib,json,math,statistics
from pathlib import Path
from evidence_paths import TEAM,index,resolve_export,resolve_repo_path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 n=t=0
 for key,c in index()['cases'].items():
  d=TEAM/c['compact_directory'];old=resolve_export(*key.split('/'))
  for name,h in c['compact_files_sha256'].items():assert sha(d/name)==h
  rows=[json.loads(s) for s in (d/'per_image.jsonl').read_text().splitlines()]
  manifest=json.loads((TEAM/'manifests'/('realsr_'+c['cohort']+'.json')).read_text())
  assert [r['pair'] for r in rows]==manifest['pairs']
  for r in rows:
   name=r['filename'];assert sha(old/'predictions'/name)==r['prediction_sha256']
   for field,folder in [('measurement','measurements'),('completion','completed'),('exported_quality','quality')]:
    # completion directory names are resolved from the original inventory.
    choices=[old/folder/(name+'.json'),old/folder/name.replace('.png','.json'),old/'receipts'/(name+'.json'),old/'complete'/(name+'.json')]
    p=next((p for p in choices if p.is_file()),None)
    if p is None:
     matches=[p for p in old.rglob('*.json') if json.loads(p.read_text())==r[field]]
     assert len(matches)==1,(key,name,field);p=matches[0]
    assert json.loads(p.read_text())==r[field]
   timings=r['measurement']['latency_ms'];assert len(timings)==5 and all(math.isfinite(v) and v>0 for v in timings)
   assert statistics.median(timings)==r['measurement']['median_latency_ms']
   assert r['completion']['identity']==r['measurement']['identity']
   for metric in ['psnr_y_db','ssim_y','lpips']:assert math.isfinite(r['audited_quality'][metric])
   n+=1;t+=len(timings)
  summary=json.loads((d/'summary.json').read_text())
  for metric,v in summary['mean'].items():assert abs(sum(r['audited_quality'][metric] for r in rows)/len(rows)-v)<1e-12
 snapshots=json.loads((TEAM/index()['snapshot_index']).read_text())
 for s in snapshots.values():
  for name,h in s['files_sha256'].items():assert sha(TEAM/s['repo_directory']/name)==h
 expected=sum(c['pairs'] for c in index()['cases'].values())
 assert (n,t)==(expected,expected*5)
 print(json.dumps({'passed':True,'per_image_rows':n,'raw_forward_timings':t,'distinct_snapshot_sets':len(snapshots),'prediction_hashes_checked':n,'no_inference':True},indent=2))
if __name__=='__main__':main()
