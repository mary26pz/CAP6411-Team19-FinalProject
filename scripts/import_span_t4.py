"""Safely import standalone SPAN T4 exports outside Git and audit saved evidence.
No architecture execution, checkpoint loading, model inference or installation.
Then use unchanged score_predictions.py in the established CPU metrics environment.
"""
import argparse,hashlib,json,math,shutil,stat,statistics,zipfile
from pathlib import Path,PurePosixPath
from PIL import Image
from simple_sr_io import canonical,sha,load,write
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent
ARCH='c77a5917759f09e66fbc7124220c5afc5ee221e5'

def safe_members(z):
 seen=set();total=0
 for info in z.infolist():
  name=PurePosixPath(info.filename);key=str(name).casefold()
  assert not name.is_absolute() and '..' not in name.parts and '\\' not in info.filename and not stat.S_ISLNK(info.external_attr>>16),info.filename
  assert key not in seen;seen.add(key);total+=info.file_size
  assert info.file_size<100*1024**2
 assert len(seen)<5000 and total<512*1024**2
 assert z.testzip() is None
 return [i for i in z.infolist() if not i.is_dir() and '__pycache__' not in PurePosixPath(i.filename).parts]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-root',type=Path,required=True);p.add_argument('--fp32',type=Path,required=True);p.add_argument('--fp16',type=Path,required=True);a=p.parse_args()
 root=a.archive_root.resolve();assert not root.exists(),root
 root.mkdir(parents=True)
 # Snapshot current worktree identities and originals of any metadata updated later.
 before={str(f.relative_to(TEAM)):sha(f) for f in TEAM.rglob('*') if f.is_file() and '.git' not in f.relative_to(TEAM).parts}
 write(root/'team_before_sha256.json',before)
 for name in ['results/artifact_index.json','results/evidence_provenance/snapshot_index.json','docs/evaluation_status.md','scripts/verify_compact_evidence.py']:
  dest=root/'metadata_before'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(TEAM/name,dest)
 shutil.copy2(PROJECT/'evidence_archive/local_registry.json',root/'local_registry_before.json')
 manifest=load(TEAM/'manifests/realsr_full100.json');pairs=manifest['pairs'];names=[p['filename'] for p in pairs];assert len(names)==len(set(names))==100
 m4=load(TEAM/'results/realsr_final100/environment.json');reports=[]
 # Validate both ZIPs BEFORE extraction; preserve original bytes and every differing snapshot.
 for precision,archive in [('fp32',a.fp32),('fp16',a.fp16)]:
  with zipfile.ZipFile(archive) as z:safe_members(z)
 for precision,archive in [('fp32',a.fp32.resolve()),('fp16',a.fp16.resolve())]:
  d=root/precision/'original_export';d.mkdir(parents=True)
  files={}
  with zipfile.ZipFile(archive) as z:
   for info in safe_members(z):
    f=d/info.filename;assert f.resolve().is_relative_to(d.resolve());f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('xb') as out:out.write(z.read(info))
    assert sha(f)==hashlib.sha256(z.read(info)).hexdigest();files[info.filename]=sha(f)
  receipt={'archive_file_name':archive.name,'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'files_sha256':files,'excluded':'__pycache__','private_local_only':True,'public_download_url':None}
  write(d.parent/'import_receipt.json',receipt)
  c=load(d/'config.json');summary=load(d/'quality/summary.json')
  assert (d/'code/manifests/realsr_full100.json').read_bytes()==(TEAM/'manifests/realsr_full100.json').read_bytes()
  assert c['manifest_sha256']==sha(TEAM/'manifests/realsr_full100.json')
  assert c['architecture_commit']==ARCH==m4['architecture_commit']
  assert c['architecture_sha256']==m4['architecture_sha256'] and c['checkpoint_sha256']==m4['checkpoint_sha256']
  assert sha(Path(m4['architecture_path']))==c['architecture_sha256'] and sha(Path(m4['checkpoint_path']))==c['checkpoint_sha256']
  assert c['checkpoint_file_bytes']==Path(m4['checkpoint_path']).stat().st_size==18029841
  for n,h in c['source_sha256'].items():
   if n.startswith('weights/'):assert h==c['checkpoint_sha256']
   else:assert sha(d/'code'/n)==h,(precision,n)
   if n.startswith('scripts/'):assert sha(TEAM/n)==h,('Executed source differs from active source',n)
  assert {str(f.relative_to(d/'code')) for f in (d/'code').rglob('*') if f.is_file()}==set(c['source_sha256'])-{'weights/spanx4_ch48.pth'}
  assert c['precision']==precision and c['dtype']==('torch.float32' if precision=='fp32' else 'torch.float16')
  for k,v in {'feature_channels':48,'upscale':4,'img_range':255.,'rgb_mean':[.4488,.4371,.4040],'seed':42,'batch':1,'warmup':2,'repeats':5,'preflight_forwards_per_image':1,'autocast':False,'tf32_matmul':False,'tf32_cudnn':False,'torch':'2.0.1+cu117','cuda':'11.7','gpu':'Tesla T4'}.items():assert c[k]==v,(k,c[k])
  assert c['footprint']['parameter_count']==2236728
  assert c['footprint']['parameter_bytes']==c['footprint']['unique_parameter_buffer_logical_bytes']==2236728*(4 if precision=='fp32' else 2)
  assert c['footprint']['buffer_bytes']==0
  envs=list(d.glob('environment_*.json'));assert envs
  for env in envs:
   e=load(env);assert e['python'].startswith('3.10.22 ')
   assert e['packages']['torch']=='2.0.1' and e['packages']['torchvision']=='0.15.2'
   assert e['allocator_baseline_before_model']=={'allocated':0,'reserved':0} and not e['gpu_processes_before_model_load'].strip()
  assert not list((d/'failures').glob('*')) and not list((d/'partials').glob('*'))
  for folder,expected in [('predictions',set(names)),('measurements',{n+'.json' for n in names}),('complete',{n+'.json' for n in names}),('quality',{n.replace('.png','.json') for n in names}|{'summary.json'})]:
   assert {f.name for f in (d/folder).iterdir()}==expected,(precision,folder)
  measurements=[]
  for pair in pairs:
   name=pair['filename'];m=load(d/'measurements'/(name+'.json'));r=load(d/'complete'/(name+'.json'));q=load(d/'quality'/name.replace('.png','.json'))
   key=canonical({'config':canonical(c),'pair':pair})
   assert r['filename']==m['filename']==q['filename']==name
   assert r['identity']==m['identity']==key
   assert sha(d/'predictions'/name)==r['prediction_sha256']==m['prediction_sha256']==q['prediction_sha256']
   assert sha(d/'measurements'/(name+'.json'))==r['measurement_sha256']
   assert m['precision']==precision and m['input_shape']==[1,3,128,128] and m['output_shape']==[1,3,512,512] and m['finite_preflight']
   assert m['seed']==42 and m['warmup']==2 and m['repeats']==5
   t=m['latency_ms'];assert len(t)==5 and all(math.isfinite(v) and v>0 for v in t) and statistics.median(t)==m['median_latency_ms']
   for mem in ('allocated_bytes_per_forward','reserved_bytes_per_forward'):assert len(m[mem])==5 and all(isinstance(v,int) and v>0 for v in m[mem])
   assert all(r>=a for a,r in zip(m['allocated_bytes_per_forward'],m['reserved_bytes_per_forward']))
   for kind in ('lr','hr'):
    f=PROJECT/'data/realsr_osediff'/pair[kind]['path'];assert sha(f)==pair[kind]['sha256']==m['input_'+kind+'_sha256']
    with Image.open(f) as im:assert im.mode=='RGB' and list(im.size)==pair[kind]['dimensions_wh']
   assert q['hr_sha256']==pair['hr']['sha256']
   with Image.open(d/'predictions'/name) as im:assert im.mode=='RGB' and im.size==(512,512) and im.format=='PNG';im.verify()
   assert math.isfinite(q['psnr_y_db']) and -1<=q['ssim_y']<=1
   measurements.append(m)
  assert summary['config_sha256']==sha(d/'config.json') and summary['pairs']==100 and summary['precision']==precision and summary['raw_timings']==500
  latency=statistics.median(m['median_latency_ms'] for m in measurements);assert summary['median_of_image_medians_ms']==latency
  for mem in ('allocated','reserved'):assert summary['peak_'+mem+'_bytes']==max(max(m[mem+'_bytes_per_forward']) for m in measurements)
  for field in ('footprint','checkpoint_file_bytes','timing_scope','memory_scope','comparison_limit'):assert summary[field]==c[field]
  for metric in ('psnr_y_db','ssim_y'):
   values=[load(d/'quality'/n.replace('.png','.json'))[metric] for n in names]
   assert abs(sum(values)/100-summary['means'][metric])<1e-12
  logs=list((d/'logs').glob('*.log'));assert logs and all(precision in f.name for f in logs)
  report={'precision':precision,'passed':True,'predictions':100,'raw_timings':500,'missing_measurements':[],'source_hashes_verified':True,'recorded_model_identity_matches_M4':True,'model_independently_reconstructed':False,'median_of_image_medians_ms':latency,'peak_allocated_bytes':summary['peak_allocated_bytes'],'peak_reserved_bytes':summary['peak_reserved_bytes'],'archive':receipt,'environment_files':[f.name for f in envs],'log_files':[f.name for f in logs],'no_inference':True}
  write(d.parent/'structural_audit.json',report);reports.append({k:v for k,v in report.items() if k!='archive'})
  print(precision,'100 PNGs / 500 timings: structural audit passed',flush=True)
 write(root/'structural_summary.json',{'passed':True,'predictions':200,'raw_timings':1000,'variants':reports,'no_model_rerun':True})
if __name__=='__main__':main()
