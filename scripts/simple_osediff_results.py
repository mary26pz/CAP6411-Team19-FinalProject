"""Score/export ONE selected variant; each can be downloaded independently."""
import argparse,statistics,uuid,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from simple_sr_io import load,sha,write,copy_verified,immutable_json
from simple_osediff_runner import variant_rows
from evaluation_metrics import quality_metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--cohort',choices=['smoke','pilot10','full100'],required=True);p.add_argument('--variant',required=True);p.add_argument('--action',choices=['score','export'],required=True);a=p.parse_args()
    state=load(a.state);drive=Path(state['drive']);local=Path(state['local']);bundle=Path(state['bundle']);directory=drive/a.cohort/a.variant;work=local/a.cohort/a.variant
    rows=variant_rows(drive,a.cohort,a.variant);cohort='pilot10' if a.cohort=='smoke' else a.cohort;manifest=load(bundle/'manifests'/('realsr_'+cohort+'.json'));pairs=manifest['pairs'][:1] if a.cohort=='smoke' else manifest['pairs']
    torch.set_num_threads(1);quality=[]
    for pair,m in zip(pairs,rows):
        name=pair['filename'];prediction=directory/'predictions'/name;hr=bundle/'data'/pair['hr']['path']
        assert sha(hr)==pair['hr']['sha256'] and m['input_lr_sha256']==pair['lr']['sha256'] and m['input_hr_sha256']==pair['hr']['sha256']
        with Image.open(prediction) as im:pred=np.array(im)
        with Image.open(hr) as im:reference=np.array(im)
        metrics=quality_metrics(pred,reference)
        row={'filename':name,'prediction_sha256':sha(prediction),'hr_sha256':sha(hr),'metric_source_sha256':sha(bundle/'scripts/evaluation_metrics.py'),**metrics}
        immutable_json(work/'quality'/name.replace('.png','.json'),directory/'quality'/name.replace('.png','.json'),row);quality.append(row)
    model=load(directory/'model.json')
    summary={'cohort':a.cohort,'variant':a.variant,'pairs':len(pairs),'reference':'manifest-verified paired HR; reloaded saved RGB PNGs',
             'mean':{k:statistics.mean(r[k] for r in quality) for k in ('psnr_y_db','ssim_y')},'lpips':None,'lpips_status':'Pending established isolated local CPU AlexNet-v0.1 evaluation; not zero',
             'median_of_image_medians_ms':statistics.median(r['median_latency_ms'] for r in rows),'model_tensor_bytes':model['model_tensor_bytes'],'unet_tensor_bytes':model['unet_tensor_bytes'],
             'peak_allocated_bytes':max(max(r['allocated_bytes_per_forward']) for r in rows),'peak_reserved_bytes':max(max(r['reserved_bytes_per_forward']) for r in rows),
             'checkpoint_file_bytes':model['original_checkpoint_file_bytes'],'experiment_sha256':sha(drive/'experiment.json'),'model_sha256':sha(directory/'model.json')}
    immutable_json(work/'quality/summary.json',directory/'quality/summary.json',summary)
    print('QUALITY VERIFIED:',summary,flush=True)
    if a.action=='export':
        # Models/caches/data excluded. Save ZIP locally first, then verify its Drive copy.
        paths={str(f.relative_to(directory)):f for f in directory.rglob('*') if f.is_file() and 'partials' not in f.relative_to(directory).parts}
        extras={'experiment.json':drive/'experiment.json','tokenizer_validation.json':drive/'tokenizer_validation.json'}
        for f in (drive/'code').rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:extras['code/'+str(f.relative_to(drive/'code'))]=f
        for f in drive.glob('environment_*.json'):extras[f.name]=f
        for f in (drive/'runtime_source').rglob('*'):
            if f.is_file():extras['runtime_source/'+str(f.relative_to(drive/'runtime_source'))]=f
        for f in (drive/'logs').glob(a.cohort+'_'+a.variant+'*.log'):extras['logs/'+f.name]=f
        paths.update(extras);size=sum(f.stat().st_size for f in drive.rglob('*') if f.is_file())
        assert size+sum(f.stat().st_size for f in paths.values())+512*1024**2<5_200_000_000,'Experiment plus next ZIP would exceed declared5.2GB Drive budget; preserve and stop'
        name=a.cohort+'_'+a.variant+'_'+uuid.uuid4().hex[:8]+'.zip';archive=local/'exports'/name;archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for rel,f in paths.items():z.write(f,rel)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            import hashlib
            for rel,f in paths.items():assert hashlib.sha256(z.read(rel)).hexdigest()==sha(f)
        target=drive/'exports'/name;copy_verified(archive,target)
        print('DOWNLOAD_ZIP='+str(archive),flush=True);print('DRIVE_ZIP='+str(target),flush=True)
if __name__=='__main__':main()
