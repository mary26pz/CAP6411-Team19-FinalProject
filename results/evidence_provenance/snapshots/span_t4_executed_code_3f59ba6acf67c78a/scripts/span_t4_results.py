"""Independent shared-quality scoring/export for one standalone SPAN T4 precision."""
import argparse,statistics,uuid,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from simple_sr_io import sha,load,write,canonical,copy_verified,immutable_json
from span_t4_runner import completed
from evaluation_metrics import quality_metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--addon',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--drive',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--precision',choices=['fp32','fp16'],required=True);p.add_argument('--action',choices=['score','export'],required=True);a=p.parse_args()
    addon=a.addon;drive=a.drive;directory=drive/a.precision;work=a.local/a.precision;config=load(directory/'config.json');manifest=load(addon/'manifests/realsr_full100.json');rows=[];raw=[];torch.set_num_threads(1)
    for pair in manifest['pairs']:
        name=pair['filename'];m=completed(directory,name,canonical({'config':canonical(config),'pair':pair}));assert m,('Missing completed SPAN image',name);raw.append(m)
        hr=a.data/pair['hr']['path'];pred=directory/'predictions'/name;assert sha(hr)==pair['hr']['sha256']
        with Image.open(pred) as im:x=np.array(im)
        with Image.open(hr) as im:y=np.array(im)
        r={'filename':name,'prediction_sha256':sha(pred),'hr_sha256':sha(hr),**quality_metrics(x,y)};rows.append(r)
        immutable_json(work/'quality'/name.replace('.png','.json'),directory/'quality'/name.replace('.png','.json'),r)
    summary={'pairs':100,'precision':a.precision,'means':{k:sum(r[k] for r in rows)/len(rows) for k in ('psnr_y_db','ssim_y')},'lpips':None,'lpips_status':'Pending established isolated local CPU AlexNet-v0.1 protocol after import','median_of_image_medians_ms':statistics.median(m['median_latency_ms'] for m in raw),'raw_timings':sum(len(m['latency_ms']) for m in raw),'peak_allocated_bytes':max(max(m['allocated_bytes_per_forward']) for m in raw),'peak_reserved_bytes':max(max(m['reserved_bytes_per_forward']) for m in raw),'footprint':config['footprint'],'checkpoint_file_bytes':config['checkpoint_file_bytes'],'timing_scope':config['timing_scope'],'memory_scope':config['memory_scope'],'comparison_limit':config['comparison_limit'],'config_sha256':sha(directory/'config.json')}
    immutable_json(work/'quality/summary.json',directory/'quality/summary.json',summary);print('SPAN QUALITY',summary,flush=True)
    if a.action=='export':
        files={str(f.relative_to(directory)):f for f in directory.rglob('*') if f.is_file() and 'partials' not in f.relative_to(directory).parts}
        for f in (drive/'code').rglob('*'):
            if f.is_file():files['code/'+str(f.relative_to(drive/'code'))]=f
        for f in (drive/'logs').glob(a.precision+'*.log'):files['logs/'+f.name]=f
        name='span_t4_'+a.precision+'_'+uuid.uuid4().hex[:8]+'.zip';target=a.local/'exports'/name;target.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
            for rel,f in files.items():z.write(f,rel)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            import hashlib
            for rel,f in files.items():assert hashlib.sha256(z.read(rel)).hexdigest()==sha(f)
        copy_verified(target,drive/'exports'/name);print('SPAN_DOWNLOAD='+str(target),flush=True)
if __name__=='__main__':main()
