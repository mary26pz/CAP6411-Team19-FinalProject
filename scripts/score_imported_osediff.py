"""Audit completed PNG quality in established isolated CPU LPIPS environment. No SR inference."""
import hashlib,importlib.metadata,json,math,statistics,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from evaluation_metrics import quality_metrics
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert load(p)==v,('Different audit evidence preserved',p)
    else:p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def main():
    from evidence_paths import resolve_export
    import argparse,uuid
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path);args=parser.parse_args()
    output=args.output or PROJECT/"evidence_archive/checks"/("score_"+uuid.uuid4().hex)
    assert not output.exists(),output
    torch.set_num_threads(1)
    versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','pillow','lpips')}
    for n,v in {'torch':'2.5.1','torchvision':'0.20.1','numpy':'1.26.4','pillow':'10.4.0','lpips':'0.1.4'}.items():assert versions[n]==v,(n,versions[n])
    reference=load(TEAM/'results/realsr_final100_lpips/environment.json');protocol=reference['lpips_protocol'];cache=PROJECT/'.venv-metrics/torch-cache'
    for n,h in protocol['weights_sha256'].items():assert Path(n).is_file() and sha(n)==h,('Existing metric weight hash differs/missing; do not download',n)
    import lpips
    torch.hub.set_dir(str(cache));model=lpips.LPIPS(net='alex',version='0.1',pretrained=True,pnet_rand=False,spatial=False,eval_mode=True).cpu().eval()
    actual_calibration=Path(lpips.__file__).parent/'weights/v0.1/alex.pth';assert sha(actual_calibration) in protocol['weights_sha256'].values()
    env={'sys_executable':sys.executable,'python':sys.version,'device':'cpu','dtype':'float32','threads':1,'packages':versions,'shared_metrics_sha256':sha(Path(__file__).with_name('evaluation_metrics.py')),'scorer_sha256':sha(Path(__file__)),'lpips_protocol':protocol,'reference_environment_sha256':sha(TEAM/'results/realsr_final100_lpips/environment.json'),'no_SR_inference_or_benchmarks':True}
    structural=load(TEAM/'results/osediff_simple_import_audit.json');assert structural['all_structural_audits_passed']
    identities={};all_reports=[]
    for cohort,dirname in [('full100','osediff_final100'),('pilot10','osediff_combined_pilot10')]:
        root=output/dirname;save(root/'audit/environment.json',env);manifest=load(TEAM/'manifests'/('realsr_'+cohort+'.json'));cohort_reports={}
        for entry in [e for e in structural['exports'] if e['cohort']==cohort]:
            tag=entry['variant'];original=resolve_export(cohort,tag);audit=root/tag/'audit';rows=[];differences=[]
            print('Scoring',cohort,tag,flush=True)
            for i,pair in enumerate(manifest['pairs']):
                name=pair['filename'];hr_path=PROJECT/'data/realsr_osediff'/pair['hr']['path'];pred_path=original/'predictions'/name;exported=load(original/'quality'/name.replace('.png','.json'))
                assert sha(hr_path)==pair['hr']['sha256'] and sha(pred_path)==exported['prediction_sha256']
                rowpath=audit/'rows'/name.replace('.png','.json')
                if rowpath.exists():
                    row=load(rowpath);assert row['prediction_sha256']==sha(pred_path) and row['hr_sha256']==sha(hr_path) and row['environment_sha256']==sha(root/'audit/environment.json')
                else:
                    with Image.open(hr_path) as im:assert im.mode=='RGB' and im.size==(512,512);hr=np.array(im)
                    with Image.open(pred_path) as im:assert im.mode=='RGB' and im.size==(512,512);pred=np.array(im)
                    metrics=quality_metrics(pred,hr)
                    x=torch.from_numpy(pred.copy()).permute(2,0,1).unsqueeze(0).float()/255*2-1
                    y=torch.from_numpy(hr.copy()).permute(2,0,1).unsqueeze(0).float()/255*2-1
                    with torch.inference_mode():
                        distance=model(x,y,normalize=False).item()
                        if pair['hr']['sha256'] not in identities:identities[pair['hr']['sha256']]=model(y,y,normalize=False).item()
                    assert math.isfinite(distance) and distance>=-1e-7
                    assert math.isfinite(identities[pair['hr']['sha256']]) and abs(identities[pair['hr']['sha256']])<1e-6
                    row={'filename':name,'prediction_sha256':sha(pred_path),'hr_sha256':sha(hr_path),'environment_sha256':sha(root/'audit/environment.json'),**metrics,'lpips':distance,'lpips_identity':identities[pair['hr']['sha256']]};save(rowpath,row)
                rows.append(row)
                for metric in ('psnr_y_db','ssim_y'):
                    diff=row[metric]-exported[metric]
                    if diff!=0:differences.append({'filename':name,'metric':metric,'local_minus_export':diff})
                if (i+1)%10==0:print('CPU metrics saved',cohort,tag,i+1,'/',len(manifest['pairs']),flush=True)
            means={k:sum(r[k] for r in rows)/len(rows) for k in ('psnr_y_db','ssim_y','lpips')};summary_export=load(original/'quality/summary.json');maxdiff=max([abs(r['local_minus_export']) for r in differences] or [0])
            summary={'cohort':cohort,'variant':tag,'pairs':len(rows),'mean':means,'efficiency':{k:entry[k] for k in ('median_of_image_medians_ms','model_tensor_bytes','unet_tensor_bytes','peak_allocated_bytes','peak_reserved_bytes','packed_layers')},
                     'quality_recomputed_from_saved_PNG_HR':True,'lpips_same_protocol_and_weight_hashes_as_SPAN_bicubic':True,'max_abs_per_image_psnr_ssim_export_difference':maxdiff,'aggregate_local_minus_export':{k:means[k]-summary_export['mean'][k] for k in ('psnr_y_db','ssim_y')},'differences_above_1e-10':[r for r in differences if abs(r['local_minus_export'])>1e-10],
                     'source_export_sha256':entry['archive_sha256'],'structural_audit_passed':entry['structural_audit_passed'],'missing_measurements':[],'limitations':['Original checkpoint file bytes are not compressed checkpoint disk size.','Recorded model-state hash consistency was checked; OSEDiff was not reconstructed or rerun.','CUDA allocator peaks include OSEDiff/RAM pipeline, distinct from planned standalone SPAN memory scope.']}
            save(audit/'per_image.json',rows);save(audit/'summary.json',summary);save(audit/'discrepancies.json',differences);cohort_reports[tag]=summary;all_reports.append(summary)
        save(root/'audit/summary.json',{'cohort':cohort,'pairs_per_variant':len(manifest['pairs']),'variants':cohort_reports,'environment_sha256':sha(root/'audit/environment.json')})
    final={'complete':True,'full100_predictions':800,'full100_timings':4000,'combined_pilot_predictions':30,'combined_pilot_timings':150,'quality_scored_predictions':830,'lpips_identity_max_abs':max(abs(v) for v in identities.values()),'same_lpips_weights_and_protocol':True,'variants':all_reports,'original_exports_preserved':True,'no_OSEDiff_or_M4_SPAN_rerun':True}
    save(output/'final_audit.json',final);print('ALL IMPORTED QUALITY AUDITS COMPLETE',flush=True)
if __name__=='__main__':main()
