"""Compact audited SPAN T4 evidence and consolidate existing results. No model runs.
Requires a completed external import plus unchanged shared PSNR/SSIM and LPIPS scores.
"""
import argparse,csv,io,json,math,shutil,statistics
from pathlib import Path
from simple_sr_io import canonical,sha,load,write
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-root',type=Path,required=True);a=p.parse_args();root=a.archive_root.resolve();archive_id=root.name
 qroot=root/'local_psnr_ssim';lroot=root/'local_lpips';qrows=load(qroot/'per_image.json');lrows=load(lroot/'per_image.json');le=load(lroot/'environment.json');qe=load(qroot/'environment.json')
 reference=load(TEAM/'results/realsr_final100_lpips/environment.json')
 assert le['lpips_protocol']==reference['lpips_protocol']
 for n,h in le['lpips_protocol']['weights_sha256'].items():assert sha(Path(n))==h
 for name,version in {'torch':'2.5.1','torchvision':'0.20.1','lpips':'0.1.4','numpy':'1.26.4','pillow':'10.4.0'}.items():assert le['packages'][name]==version
 assert len(le['identity_distances'])==100 and max(abs(v) for v in le['identity_distances'])<1e-6
 index=load(TEAM/'results/artifact_index.json');snapshots=load(TEAM/index['snapshot_index']);registry=load(PROJECT/'evidence_archive/local_registry.json')
 assert archive_id not in registry['archives']
 manifest=load(TEAM/'manifests/realsr_full100.json');pairs=manifest['pairs'];assert [r['filename'] for r in qrows]==[r['filename'] for r in lrows]==[r['filename'] for r in pairs]
 new_reports={}
 def snapshot(kind,files):
  hashes={n:sha(f) for n,f in files.items()};key=canonical(hashes);sid=kind+'_'+key[:16];dest=TEAM/'results/evidence_provenance/snapshots'/sid
  if sid in snapshots:assert snapshots[sid]['files_sha256']==hashes
  else:
   for n,f in files.items():
    target=dest/n;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copy2(f,target);assert sha(target)==hashes[n]
   snapshots[sid]={'kind':kind,'tree_sha256':key,'files_sha256':hashes,'files':len(files),'bytes':sum(f.stat().st_size for f in files.values()),'repo_directory':str(dest.relative_to(TEAM))}
  return sid
 metric_sid=snapshot('span_t4_metric_environments',{'psnr_ssim_environment.json':qroot/'environment.json','lpips_environment.json':lroot/'environment.json'})
 audit_sid=snapshot('span_t4_import_audit_source',{n:TEAM/'scripts'/n for n in ['import_span_t4.py','finalize_span_t4_audit.py','evaluation_metrics.py','score_predictions.py']})
 for precision in ('fp32','fp16'):
  export=root/precision/'original_export';out=TEAM/'results/span_t4_final100'/precision;assert not out.exists();out.mkdir(parents=True)
  config=load(export/'config.json');structural=load(root/precision/'structural_audit.json');receipt=load(root/precision/'import_receipt.json');archive=PROJECT/receipt['archive_file_name'];assert sha(archive)==receipt['archive_sha256']
  for n,h in receipt['files_sha256'].items():assert sha(export/n)==h
  source_sid=snapshot('span_t4_executed_code',{str(f.relative_to(export/'code')):f for f in (export/'code').rglob('*') if f.is_file()})
  env_sid=snapshot('span_t4_run_environment',{f.name:f for f in export.glob('environment_*.json')})
  rows=[];diff=[];m4_diagnostic=[];m4rows={r['filename']:r for r in load(TEAM/'results/realsr_final100/per_image.json')}
  for pair,q,l in zip(pairs,qrows,lrows):
   name=pair['filename'];m=load(export/'measurements'/(name+'.json'));c=load(export/'complete'/(name+'.json'));e=load(export/'quality'/name.replace('.png','.json'))
   assert q['hr_sha256']==l['hr_sha256']==pair['hr']['sha256']
   assert q['methods'][precision]['prediction_sha256']==l['methods'][precision]['prediction_sha256']==m['prediction_sha256']==sha(export/'predictions'/name)
   metrics={**q['methods'][precision],'lpips':l['methods'][precision]['lpips']};assert all(math.isfinite(metrics[k]) for k in ['psnr_y_db','ssim_y','lpips'])
   for k in ('psnr_y_db','ssim_y'):
    delta=metrics[k]-e[k]
    if delta:diff.append({'filename':name,'metric':k,'local_minus_export':delta})
   rows.append({'filename':name,'cohort':'full100','variant':'span_t4_'+precision,'pair':pair,'measurement':m,'completion':c,'exported_quality':e,'audited_quality':metrics,'prediction_sha256':m['prediction_sha256'],'original_file_sha256':{'measurement':sha(export/'measurements'/(name+'.json')),'completion':sha(export/'complete'/(name+'.json')),'exported_quality':sha(export/'quality'/name.replace('.png','.json'))}})
   m4=m4rows[name]['methods']['span'];m4_diagnostic.append({'filename':name,'same_saved_png_sha256_as_M4_FP32':m4['prediction_sha256']==m['prediction_sha256'],'psnr_y_db_minus_M4':metrics['psnr_y_db']-m4['psnr_y_db'],'ssim_y_minus_M4':metrics['ssim_y']-m4['ssim_y']})
  raw=[r['measurement'] for r in rows];exported_summary=load(export/'quality/summary.json');mean={k:sum(r['audited_quality'][k] for r in rows)/100 for k in ('psnr_y_db','ssim_y','lpips')}
  summary={'cohort':'full100','variant':'span_t4_'+precision,'pairs':100,'hardware':'Tesla T4','precision':precision,'mean':mean,'median_of_image_medians_ms':statistics.median(r['median_latency_ms'] for r in raw),'raw_timings':500,'warmups_per_image':2,'measured_forwards_per_image':5,'peak_allocated_bytes':max(max(m['allocated_bytes_per_forward']) for m in raw),'peak_reserved_bytes':max(max(m['reserved_bytes_per_forward']) for m in raw),'footprint':config['footprint'],'checkpoint_file_bytes':config['checkpoint_file_bytes'],'timing_scope':config['timing_scope'],'memory_scope':config['memory_scope'],'comparison_limit':config['comparison_limit'],'saved_RGB_PNG_HR_scoring':True,'lpips_identity_max_abs':max(abs(v) for v in le['identity_distances']),'same_LPIPS_protocol_and_weights_as_previous_evidence':True,'aggregate_local_minus_export':{k:mean[k]-exported_summary['means'][k] for k in ('psnr_y_db','ssim_y')},'max_abs_per_image_local_minus_export':{k:max([abs(r['local_minus_export']) for r in diff if r['metric']==k] or [0]) for k in ('psnr_y_db','ssim_y')},'missing_measurements':[],'structural_audit_passed':structural['passed'],'archive_sha256':receipt['archive_sha256'],'model_independently_reconstructed':False,'no_model_rerun':True}
  for n in ['config.json','quality/summary.json']:
   shutil.copy2(export/n,out/('exported_summary.json' if n.startswith('quality/') else n))
  for f in export.glob('environment_*.json'):shutil.copy2(f,out/f.name)
  (out/'per_image.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows))
  write(out/'summary.json',summary);write(out/'discrepancies.json',diff)
  write(out/'m4_output_diagnostic.json',{'comparison':'Separate M4 FP32 run; differences diagnostic only, no assumed output equality or proven cause','identical_saved_PNGs':sum(r['same_saved_png_sha256_as_M4_FP32'] for r in m4_diagnostic),'pairs':100,'per_image':m4_diagnostic})
  write(out/'structural_audit.json',{k:v for k,v in structural.items() if k!='archive'})
  case_id='span_t4/'+precision;ids={'code':source_sid,'environment':env_sid,'metrics':metric_sid,'local_audit_source':audit_sid}
  original_zip={'file_name':archive.name,'sha256':receipt['archive_sha256'],'bytes':receipt['archive_bytes']}
  write(out/'provenance.json',{'case_id':case_id,'snapshot_ids':ids,'original_zip':original_zip,'availability':'PRIVATE local archive; owner-provided copy needed, NOT publicly downloadable','public_download_url':None,'local_score_environments':metric_sid,'import_receipt_sha256':sha(root/precision/'import_receipt.json')})
  index['cases'][case_id]={'kind':'span_t4_export','cohort':'full100','variant':precision,'pairs':100,'compact_directory':str(out.relative_to(TEAM)),'local_archive_id':archive_id,'external_export_directory':precision+'/original_export','snapshot_ids':ids,'original_zip':original_zip,'compact_files_sha256':{f.name:sha(f) for f in out.iterdir() if f.is_file()},'public_download_url':None,'availability':'private local evidence; NOT publicly downloadable'}
  index['path_mappings'].append({'repo_prefix':str(out.relative_to(TEAM))+'/predictions','local_archive_id':archive_id,'archive_relative_path':precision+'/original_export/predictions','files':100,'bytes':sum(f.stat().st_size for f in (export/'predictions').iterdir()),'tree_sha256':canonical({f.name:sha(f) for f in (export/'predictions').iterdir()})})
  index['pending_imports'].pop(case_id,None);registry['original_zips'][case_id]=str(archive);new_reports[precision]=summary
 registry['archives'][archive_id]=str(root)
 # Existing metadata was backed up by the import step. Preserve every old case and snapshot.
 for path,value in [(TEAM/'results/artifact_index.json',index),(TEAM/index['snapshot_index'],snapshots),(PROJECT/'evidence_archive/local_registry.json',registry)]:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
 write(TEAM/'results/span_t4_final100/audit_summary.json',{'passed':True,'variants':new_reports,'predictions':200,'raw_timings':1000,'same_lpips_protocol_and_weights':True,'no_model_reruns':True})
 # New consolidated tables preserve the old OSEDiff-only table and M4 source results unchanged.
 table=[]
 for r in csv.DictReader((TEAM/'results/osediff_audited_quality_efficiency.csv').open()):
  src='results/'+('osediff_final100' if r['cohort']=='full100' else 'osediff_combined_pilot10')+'/'+r['variant']+'/summary.json'
  s=load(TEAM/src)
  sid=index['cases'][r['cohort']+'/'+r['variant']]['snapshot_ids']['experiment']
  experiment=load(TEAM/snapshots[sid]['repo_directory']/'experiment.json')
  table.append({'run_id':r['cohort']+'/osediff_'+r['variant'],'cohort':r['cohort'],'method':'OSEDiff '+r['variant'],'pairs':int(r['pairs']),'hardware':'Tesla T4','backend':'CUDA','precision':'FP16','reference':'paired HR saved RGB PNG','psnr_y_db':float(r['psnr_y_db']),'ssim_y':float(r['ssim_y']),'lpips':float(r['lpips']),'median_of_image_medians_ms':float(r['median_of_image_medians_ms']),'warmups':2,'repeats':5,'model_tensor_bytes':int(r['model_tensor_bytes']),'unet_tensor_bytes':int(r['unet_tensor_bytes']),'parameter_count':None,'checkpoint_file_bytes':None,'peak_allocated_bytes':int(r['peak_allocated_bytes']),'peak_reserved_bytes':int(r['peak_reserved_bytes']),'packed_layers':int(r['packed_layers']),'memory_scope':experiment['memory_scope'],'timing_scope':experiment['timing_scope'],'source_summary':src})
 m4=load(TEAM/'results/realsr_final100/audited_summary.json');m4e=load(TEAM/'results/realsr_final100/environment.json')
 for method in ('bicubic','span'):
  isspan=method=='span';table.append({'run_id':'full100/'+method+'_m4','cohort':'full100','method':('SPAN' if isspan else 'PIL bicubic'),'pairs':100,'hardware':'Apple M4','backend':('MPS' if isspan else 'CPU/Pillow '+m4e['pillow_version']),'precision':('FP32' if isspan else 'RGB uint8 PIL'),'reference':'paired HR saved RGB PNG',**m4['quality_mean'][method],'median_of_image_medians_ms':m4['span_median_of_image_medians_ms'] if isspan else None,'warmups':5 if isspan else None,'repeats':30 if isspan else None,'model_tensor_bytes':m4['footprint']['unique_parameter_buffer_logical_bytes'] if isspan else None,'unet_tensor_bytes':None,'parameter_count':m4['footprint']['parameter_count'] if isspan else None,'checkpoint_file_bytes':m4['checkpoint_file_bytes'] if isspan else None,'peak_allocated_bytes':None,'peak_reserved_bytes':None,'packed_layers':0,'memory_scope':'Peak GPU memory unavailable; logical tensor bytes are not allocator peaks' if isspan else 'Not measured; interpolation baseline','timing_scope':m4e['timing']['scope'] if isspan else 'Not benchmarked','source_summary':'results/realsr_final100/audited_summary.json'})
 for precision,s in new_reports.items():
  table.append({'run_id':'full100/span_t4_'+precision,'cohort':'full100','method':'SPAN','pairs':100,'hardware':'Tesla T4','backend':'CUDA','precision':precision.upper(),'reference':'paired HR saved RGB PNG',**s['mean'],'median_of_image_medians_ms':s['median_of_image_medians_ms'],'warmups':2,'repeats':5,'model_tensor_bytes':s['footprint']['unique_parameter_buffer_logical_bytes'],'unet_tensor_bytes':None,'parameter_count':s['footprint']['parameter_count'],'checkpoint_file_bytes':s['checkpoint_file_bytes'],'peak_allocated_bytes':s['peak_allocated_bytes'],'peak_reserved_bytes':s['peak_reserved_bytes'],'packed_layers':0,'memory_scope':s['memory_scope'],'timing_scope':s['timing_scope'],'source_summary':'results/span_t4_final100/'+precision+'/summary.json'})
 metadata={'protocol':'Shared PSNR-Y/SSIM-Y from saved uint8 RGB PNGs; pinned definitions in docs/evaluation_protocol.md. LPIPS CPU AlexNet-v0.1 / RGB[-1,1], no crop/resize; same existing weights. Arithmetic mean of per-image quality; latency median of image medians.','missing_values':'JSON null / CSV N/A mean unavailable, not zero.','comparison_limits':['M4 and T4 are different hardware and repeat protocols; no controlled cross-hardware speedup.','T4 SPAN FP32 versus OSEDiff FP16 is not precision matched.','T4 SPAN FP16 and OSEDiff FP16 labels do not establish identical internal arithmetic or timing/pipeline scopes.','SPAN CUDA peaks are standalone; OSEDiff peaks include RAM/diffusion/text/VAE pipeline. Do not compare them as identical measurement scopes.','Pilot10 is distinct from full100; baseline-agreement demo metrics are excluded.'],'rows':table}
 write(TEAM/'results/consolidated_quality_efficiency.json',metadata)
 fields=list(table[0]);output=io.StringIO();writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows({k:('N/A' if v is None else v) for k,v in r.items()} for r in table)
 (TEAM/'results/consolidated_quality_efficiency.csv').write_text(output.getvalue())
 lines=['# Audited quality and efficiency','',metadata['protocol'],'','N/A means unavailable. Historical demo/baseline-agreement scores are excluded.','','| Run | Pairs | Hardware | Precision | PSNR-Y dB | SSIM-Y | LPIPS | Median ms |','|---|---:|---|---|---:|---:|---:|---:|']
 for r in table:lines.append(f"| {r['run_id']} | {r['pairs']} | {r['hardware']} | {r['precision']} | {r['psnr_y_db']:.6f} | {r['ssim_y']:.6f} | {r['lpips']:.6f} | "+('N/A' if r['median_of_image_medians_ms'] is None else f"{r['median_of_image_medians_ms']:.6f}")+' |')
 lines+=['']+['- '+v for v in metadata['comparison_limits']]+['','See CSV/JSON for raw bytes, warmups/repeats, measurement scopes and evidence paths. PNGs and original exports remain in private local archives, not public download links.']
 (TEAM/'results/consolidated_quality_efficiency.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(new_reports,indent=2))
if __name__=='__main__':main()
