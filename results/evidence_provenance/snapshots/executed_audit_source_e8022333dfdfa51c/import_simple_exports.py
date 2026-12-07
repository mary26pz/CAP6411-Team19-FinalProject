"""Safely import completed simple Colab exports and audit stored evidence (no inference)."""
import hashlib,json,math,re,stat,statistics,zipfile
from pathlib import Path,PurePosixPath
from PIL import Image
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent
TAGS=['original','packed_int8','pruned5','pruned10','pruned20','combined5','combined10','combined20']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def put(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),p;p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def main():
    groups=[('full100',TAGS,'osediff_final100'),('pilot10',['combined5','combined10','combined20'],'osediff_combined_pilot10')]
    jobs=[]
    # Validate EVERY archive path/size/CRC before extracting anything.
    for cohort,tags,dirname in groups:
        for tag in tags:
            matches=list(PROJECT.glob(cohort+'_'+tag+'_*.zip'));assert len(matches)==1,(cohort,tag,matches)
            archive=matches[0]
            with zipfile.ZipFile(archive) as z:
                seen=set();total=0;assert z.testzip() is None
                for info in z.infolist():
                    n=PurePosixPath(info.filename);key=str(n).casefold()
                    assert not n.is_absolute() and '..' not in n.parts and '\\' not in info.filename and not stat.S_ISLNK(info.external_attr>>16)
                    assert key not in seen;seen.add(key);total+=info.file_size
                    assert info.file_size<=100*1024**2
                assert len(seen)<10000 and total<2*1024**3
            dest=TEAM/'results'/dirname/tag/'original_export';assert not dest.exists(),dest
            jobs.append((cohort,tag,archive,dest))
    for cohort,tag,archive,dest in jobs:
        dest.mkdir(parents=True)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.is_dir() or '__pycache__' in PurePosixPath(info.filename).parts:continue
                f=dest/info.filename;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(z.read(info));assert digest(f)==hashlib.sha256(z.read(info)).hexdigest()
        put(dest.parent/'import_receipt.json',{'original_archive':str(archive),'archive_sha256':digest(archive),'archive_bytes':archive.stat().st_size,'files_sha256':{str(f.relative_to(dest)):digest(f) for f in dest.rglob('*') if f.is_file()},'excluded':'__pycache__','original_preserved':True})
    original=next(d for c,t,a,d in jobs if c=='full100' and t=='original');original_model=load(original/'model.json');orig_prompts={p.name:load(p)['prompt'] for p in []}
    original_manifest=load(TEAM/'manifests/realsr_full100.json')
    for pair in original_manifest['pairs']:orig_prompts[pair['filename']]=load(original/'measurements'/(pair['filename']+'.json'))['prompt']
    known=load(TEAM/'results/osediff_pruning_paired10/prepared_sources/reference/prompts.json')
    reports=[];all_config=[];model_states={}
    for cohort,tag,archive,d in jobs:
        errors=[];warnings=[]
        def check(condition,message):
            if not condition:errors.append(message)
        manifest_path=TEAM/'manifests'/('realsr_'+cohort+'.json');manifest=load(manifest_path);pairs=manifest['pairs'];names={p['filename'] for p in pairs};model=load(d/'model.json');config=load(d/'experiment.json');summary=load(d/'quality/summary.json');all_config.append(digest(d/'experiment.json'))
        check((d/'code/manifests'/manifest_path.name).read_bytes()==manifest_path.read_bytes(),'Frozen manifest bytes differ')
        check(config['manifest_sha256'][cohort]==digest(manifest_path),'Manifest config hash differs')
        check(config['upstream_commit']=='cdd3b7b04850fa9bb7faf8f2187edd279cc96507' and config['combined_commit']=='1768444c245a969334c80ff981fba32cc2a0b525','Source pins differ')
        for n,h in config['package_sha256'].items():check((d/'code'/n).is_file() and digest(d/'code'/n)==h,'Code snapshot hash mismatch: '+n)
        check(load(d/'code/checksums.json')==config['package_sha256'],'Code checksum inventory differs')
        for n,h in config['runtime_source_sha256'].items():check((d/'runtime_source'/n).is_file() and digest(d/'runtime_source'/n)==h,'Runtime source hash mismatch: '+n)
        for n in ['source/updated_osediff.py','source/pruning/feed_forward_pruning.py','source/quantization/weight_packing.py']:
            check((d/'code'/n).read_bytes()==(TEAM/'docs/persistent_sources/1768444c245a969334c80ff981fba32cc2a0b525'/n.removeprefix('source/')).read_bytes(),'Reviewed algorithm differs: '+n)
        check((d/'code/scripts/evaluation_metrics.py').read_bytes()==(TEAM/'scripts/evaluation_metrics.py').read_bytes(),'Metric definitions differ')
        old_assets=load(TEAM/'results/osediff_paired10/environment.json')['model_file_sha256']
        for n,h in old_assets.items():
            if '/.cache/' in n or n.endswith('osediff_face.pkl'):continue
            check(config['asset_sha256'].get(n.removeprefix('preset/models/'))==h,'Recorded model hash differs: '+n)
        check(config['protocol']=={'seed':42,'precision':'fp16','merge_lora':True,'upscale':4,'process_size':512,'align_method':'adain','warmup':2,'repeats':5,'alignment':32,'region':'all','rng_reset':'before every caption and every warmup/measured forward'},'Protocol differs')
        envfiles=list(d.glob('environment_*.json'));check(bool(envfiles),'Missing environment snapshot')
        for f in envfiles:
            env=load(f);check(env['inspection']['python']=='3.10.22' and 'T4' in env['inspection']['gpu'],'Environment not established Python/T4')
            check(env['inspection']['packages']==config['core_environment']['packages'],'Environment core packages differ')
        check(load(d/'tokenizer_validation.json')['passed'] and load(d/'tokenizer_validation.json')['offline'],'Missing offline tokenizer proof')
        ratio=0 if tag in ('original','packed_int8') else int(''.join(x for x in tag if x.isdigit()))/100;pack=tag=='packed_int8' or tag.startswith('combined')
        check(model['cohort']==cohort and model['variant']==tag and model['ratio']==ratio and model['pack']==pack,'Variant labels/config differ')
        expected_order=['merge_lora']+(['structural_pruning'] if ratio else [])+(['INT8_packing'] if pack else [])+['scale_compatibility','inference']
        check(model['operation_order']==expected_order,'Compression operation order differs')
        widths=load(d/'code/reference/expected_ffn_widths.json');actual=model['compression']['ffn_widths'];check(set(widths)==set(actual) and len(actual)==16,'FFN inventory differs')
        for n,w in widths.items():
            expected=w if ratio==0 else max(32,(int(w*(1-ratio))//32)*32)
            check(actual[n]['hidden']==expected and actual[n]['gate_output']==2*expected,'Unexpected FFN width: '+n)
        q=model['compression']['quantization']
        if pack:
            ref=load(d/'code/reference/expected_packing.json');check(q['layers']==216 and q['layer_names']==ref['layer_names'],'Packing layer count/names differ')
            check(len(set(q['layer_names']))==216,'Duplicate packed names')
            for n in widths:
                check(n+'.net.0.proj' in q['layer_names'] and n+'.net.2' in q['layer_names'],'Pruned FFN not packed: '+n)
            reduction=q['selected_before_bytes']-q['selected_after_bytes'];check(reduction>0 and model['model_bytes_before_pack']-model['model_tensor_bytes']==reduction,'Packed logical byte delta differs')
            check(model['compression']['unet_bytes_before_pack']-model['unet_tensor_bytes']==reduction,'Packed UNet bytes differ')
        else:check(q is None and model['model_bytes_before_pack']==model['model_tensor_bytes'],'Unexpected packing')
        if ratio:
            check(bool(model['pruning']),'Pruning evidence missing')
            check(model['pruning']['before']==original_model['compression']['ffn_widths'],'Pruning baseline widths differ')
            check(model['pruning']['after']==actual,'Post-pruning widths differ')
            check(model['pruning']['before_unet_bytes']==2*original_model['unet_tensor_bytes'],'Pre-pruning FP32 byte scope differs')
            check(model['pruning']['after_unet_bytes']==2*model['compression']['unet_bytes_before_pack'],'Post-pruning FP32/FP16 byte conversion differs')
        compatibility=model['compression']['scale_compatibility'];check(compatibility['parameter_identities_and_storage_unchanged'] and compatibility['logical_bytes_before']==compatibility['logical_bytes_after'],'Scale adapter changed parameters/bytes')
        check(bool(re.fullmatch('[a-f0-9]{64}',model['model_state_sha256'])),'Missing model-state hash')
        model_states.setdefault(tag,{})[cohort]=model['model_state_sha256']
        for sub,suffix in [('predictions','.png'),('measurements','.png.json'),('complete','.png.json')]:
            expected=names if sub=='predictions' else {n+'.json' for n in names};check({f.name for f in (d/sub).glob('*') if f.is_file()}==expected,'Filename inventory differs: '+sub)
        timings=[];per_image=[];prompt_mismatches=[]
        for pair in pairs:
            n=pair['filename'];pred=d/'predictions'/n;raw=d/'measurements'/(n+'.json');receipt=load(d/'complete'/(n+'.json'));m=load(raw)
            with Image.open(pred) as im:check(im.mode=='RGB' and im.size==(512,512) and im.format=='PNG','Prediction dimensions/mode differ: '+n);im.verify()
            h=digest(pred);key=canonical({'experiment':digest(d/'experiment.json'),'model':canonical(model),'pair':pair,'cohort':cohort,'variant':tag})
            check(receipt['filename']==n and receipt['identity']==m['identity']==key,'Image identity differs: '+n)
            check(receipt['prediction_sha256']==m['prediction_sha256']==h and receipt['measurement_sha256']==digest(raw),'Prediction/raw hash differs: '+n)
            check(m['input_lr_sha256']==pair['lr']['sha256'] and m['input_hr_sha256']==pair['hr']['sha256'],'Input pair hash differs: '+n)
            for kind in ('lr','hr'):check(digest(PROJECT/'data/realsr_osediff'/pair[kind]['path'])==pair[kind]['sha256'],'Local input differs: '+n)
            check(m['seed']==42 and m['warmup']==2 and m['repeats']==5 and m['precision']=='fp16' and m['input_shape']==[1,3,512,512],'Per-image protocol differs: '+n)
            ts=m['latency_ms'];check(len(ts)==5 and all(math.isfinite(v) and v>0 for v in ts),'Invalid timings: '+n);check(m['median_latency_ms']==statistics.median(ts),'Median timing differs: '+n);timings.extend(ts)
            for k in ('allocated_bytes_per_forward','reserved_bytes_per_forward'):check(len(m[k])==5 and all(isinstance(v,int) and v>0 for v in m[k]),'Missing memory measurements: '+n)
            check(all(r>=a for a,r in zip(m['allocated_bytes_per_forward'],m['reserved_bytes_per_forward'])),'Reserved less than allocated: '+n)
            if m['prompt']!=orig_prompts[n] or (n in known and m['prompt']!=known[n]):prompt_mismatches.append(n)
            quality=load(d/'quality'/n.replace('.png','.json'));check(quality['filename']==n and quality['prediction_sha256']==h and quality['hr_sha256']==pair['hr']['sha256'],'Exported quality identity differs: '+n)
            check(quality['metric_source_sha256']==digest(TEAM/'scripts/evaluation_metrics.py'),'Exported metric source differs: '+n)
            per_image.append({'filename':n,'prediction_sha256':h,'median_latency_ms':m['median_latency_ms']})
        check(not prompt_mismatches,'Prompt mismatches: '+','.join(prompt_mismatches))
        check(summary['experiment_sha256']==digest(d/'experiment.json') and summary['model_sha256']==digest(d/'model.json') and summary['pairs']==len(pairs),'Summary provenance differs')
        latency=statistics.median(x['median_latency_ms'] for x in per_image);check(latency==summary['median_of_image_medians_ms'],'Summary latency differs')
        memory={k:max(max(load(d/'measurements'/(p['filename']+'.json'))[k+'_bytes_per_forward']) for p in pairs) for k in ('allocated','reserved')}
        for k in memory:check(memory[k]==summary['peak_'+k+'_bytes'],'Summary memory differs: '+k)
        warnings.append('Recorded model-state SHA validated for format/consistency, not independently reconstructed without running/loading OSEDiff.')
        report={'cohort':cohort,'variant':tag,'archive':str(archive),'archive_sha256':digest(archive),'predictions':len(per_image),'timings':len(timings),'median_of_image_medians_ms':latency,'model_tensor_bytes':model['model_tensor_bytes'],'unet_tensor_bytes':model['unet_tensor_bytes'],'peak_allocated_bytes':memory['allocated'],'peak_reserved_bytes':memory['reserved'],'packed_layers':q['layers'] if q else 0,'prompt_mismatches':prompt_mismatches,'errors':errors,'limitations':warnings,'structural_audit_passed':not errors}
        put(d.parent/'structural_audit.json',report);reports.append(report);print(cohort,tag,'images',len(per_image),'timings',len(timings),'errors',len(errors),flush=True)
    totals={'full100_predictions':sum(r['predictions'] for r in reports if r['cohort']=='full100'),'full100_timings':sum(r['timings'] for r in reports if r['cohort']=='full100'),'combined_pilot_predictions':sum(r['predictions'] for r in reports if r['cohort']=='pilot10'),'combined_pilot_timings':sum(r['timings'] for r in reports if r['cohort']=='pilot10')}
    report={'exports':reports,'totals':totals,'same_experiment_config_across_all_exports':len(set(all_config))==1,'model_state_hashes':model_states,'all_structural_audits_passed':all(r['structural_audit_passed'] for r in reports),'quality_recomputation':'pending','lpips':'pending','original_exports_preserved':True,'no_inference_rerun':True}
    put(TEAM/'results/osediff_simple_import_audit.json',report);print(json.dumps(totals))
if __name__=='__main__':main()
