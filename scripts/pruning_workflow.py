"""One pruning path: preflight -> smoke -> pilot -> shared scoring -> export.

New runs are immutable snapshots. Resume reuses only sealed, validated completed
stages. Failed/partial stages are preserved and require a new run, never deletion.
"""
import argparse,json,math,shutil,statistics,subprocess,sys,time,uuid,zipfile
from pathlib import Path
from pruning_evidence import sha,load,inventory,write_new,dataset_check,validate_variant,compare_pixels

PIN='39dc0715b260a748f0c7bde7289a3a95776cb6e4'
PROTOCOL={'seed':42,'precision':'fp16','merge_lora':True,'upscale':4,'process_size':512,'align_method':'adain',
          'warmup':2,'repeats':5,'alignment':32,'region':'all','ratios':[0,.05,.1,.2],'combined_compression':False}


def run_logged(cmd,log,cwd):
    """Capture both streams, preserve log on failure, display actual traceback tail."""
    log=Path(log)
    with log.open('x') as f:
        process=subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=f,stderr=subprocess.STDOUT,text=True)
    if process.returncode:
        tail='\n'.join(log.read_text(errors='replace').splitlines()[-60:])
        print(f'Command failed ({process.returncode}); full log: {log}\n{tail}',file=sys.stderr)
        raise subprocess.CalledProcessError(process.returncode,[str(x) for x in cmd],output=tail)
    return process


class Workflow:
    def __init__(self,root,addon,bundle,repo,python,mode):
        self.root=Path(root).resolve();self.addon=Path(addon).resolve();self.bundle=Path(bundle).resolve()
        self.repo=Path(repo).resolve();self.python=Path(python).absolute();self.mode=mode
        assert mode in ('new','resume')
        self.executed=self.root/'executed';self.cfg_path=self.root/'config.json'

    def _check_config(self):
        c=load(self.cfg_path)
        assert c['schema_version']==2 and c['actual_output_path']==str(self.root),'Wrong/moved run path'
        assert c['protocol']==PROTOCOL and c['pruning_commit']==PIN
        assert c['repo']==str(self.repo) and c['python']==str(self.python) and c['bundle']==str(self.bundle)
        assert c['executed_sha256']==inventory(self.executed)==inventory(self.addon),'Code/source snapshot drift'
        assert sha(self.executed/'scripts/pruning_paired_runner.py')==sha(self.root/'pruning_paired_runner_used.py')
        m=dataset_check(self.executed/'manifests/realsr_pilot10.json',self.bundle/'data',exact=True)
        assert sha(self.executed/'manifests/realsr_pilot10.json')==c['manifest_sha256']
        self.config=c;self.names=sorted(p['filename'] for p in m['pairs'])
        self.prompts=load(self.executed/'reference/prompts.json')
        self.sources=self.executed/'source';self.runner=self.executed/'scripts/pruning_paired_runner.py'
        return c

    def _receipt(self,tag):
        return self.root/(tag+'_complete.json')

    def _check_receipt(self,tag,percent,smoke=False):
        receipt=load(self._receipt(tag))
        assert receipt['config_sha256']==sha(self.cfg_path)
        assert receipt['runner_sha256']==sha(self.runner)
        assert receipt['executed_sha256']==inventory(self.executed)
        for rel,h in receipt['files_sha256'].items():
            p=self.root/rel;assert p.resolve().is_relative_to(self.root) and sha(p)==h
        names=self.names[:1] if smoke else self.names
        d=validate_variant(self.root/tag,self.root/(tag+'_metrics.json'),names,self.prompts,self.sources,runner=self.runner)
        assert d['ratio']==percent/100
        assert d['manifest_sha256']==self.config['manifest_sha256']
        assert d['compatibility_module_sha256']==sha(self.executed/'scripts/merged_scale_compat.py')
        assert d['reference_prompts_sha256']==sha(self.executed/'reference/prompts.json')
        assert d['actual_output_path']==str(self.root/tag)
        return d

    def validate_resume(self):
        self._check_config()
        for smoke,values in [(True,(0,5)),(False,(0,5,10,20))]:
            for percent in values:
                tag=('smoke_' if smoke else 'pruned_')+str(percent)
                candidates=[self.root/tag,*[self.root/(tag+s) for s in ('_metrics.json','_raw_metrics.json','_complete.json','.log')]]
                if self._receipt(tag).exists():self._check_receipt(tag,percent,smoke)
                elif any(p.exists() for p in candidates):
                    raise RuntimeError(f'Preserved partial/failed stage {tag}; cannot resume it. Start a new run; do not overwrite or delete evidence.')
        score_parts=[self.root/'shared_quality',self.root/'scoring_complete.json',self.root/'scoring.log']
        if any(p.exists() for p in score_parts):
            if not all(p.exists() for p in score_parts):
                raise RuntimeError('Preserved partial scoring stage; start a new run instead of overwriting it')
            self._validate_scores()

    def prepare(self):
        if self.mode=='new':
            self.root.mkdir(parents=True,exist_ok=False)
            shutil.copytree(self.addon,self.executed,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy2(self.executed/'scripts/pruning_paired_runner.py',self.root/'pruning_paired_runner_used.py')
            write_new(self.cfg_path,{'schema_version':2,'actual_output_path':str(self.root),'fresh_output':str(self.root),
                      'protocol':PROTOCOL,'pruning_commit':PIN,'upstream_commit':'cdd3b7b04850fa9bb7faf8f2187edd279cc96507',
                      'repo':str(self.repo),'python':str(self.python),'bundle':str(self.bundle),
                      'manifest_sha256':sha(self.executed/'manifests/realsr_pilot10.json'),
                      'executed_sha256':inventory(self.executed),'method':'Farhan GEGLU structural pruning, wrapper-only merged-scale compatibility; no quantization'})
        self.validate_resume()
        # Always check actual current runtime/assets before new GPU work, even on resume.
        label='preflight_'+uuid.uuid4().hex[:8]
        run_logged([self.python,'-B',self.executed/'scripts/pruning_preflight.py','--addon',self.executed,
                    '--repo',self.repo,'--bundle',self.bundle,'--report',self.root/(label+'.json')],
                   self.root/(label+'.log'),self.repo)
        self.ready=True
        return self.config

    def variant(self,percent,smoke=False):
        assert getattr(self,'ready',False),'Preflight must pass in this session'
        tag=('smoke_' if smoke else 'pruned_')+str(percent)
        if self._receipt(tag).exists():
            assert self.mode=='resume','Existing result: select explicit resume'
            return self._check_receipt(tag,percent,smoke)
        out=self.root/tag;m=self.root/(tag+'_metrics.json');raw=self.root/(tag+'_raw_metrics.json');log=self.root/(tag+'.log')
        assert not any(p.exists() for p in [out,m,raw,log]),f'Partial stage {tag} preserved; start a new run'
        out.mkdir(exist_ok=False)
        inp=self.bundle/'data/test_LR'/self.names[0] if smoke else self.bundle/'data/test_LR'
        cmd=[self.python,'-B',self.runner,'--source',self.sources,'--reference-prompts',self.executed/'reference/prompts.json',
             '--manifest',self.executed/'manifests/realsr_pilot10.json','--ratio',str(percent/100),'--metrics',raw,
             '--limit','1' if smoke else '10','-i',inp,'-o',out,
             '--osediff_path',self.repo/'preset/models/osediff.pkl','--pretrained_model_name_or_path',self.repo/'preset/models/sd21-base',
             '--ram_ft_path',self.repo/'preset/models/DAPE.pth','--ram_path',self.repo/'preset/models/ram_swin_large_14m.pth',
             '--mixed_precision','fp16','--merge_and_unload_lora','True','--upscale','4','--process_size','512','--align_method','adain',
             '--seed','42','--prune_ffn_ratio',str(percent/100),'--prune_ffn_alignment','32','--prune_ffn_region','all']
        start=time.perf_counter();run_logged(cmd,log,self.repo)
        d=load(raw);d['process_wall_seconds']=time.perf_counter()-start;d['actual_output_path']=str(out)
        names=self.names[:1] if smoke else self.names
        d['prediction_sha256']={n:sha(out/n) for n in names}
        if percent==0:
            historical=load(self.executed/'reference/baseline_hashes.json')
            d['historical_hash_diagnostics']={n:{'historical':historical[n],'fresh':d['prediction_sha256'][n],
                                               'equal':historical[n]==d['prediction_sha256'][n]} for n in names}
            if not smoke and (self.root/'smoke_0'/self.names[0]).exists():
                d['repeat_control_diagnostic']=compare_pixels(self.root/'smoke_0'/self.names[0],out/self.names[0])
        write_new(m,d)
        validate_variant(out,m,names,self.prompts,self.sources,runner=self.runner)
        files={str(p.relative_to(self.root)):sha(p) for p in out.rglob('*') if p.is_file()}
        files.update({p.name:sha(p) for p in [m,raw,log]})
        write_new(self._receipt(tag),{'config_sha256':sha(self.cfg_path),'runner_sha256':sha(self.runner),
                                    'executed_sha256':inventory(self.executed),'files_sha256':files})
        return d  # Unconditional: applies to all percentages.

    def smoke(self):
        d0=self.variant(0,True);d5=self.variant(5,True)
        assert d5['model_tensor_bytes']<d0['model_tensor_bytes']
        p=self.root/'smoke_passed.json'
        value={'passed':True,'scene':self.names[0],'ratios':[0,.05],'control_hashes_are_diagnostic_only':True}
        if p.exists():assert load(p)==value
        else:write_new(p,value)
        return value

    def evaluate(self):
        self._check_receipt('smoke_0',0,True);self._check_receipt('smoke_5',5,True)
        results={p:self.variant(p) for p in (0,5,10,20)}
        assert all(results[p]['model_tensor_bytes']<results[0]['model_tensor_bytes'] for p in (5,10,20))
        summary={str(p):{'median_of_image_medians_ms':statistics.median(r['median_latency_ms'] for r in d['images']),
                        'model_tensor_bytes':d['model_tensor_bytes'],'unet_tensor_bytes':d['unet_tensor_bytes'],
                        'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in d['images']),
                        'peak_reserved_bytes':max(r['peak_reserved_bytes'] for r in d['images'])} for p,d in results.items()}
        target=self.root/'efficiency_summary.json'
        if target.exists():assert load(target)==summary
        else:write_new(target,summary)
        return summary

    def _validate_scores(self):
        seal=load(self.root/'scoring_complete.json');assert seal['config_sha256']==sha(self.cfg_path)
        assert seal['files_sha256']==inventory(self.root/'shared_quality')
        rows=load(self.root/'shared_quality/per_image.json');assert [r['filename'] for r in rows]==self.names
        m=load(self.executed/'manifests/realsr_pilot10.json');hr={p['filename']:p['hr']['sha256'] for p in m['pairs']}
        for row in rows:
            assert row['hr_sha256']==hr[row['filename']]
            for p in (0,5,10,20):
                method=row['methods'][f'pruned_{p}'];assert method['prediction_sha256']==sha(self.root/f'pruned_{p}'/row['filename'])
                assert math.isfinite(method['psnr_y_db']) and 0<=method['ssim_y']<=1.000001
        summary=load(self.root/'shared_quality/summary.json')
        assert summary['pairs']==len(self.names)
        for p in (0,5,10,20):
            for key in ('psnr_y_db','ssim_y'):
                values=[r['methods'][f'pruned_{p}'][key] for r in rows]
                assert abs(summary['means'][f'pruned_{p}'][key]-sum(values)/len(values))<1e-12
        return summary

    def score(self):
        for p in (0,5,10,20):self._check_receipt(f'pruned_{p}',p)
        if (self.root/'shared_quality').exists():
            assert self.mode=='resume';return self._validate_scores()
        cmd=[self.python,'-B',self.executed/'scripts/score_predictions.py','--manifest',self.executed/'manifests/realsr_pilot10.json',
             '--data',self.bundle/'data','--output',self.root/'shared_quality']
        for p in (0,5,10,20):cmd+=['--prediction',f'pruned_{p}='+str(self.root/f'pruned_{p}')]
        run_logged(cmd,self.root/'scoring.log',self.repo)
        write_new(self.root/'scoring_complete.json',{'config_sha256':sha(self.cfg_path),'files_sha256':inventory(self.root/'shared_quality')})
        return self._validate_scores()

    def export(self):
        self.validate_resume();self._validate_scores()
        export_id=uuid.uuid4().hex[:8]
        write_new(self.root/f'export_inventory_{export_id}.json',{'actual_output_path':str(self.root),'files_sha256':inventory(self.root)})
        target=self.root.parent/(self.root.name+'_export_'+export_id+'.zip')
        with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
            for n in inventory(self.root):z.write(self.root/n,n)
        with zipfile.ZipFile(target) as z:assert z.testzip() is None
        return target
