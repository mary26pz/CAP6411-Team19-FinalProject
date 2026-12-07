"""CPU-only compatibility/resume tests using copies of actual archived evidence.

Copies gain explicitly synthetic new-format provenance fields/receipts for
controller tests; this does not assert the cleaned runner produced those timings.
No GPU inference, checkpoint loading or external-environment installation occurs.
"""
import ast,contextlib,copy,io,json,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
import torch
from merged_scale_compat import accept_merged_scale
from pruning_evidence import sha,load,inventory,write_new,validate_variant
import pruning_workflow as pw

TEAM=Path(__file__).resolve().parents[1]

def main():
    evidence=TEAM/'results/osediff_pruning_paired10'
    before=load(evidence/'audit/import_record.json');checks=[]
    # Numerically compare scale acceptance with ordinary linear and the archived fix.
    tree=ast.parse((evidence/'pruning_paired_runner_used.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MergedScaleLinear')
    ns={'torch':torch};exec(compile(ast.Module(body=[cls],type_ignores=[]),'archived_scale_fix','exec'),ns)
    for dtype in [torch.float32,torch.float64]:
        model=torch.nn.Module();model.net=torch.nn.ModuleList([torch.nn.Module(),torch.nn.Dropout(0),torch.nn.Linear(16,8,dtype=dtype)])
        model.net[0].proj=torch.nn.Linear(16,32,dtype=dtype)
        ids=[(id(p),p.data_ptr(),p.numel()*p.element_size()) for p in model.parameters()]
        values={n:p.clone() for n,p in model.named_parameters()}
        sample=torch.randn(3,16,dtype=dtype)
        expected=model.net[2](sample).clone();proj_expected=model.net[0].proj(sample).clone()
        report=accept_merged_scale(model,merged_lora=True)
        assert report['parameter_identities_and_storage_unchanged']
        assert ids==[(id(p),p.data_ptr(),p.numel()*p.element_size()) for p in model.parameters()]
        assert all(torch.equal(values[n],p) for n,p in model.named_parameters())
        archived=ns['MergedScaleLinear'](16,8,dtype=dtype);archived.load_state_dict(model.net[2].state_dict())
        for scale in [0.,.3,1.,2.]:
            assert torch.equal(model.net[2](sample,scale),expected)
            assert torch.equal(model.net[0].proj(sample,scale=scale),proj_expected)
            assert torch.equal(archived(sample,scale),model.net[2](sample,scale))
        try:accept_merged_scale(model,merged_lora=False)
        except ValueError:pass
        else:raise AssertionError('Unmerged LoRA must be rejected')
    checks.append('scale positional/keyword acceptance matches archived fix and ordinary linear for FP32/FP64; parameter ids/storage/values/logical bytes unchanged; unmerged rejected')
    with tempfile.TemporaryDirectory(prefix='pruning_cleanup_test_') as temporary:
        temp=Path(temporary).resolve();addon=temp/'addon'
        with zipfile.ZipFile(TEAM.parent/'osediff_pruning_addon.zip') as z:
            assert z.testzip() is None;z.extractall(addon)
            for n,h in load(addon/'checksums.json').items():assert sha(addon/n)==h
        root=temp/'copied_run';root.mkdir();executed=root/'executed';shutil.copytree(addon,executed)
        shutil.copy2(executed/'scripts/pruning_paired_runner.py',root/'pruning_paired_runner_used.py')
        bundle=temp/'bundle'
        manifest=load(executed/'manifests/realsr_pilot10.json')
        for pair in manifest['pairs']:
            for kind in ('lr','hr'):
                rel=pair[kind]['path'];p=bundle/'data'/rel;p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(TEAM.parent/'data/realsr_osediff'/rel,p)
        repo=temp/'repo';repo.mkdir()
        config={'schema_version':2,'actual_output_path':str(root),'fresh_output':str(root),'protocol':pw.PROTOCOL,'pruning_commit':pw.PIN,
                'repo':str(repo),'python':str(Path(sys.executable).absolute()),'bundle':str(bundle),
                'executed_sha256':inventory(executed),'manifest_sha256':sha(executed/'manifests/realsr_pilot10.json')}
        write_new(root/'config.json',config)
        for percent in [0,5,10,20]:
            tag=f'pruned_{percent}';shutil.copytree(evidence/tag,root/tag)
            d=load(evidence/(tag+'_metrics.json'))
            d.update(runner_sha256=sha(executed/'scripts/pruning_paired_runner.py'),
                     compatibility_module_sha256=sha(executed/'scripts/merged_scale_compat.py'),
                     manifest_sha256=config['manifest_sha256'],reference_prompts_sha256=sha(executed/'reference/prompts.json'),
                     actual_output_path=str(root/tag),test_fixture_note='Copied actual data; new-format provenance backfilled only for controller tests, not execution evidence')
            for suffix in ['_metrics.json','_raw_metrics.json']:write_new(root/(tag+suffix),d)
            (root/(tag+'.log')).write_text('TEST FIXTURE: archived completed evidence; no GPU rerun\n')
            files={str(p.relative_to(root)):sha(p) for p in (root/tag).rglob('*') if p.is_file()}
            files.update({tag+s:sha(root/(tag+s)) for s in ['_metrics.json','_raw_metrics.json','.log']})
            write_new(root/(tag+'_complete.json'),{'config_sha256':sha(root/'config.json'),'runner_sha256':sha(executed/'scripts/pruning_paired_runner.py'),
                                                'executed_sha256':inventory(executed),'files_sha256':files})
        shutil.copytree(evidence/'shared_quality',root/'shared_quality')
        (root/'scoring.log').write_text('Test fixture scoring log; no scoring rerun\n')
        write_new(root/'scoring_complete.json',{'config_sha256':sha(root/'config.json'),'files_sha256':inventory(root/'shared_quality')})
        workflow=pw.Workflow(root,addon,bundle,repo,sys.executable,'resume')
        workflow.validate_resume();workflow.ready=True  # Unit-test completed reuse; no runtime/preflight inference is simulated.
        original=pw.run_logged
        def forbid(*args,**kwargs):raise AssertionError('Resume attempted subprocess/GPU work')
        pw.run_logged=forbid
        for percent in [0,5,10,20]:assert workflow.variant(percent)['ratio']==percent/100
        assert workflow.score()['pairs']==10
        pw.run_logged=original
        checks.append('explicit resume reuses all four validated copied variants and scoring without invoking a subprocess; all percentages return results')
        def must_reject(label,change,restore):
            try:
                change()
                try:workflow.validate_resume()
                except (AssertionError,RuntimeError,KeyError,FileNotFoundError,ValueError):checks.append('resume rejects '+label)
                else:raise AssertionError('Did not reject '+label)
            finally:restore()
        cfg_bytes=(root/'config.json').read_bytes()
        must_reject('config drift',lambda:write_replace(root/'config.json',{**config,'protocol':{**pw.PROTOCOL,'seed':43}}),lambda:(root/'config.json').write_bytes(cfg_bytes))
        p=executed/'source/updated_osediff.py';b=p.read_bytes()
        must_reject('source mutation',lambda:p.write_bytes(b+b'\n# tamper\n'),lambda:p.write_bytes(b))
        p=root/'pruned_5'/workflow.names[0];b=p.read_bytes()
        must_reject('prediction mutation',lambda:p.write_bytes(b+b'tamper'),lambda:p.write_bytes(b))
        receipt=root/'pruned_10_complete.json';b=receipt.read_bytes()
        must_reject('unsealed/partial completed directory',lambda:receipt.unlink(),lambda:receipt.write_bytes(b))
        partial=root/'smoke_5';must_reject('failed partial stage',lambda:partial.mkdir(),lambda:partial.rmdir())
        p=root/'pruned_20_metrics.json';b=p.read_bytes();d=load(p);d['images'][0]['latency_ms'][0]=-1
        must_reject('modified raw measurements',lambda:write_replace(p,d),lambda:p.write_bytes(b))
        # Semantic check independently rejects bad timings even without the receipt guard.
        p=root/'pruned_20_metrics.json';b=p.read_bytes();write_replace(p,d)
        try:
            try:validate_variant(root/'pruned_20',p,workflow.names,workflow.prompts,workflow.sources,workflow.runner)
            except AssertionError:checks.append('semantic validation rejects negative timing independently of checksum')
            else:raise AssertionError('Bad timing accepted')
        finally:p.write_bytes(b)
        score_receipt=root/'scoring_complete.json';saved=score_receipt.read_bytes()
        must_reject('partial scoring stage',lambda:score_receipt.unlink(),lambda:score_receipt.write_bytes(saved))
        workflow.validate_resume()
        stderr=io.StringIO();log=temp/'failure.log'
        with contextlib.redirect_stderr(stderr):
            try:pw.run_logged([sys.executable,'-c',"raise RuntimeError('ACTUAL_ERROR_TAIL_SENTINEL')"],log,temp)
            except subprocess.CalledProcessError:pass
            else:raise AssertionError('Expected subprocess failure')
        assert 'ACTUAL_ERROR_TAIL_SENTINEL' in stderr.getvalue() and 'Traceback' in stderr.getvalue() and log.exists()
        try:pw.run_logged([sys.executable,'-c','pass'],log,temp)
        except FileExistsError:pass
        else:raise AssertionError('Log overwritten')
        checks.append('failure shows actual traceback tail; full log preserved and overwrite refused')
        # Export copied completed evidence: captured runner/sources and actual root config must be present.
        archive=workflow.export()
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert json.loads(z.read('config.json'))['actual_output_path']==str(root)
            assert z.read('pruning_paired_runner_used.py')==z.read('executed/scripts/pruning_paired_runner.py')
            assert not any('__pycache__' in n for n in z.namelist())
            inv=json.loads(z.read(next(n for n in z.namelist() if n.startswith('export_inventory_'))))
            import hashlib
            for n,h in inv['files_sha256'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h
        checks.append('copied-evidence export records actual path, executed runner/sources and verified file checksums; no pycache')
    assert all(sha(evidence/n)==h for n,h in before['files_sha256'].items())
    for p in (TEAM/'scripts').glob('*.py'):ast.parse(p.read_text())
    nb=load(TEAM/'notebooks/osediff_paired_pruning.ipynb')
    for c in nb['cells']:
        if c['cell_type']=='code':ast.parse(''.join(c['source']));assert c['execution_count'] is None and c['outputs']==[]
    checks.append('all script/notebook syntax valid; imported original evidence byte-identical')
    result={'passed':True,'checks':checks,'torch':torch.__version__,'device':'CPU','gpu_inference_rerun':False,
            'fixture_limit':'Resume tests use temporary copies of real archived predictions/measurements with explicit new-schema provenance fixtures. They do not claim cleaned-run GPU execution.',
            'cleaned_notebook_rerun_end_to_end':False}
    target=TEAM/'results'/('pruning_cleanup_validation.json' if len(sys.argv)<2 else sys.argv[1]);assert not target.exists();write_new(target,result)
    print(json.dumps(result,indent=2))

def write_replace(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
if __name__=='__main__':main()
