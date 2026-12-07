"""Exercise NEW-stage orchestration with copied outputs and a fake subprocess.
No model execution. Derived test metadata is confined to a temporary directory.
"""
import tempfile,zipfile,shutil,sys,json
from pathlib import Path
import pruning_workflow as pw
from pruning_evidence import load,sha,write_new,inventory
TEAM=Path(__file__).resolve().parents[1]
def main():
 evidence=TEAM/'results/osediff_pruning_paired10';checks=[]
 with tempfile.TemporaryDirectory(prefix='variant_returns_') as t:
  temp=Path(t).resolve();addon=temp/'addon'
  with zipfile.ZipFile(TEAM.parent/'osediff_pruning_addon.zip') as z:z.extractall(addon)
  bundle=temp/'bundle'
  for pair in load(addon/'manifests/realsr_pilot10.json')['pairs']:
   for key in ('lr','hr'):
    rel=pair[key]['path'];p=bundle/'data'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(TEAM.parent/'data/realsr_osediff'/rel,p)
  for percent in (0,5,10,20):
   root=temp/f'new_{percent}';root.mkdir();executed=root/'executed';shutil.copytree(addon,executed)
   shutil.copy2(executed/'scripts/pruning_paired_runner.py',root/'pruning_paired_runner_used.py')
   repo=temp/'repo';repo.mkdir(exist_ok=True)
   c={'schema_version':2,'actual_output_path':str(root),'protocol':pw.PROTOCOL,'pruning_commit':pw.PIN,
      'repo':str(repo),'python':str(Path(sys.executable).absolute()),'bundle':str(bundle),
      'manifest_sha256':sha(executed/'manifests/realsr_pilot10.json'),'executed_sha256':inventory(executed)}
   write_new(root/'config.json',c)
   w=pw.Workflow(root,addon,bundle,repo,sys.executable,'new');w._check_config();w.ready=True
   def fake_run(cmd,log,cwd):
    raw=Path(cmd[cmd.index('--metrics')+1]);out=Path(cmd[cmd.index('-o')+1]);tag=f'pruned_{percent}'
    shutil.copytree(evidence/tag,out,dirs_exist_ok=True)
    d=load(evidence/(tag+'_metrics.json'))
    d.update(runner_sha256=sha(w.runner),compatibility_module_sha256=sha(executed/'scripts/merged_scale_compat.py'),
             manifest_sha256=c['manifest_sha256'],reference_prompts_sha256=sha(executed/'reference/prompts.json'),
             fixture_note='Fake subprocess using copied archived evidence; no GPU execution')
    write_new(raw,d);Path(log).write_text('Simulated subprocess for control-flow validation only\n')
   old=pw.run_logged;pw.run_logged=fake_run
   try:result=w.variant(percent)
   finally:pw.run_logged=old
   assert isinstance(result,dict) and result['ratio']==percent/100
   assert result['actual_output_path']==str(root/f'pruned_{percent}')
   w.mode='resume';w.validate_resume();reused=w.variant(percent);assert reused==result
   checks.append({'percent':percent,'new_path_returned_dict':True,'actual_output_path_correct':True,'sealed_resume_valid':True})
 result={'passed':True,'checks':checks,'gpu_inference_rerun':False,'method':'New-stage controller called with explicit fake subprocess copying real archived outputs; metadata fixtures are not execution evidence.'}
 write_new(TEAM/'results'/('pruning_cleanup_variant_return_validation.json' if len(sys.argv)<2 else sys.argv[1]),result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
