"""Bundle/identity/syntax/configuration validation; not Colab execution validation."""
import ast,hashlib,json,shutil,sys,tempfile,zipfile,subprocess
from pathlib import Path
import torch
from packed_int8_reference import PackedLinear,tensor_bytes
from full100_evidence import dataset_check,inventory,sha,write_new
import full100_workflow as fw
TEAM=Path(__file__).resolve().parents[1]
def definitions(s):
 return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ['PackedLinear','tensor_bytes','eligible','pack_unet']}
def main():
 prep=json.loads((TEAM/'results/full100_colab_preparation.json').read_text())
 assert sha(Path(prep['input_zip']))==prep['input_zip_sha256']
 nb=Path(prep['notebook']);assert sha(nb)==prep['notebook_sha256']
 d=json.loads(nb.read_text());assert len(d['cells'])==6
 for c in d['cells']:
  if c['cell_type']=='code':ast.parse(''.join(c['source']));assert c['execution_count'] is None and c['outputs']==[]
 assert prep['input_zip_sha256'] in ''.join(''.join(c['source']) for c in d['cells'])
 dataset_check(TEAM/'manifests/realsr_full100.json',TEAM.parent/'data/realsr_osediff',exact=True)
 reference=(TEAM/'results/osediff_paired10/quant_benchmark.py').read_text()
 packed=(TEAM/'scripts/packed_int8_reference.py').read_text()
 assert definitions(reference)==definitions(packed)
 branch=subprocess.check_output(['git','-C',str(TEAM),'show','origin/mary-quantization-module:quantization/weight_packing.py'],text=True)
 assert definitions(branch)==definitions(packed)
 linear=torch.nn.Linear(16,8).eval();packed_layer=PackedLinear(linear).eval()
 assert tensor_bytes(packed_layer)<tensor_bytes(linear)
 x=torch.randn(2,16)
 assert torch.equal(packed_layer(x,scale=1.),torch.nn.functional.linear(x,packed_layer.weight,packed_layer.bias))
 assert torch.isfinite(packed_layer(x)).all()
 assert len(fw.PROTOCOL['methods'])==5 and fw.PROTOCOL['pair_count']==100 and not fw.PROTOCOL['combined_compression']
 probes=[]
 with tempfile.TemporaryDirectory(prefix='full100_configuration_') as t:
  temp=Path(t).resolve();input_root=temp/'input'
  with zipfile.ZipFile(prep['input_zip']) as z:
   assert z.testzip() is None;z.extractall(input_root)
   for n,h in json.loads(z.read('bundle_checksums.json')).items():assert hashlib.sha256(z.read(n)).hexdigest()==h
  package=input_root/'package';manifest=json.loads((package/'manifests/realsr_full100.json').read_text())
  assert len(manifest['pairs'])==100
  root=temp/'run';root.mkdir();shutil.copytree(package,root/'executed')
  shutil.copy2(root/'executed/scripts/osediff_full100_runner.py',root/'osediff_full100_runner_used.py')
  cfg={'schema_version':3,'actual_output_path':str(root),'protocol':fw.PROTOCOL,'pruning_commit':fw.PIN,
       'repo':str(temp/'repo'),'python':str(Path(sys.executable).absolute()),'bundle':str(input_root),
       'manifest_sha256':sha(package/'manifests/realsr_full100.json'),'executed_sha256':inventory(package)}
  write_new(root/'config.json',cfg)
  w=fw.Workflow(root,package,input_root,temp/'repo',sys.executable,'resume');w.validate_resume();w.ready=True
  prompts={p['filename']:'CPU config probe only' for p in manifest['pairs']}
  prompts.update(json.loads((package/'reference/prompts.json').read_text()));write_new(root/'control_prompts.json',prompts)
  class ProbeStop(Exception):pass
  def capture(cmd,log,cwd):
   args=[str(s) for s in cmd];method=args[args.index('--method')+1];ratio=args[args.index('--ratio')+1]
   assert args[args.index('--limit')+1]=='100'
   assert args[args.index('--mixed_precision')+1]=='fp16' and args[args.index('--seed')+1]=='42'
   assert args[args.index('--align_method')+1]=='adain' and args[args.index('--upscale')+1]=='4'
   assert args[args.index('--prune_ffn_ratio')+1]==ratio
   assert method!='packed_int8' or float(ratio)==0
   probes.append({'method':method,'ratio':float(ratio),'label':args[args.index('--run-label')+1],
                  'establishes_prompts':'--establish-prompts' in args})
   raise ProbeStop()
  old=fw.run_logged;fw.run_logged=capture
  try:
   for percent,method in [(0,'pruning'),(0,'packed_int8'),(5,'pruning'),(10,'pruning'),(20,'pruning')]:
    try:w.variant(percent,method=method)
    except ProbeStop:pass
    else:raise AssertionError('Expected config-only probe to stop before subprocess')
  finally:fw.run_logged=old
  assert probes[0]['establishes_prompts'] and all(not p['establishes_prompts'] for p in probes[1:])
  try:w.validate_resume()
  except RuntimeError:pass
  else:raise AssertionError('Partial probes must not resume silently')
 for p in [TEAM/'scripts'/n for n in ['full100_workflow.py','full100_evidence.py','full100_preflight.py','osediff_full100_runner.py','evaluate_span_full100.py']]:ast.parse(p.read_text())
 report={'passed':True,'pair_identities_and_dimensions':100,'bundle_checksums_validated':True,'syntax_validated':True,
         'method_config_probes':probes,'mary_packed_function_bodies_match_archive_and_module_branch':True,
         'small_cpu_packed_linear_check_passed':True,'partial_resume_rejected':True,
         'colab_or_model_execution_validated':False,'note':'Configuration probes stop before subprocess. CPU linear check is not full-model validation.'}
 out=TEAM/'results'/('full100_configuration_validation.json' if len(sys.argv)<2 else sys.argv[1]);assert not out.exists();write_new(out,report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
