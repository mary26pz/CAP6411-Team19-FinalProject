"""Build the cleaned pruning notebook/add-on, retaining earlier generated artifacts."""
from pathlib import Path
import ast,hashlib,json,zipfile
from pruning_evidence import inventory
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent
PIN='39dc0715b260a748f0c7bde7289a3a95776cb6e4'
def digest(b):return hashlib.sha256(b).hexdigest()
def code(s):ast.parse(s);return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(keepends=True)}
def main():
 archive=PROJECT/'osediff_pruning_addon.zip';target=TEAM/'notebooks/osediff_paired_pruning.ipynb'
 for p in (archive,target):
  if p.exists():
   backup=TEAM/'docs/pruning_cleanup_previous'/('before_clean_'+digest(p.read_bytes())[:12]+'_'+p.name)
   if not backup.exists():backup.write_bytes(p.read_bytes())
 members={}
 source=TEAM/'docs/pruning_sources'/PIN
 for n in ['updated_osediff.py','updated_test_osediff.py','upgraded-requirements.txt','provenance.json','upstream_osediff.py','upstream_test_osediff.py','pruning/__init__.py','pruning/feed_forward_pruning.py','pruning/benchmark.py','pruning/benchmark_runner.py']:
  members['source/'+n]=(source/n).read_bytes()
 for name in ['pruning_paired_runner.py','pruning_preflight.py','pruning_workflow.py','pruning_evidence.py','merged_scale_compat.py','score_predictions.py','evaluation_metrics.py']:
  b=(TEAM/'scripts'/name).read_bytes();ast.parse(b);members['scripts/'+name]=b
 for name in ['environment.json','config.json','requirements_resolved.txt']:
  members['reference/'+name]=(TEAM/'results/osediff_paired10'/name).read_bytes()
 rows=json.loads((TEAM/'results/osediff_paired10/shared_quality/per_image.json').read_text())
 hashes={r['filename']:r['methods']['original']['prediction_sha256'] for r in rows}
 prompts={n:(TEAM/'results/osediff_paired10/baseline/txt'/(Path(n).stem+'.txt')).read_text() for n in hashes}
 for n,d in [('baseline_hashes',hashes),('prompts',prompts)]:members['reference/'+n+'.json']=(json.dumps(d,indent=2)+'\n').encode()
 for n in ['manifests/realsr_pilot10.json','docs/metric_sources/pyiqa_0.1.10_LICENSE','docs/metric_sources/osediff_LICENCE']:
  members[n]=(TEAM/n).read_bytes()
 members['checksums.json']=(json.dumps({n:digest(b) for n,b in members.items()},indent=2)+'\n').encode()
 temporary=archive.with_suffix('.zip.building');assert not temporary.exists()
 with zipfile.ZipFile(temporary,'x',zipfile.ZIP_DEFLATED) as z:
  for n,b in members.items():z.writestr(n,b)
 with zipfile.ZipFile(temporary) as z:
  assert z.testzip() is None
  for n,b in members.items():assert z.read(n)==b
 temporary.replace(archive);sha=digest(archive.read_bytes())
 intro='''# Paired pruning: preflight → smoke → pilot → scoring → export
The ten-pair pilot **ran successfully** in the preserved debug history and completed retry archive. This cleaned notebook has **not yet been rerun end-to-end**. No GPU inference was rerun during cleanup.

Farhan's unchanged sources are pinned to `'''+PIN+'''`. The executed merged-LoRA compatibility fix is integrated in the wrapper: plain pruned FFN linear modules accept the legacy unused scale argument after merging. Parameter identities/storage/bytes are checked. No combined compression or full100 run.

Use the existing paired Colab runtime: /content/OSEDiff, /content/osediff-venv and the existing ten-pair data bundle. There are no installs or environment/source fallbacks. Preflight verifies exact environment, model assets/configs and data hashes. The runtime log tail is shown on subprocess failure; full logs remain saved.

Choose MODE=new with RUN_ROOT blank for a fresh UUID directory, or MODE=resume with an exact cleaned-run path. Resume validates config, immutable executed source/runner hashes, completed prediction names/hashes/prompts and every raw timing/memory record before reuse. Failed/partial stages remain untouched and cause a stop; start a new run rather than retrying into them. Legacy retry archives are audited evidence, not automatically adopted as cleaned resumable runs.

Historical/repeat-control PNG hashes are diagnostics, not blocking gates. Observed Canon001 repeated controls differed by up to 5/255 per channel with RGB agreement PSNR 58.365 dB. Their precise cause is not proven. Keep strict dataset/model/configuration checks; compare pruning variants with the fresh control from the same run.

Timing: seed42, FP16, merged LoRA, x4/process_size512/AdaIN, 2 warmups/5 measured synchronized model forwards per image. Includes text embedding/VAE/UNet, excludes RAM captioning/preprocessing/transfers/loading/saving/metrics. CUDA allocator peaks include resident models; logical tensor bytes exclude the separate RAM model and are not checkpoint disk bytes.
'''
 cells=[{'cell_type':'markdown','metadata':{},'source':intro.splitlines(keepends=True)}]
 cells.append(code('''from pathlib import Path, PurePosixPath
import json,hashlib,zipfile,stat,sys,time,uuid
from google.colab import files
MODE='new'  # Explicit 'new' or 'resume'.
RUN_ROOT='' # Resume requires exact existing cleaned-run root; new uses a fresh UUID if blank.
REPO=Path('/content/OSEDiff')
PYTHON=Path('/content/osediff-venv/bin/python')
assert MODE in ('new','resume') and REPO.is_dir() and PYTHON.is_file(), 'Use the existing runtime; no setup fallback.'
uploaded=files.upload()  # Upload the REBUILT osediff_pruning_addon.zip.
assert len(uploaded)==1
name=next(iter(uploaded))
assert hashlib.sha256(uploaded[name]).hexdigest()=='''+repr(sha)+''', 'Wrong/stale add-on ZIP'
ADDON=Path('/content')/('pruning_clean_addon_'+uuid.uuid4().hex[:8]);ADDON.mkdir(exist_ok=False)
with zipfile.ZipFile(name) as z:
    assert z.testzip() is None
    seen=set()
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in info.filename
        assert not stat.S_ISLNK(info.external_attr>>16) and info.filename not in seen
        seen.add(info.filename)
    z.extractall(ADDON)
for rel,h in json.loads((ADDON/'checksums.json').read_text()).items():
    assert hashlib.sha256((ADDON/rel).read_bytes()).hexdigest()==h
reference=json.loads((ADDON/'reference/config.json').read_text())
BUNDLE=Path(reference['input']).parents[1]
if MODE=='resume':assert RUN_ROOT,'Enter the exact existing root for resume'
ROOT=Path(RUN_ROOT) if RUN_ROOT else Path('/content')/('osediff_pruning_clean_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
sys.path.insert(0,str(ADDON/'scripts'))
# Avoid stale orchestration modules if an earlier notebook used this runtime.
for module_name in ('pruning_workflow','pruning_evidence'):
    sys.modules.pop(module_name,None)
import pruning_workflow
assert Path(pruning_workflow.__file__).resolve()==(ADDON/'scripts/pruning_workflow.py').resolve()
from pruning_workflow import Workflow
workflow=Workflow(ROOT,ADDON,BUNDLE,REPO,PYTHON,MODE)
workflow.prepare()
print('Preflight passed. Mode:',MODE,'Actual output:',ROOT)
'''))
 cells.append(code("# Smoke: 0% and 5%, one pair each; completed stages only reused in explicit resume.\nworkflow.smoke()\n"))
 cells.append(code("# Ten paired scenes: fresh 0% control plus 5/10/20%.\nsummary=workflow.evaluate()\nprint(json.dumps(summary,indent=2))\n"))
 cells.append(code("# Manifest-verified HR and unchanged shared PSNR/SSIM; saved PNG representation.\nquality=workflow.score()\nprint(json.dumps(quality,indent=2))\n"))
 cells.append(code("# Exports actual executed runner/source snapshot, config with actual ROOT, logs and all measurements.\narchive=workflow.export()\nprint('Completed export:',archive)\nfiles.download(str(archive))\n"))
 for i,c in enumerate(cells):c['id']=f'clean-pruning-{i:03}'
 nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'cells':cells}
 target.write_text(json.dumps(nb,indent=2)+'\n')
 report={'pin':PIN,'addon_zip':str(archive),'addon_zip_sha256':sha,'addon_zip_bytes':archive.stat().st_size,
         'notebook_sha256':digest(target.read_bytes()),'code_cells_syntax_validated':5,
         'pilot_successfully_executed_in_history':True,'cleaned_notebook_rerun_end_to_end':False,
         'originals_preserved':'docs/pruning_cleanup_previous; root debug history and original result ZIP unchanged'}
 (TEAM/'results/pruning_paired_preparation_cleaned.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
