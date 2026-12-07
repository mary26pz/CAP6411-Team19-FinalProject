"""Package verified full100 data and a continuation notebook; never launch models."""
from pathlib import Path
import argparse,ast,json,hashlib,zipfile
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent
PIN='39dc0715b260a748f0c7bde7289a3a95776cb6e4'
def sha(b):return hashlib.sha256(b).hexdigest()
def code(s):ast.parse(s);return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--notebook',type=Path,default=TEAM/'notebooks/osediff_full100_continuation.ipynb')
 parser.add_argument('--zip',dest='zip_path',type=Path,default=PROJECT/'osediff_full100_input.zip')
 parser.add_argument('--report',type=Path,default=TEAM/'results/full100_colab_preparation.json')
 args=parser.parse_args();target=args.notebook;archive=args.zip_path
 assert not target.exists() and not archive.exists() and not args.report.exists(), 'Choose fresh output paths; preserve previous notebook/bundle/report'
 target.parent.mkdir(parents=True,exist_ok=True);archive.parent.mkdir(parents=True,exist_ok=True);args.report.parent.mkdir(parents=True,exist_ok=True)
 members={};package={}
 scripts=['osediff_full100_runner.py','full100_workflow.py','full100_evidence.py','full100_preflight.py',
          'packed_int8_reference.py','merged_scale_compat.py','score_predictions.py','evaluation_metrics.py']
 for n in scripts:
  b=(TEAM/'scripts'/n).read_bytes();ast.parse(b);package['scripts/'+n]=b
 source=TEAM/'docs/pruning_sources'/PIN
 for n in ['updated_osediff.py','updated_test_osediff.py','upstream_osediff.py','upstream_test_osediff.py','provenance.json','pruning/__init__.py','pruning/feed_forward_pruning.py','pruning/benchmark.py','pruning/benchmark_runner.py']:
  package['source/'+n]=(source/n).read_bytes()
 for n in ['environment.json','config.json','requirements_resolved.txt']:
  package['reference/'+n]=(TEAM/'results/osediff_paired10'/n).read_bytes()
 package['reference/mary_quant_benchmark.py']=(TEAM/'results/osediff_paired10/quant_benchmark.py').read_bytes()
 for n in ['prompts.json','baseline_hashes.json']:
  package['reference/'+n]=(TEAM/'results/osediff_pruning_paired10/prepared_sources/reference'/n).read_bytes()
 for n in ['manifests/realsr_full100.json','docs/metric_sources/pyiqa_0.1.10_LICENSE','docs/metric_sources/osediff_LICENCE']:
  package[n]=(TEAM/n).read_bytes()
 package['checksums.json']=(json.dumps({n:sha(b) for n,b in package.items()},indent=2)+'\n').encode()
 members.update({'package/'+n:b for n,b in package.items()})
 manifest=json.loads(package['manifests/realsr_full100.json']);assert len(manifest['pairs'])==100
 from PIL import Image
 from io import BytesIO
 for pair in manifest['pairs']:
  for key in ['lr','hr']:
   entry=pair[key];b=(PROJECT/'data/realsr_osediff'/entry['path']).read_bytes()
   assert sha(b)==entry['sha256']
   with Image.open(BytesIO(b)) as im:assert im.mode=='RGB' and list(im.size)==entry['dimensions_wh'];im.verify()
   members['data/'+entry['path']]=b
 members['bundle_checksums.json']=(json.dumps({n:sha(b) for n,b in members.items()},indent=2)+'\n').encode()
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for n,b in members.items():z.writestr(n,b)
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  assert len([n for n in z.namelist() if n.startswith('data/test_LR/')])==100
  assert len([n for n in z.namelist() if n.startswith('data/test_HR/')])==100
  for n,b in members.items():assert z.read(n)==b
 checksum=sha(archive.read_bytes())
 intro='''# RealSR full100 continuation — original, packed INT8, pruning
Prepared for the **existing** paired Colab runtime. This notebook has not been executed; syntax/package validation is not execution validation. Reuse /content/OSEDiff and /content/osediff-venv without installs, clone/checkout changes or model downloads.

Five main measured runs: `pruned_0` = **original_control0**, serving both original and the single fresh pruning0% control; `packed_int8`; `pruned_5`; `pruned_10`; `pruned_20`. The original/control alias is one measured run, not two independent observations. Smoke0/5 are separately labeled one-scene checks. No combined compression.

Seed42, FP16, merged LoRA, x4, process_size512, AdaIN; 2 warmups and5 measured synchronized CUDA model forwards per scene. Same model-forward timing scope, CUDA process allocator peak and logical tensor-byte definitions as the pilots. Text encoding/VAE/UNet are timed; RAM captioning, preprocessing/transfers/loading/saving/metrics are excluded. CUDA peaks include resident models; logical model bytes exclude separate RAM. Packed method is Mary's INT8 weight storage/FP16 linear compute, not INT8 compute. Existing merged-scale fix is retained. Farhan sources pinned to '''+PIN+'''.

The full100 ZIP contains exactly100 frozen original-named LR/HR pairs. Data stays outside the output/code snapshot. The fresh control establishes prompts for all100; packed/pruned runs must match those prompts. Known pilot prompts are cross-checked. Historical PNG hash equality is diagnostic, not a gate; repeat-control variability has been observed but its exact cause is unproven.

Choose MODE=new or explicit resume of an existing full100-format root. Resume validates config, code/source snapshots, datasets/assets, predictions/prompts and every raw timing. It reuses completed variant stages; interrupted variants retain logs/partial measurements and stop rather than being silently overwritten. Start a fresh run to retry a partial stage. Per-image progress is streamed while full logs are retained. Exports contain actual executed runner/source snapshots, all predictions/measurements and configuration. No old output directory is deleted.
'''
 cells=[{'cell_type':'markdown','metadata':{},'source':intro.splitlines(keepends=True)}]
 cells.append(code('''# CELL 1 — upload, explicit new/resume, full100 identities and existing-runtime preflight
from pathlib import Path,PurePosixPath
import json,hashlib,zipfile,stat,sys,time,uuid
from google.colab import files
MODE='new'
RUN_ROOT='' # For resume, set the exact existing full100 root; keep the previous input extraction.
REPO=Path('/content/OSEDiff');PYTHON=Path('/content/osediff-venv/bin/python')
assert MODE in ('new','resume') and REPO.is_dir() and PYTHON.is_file(), 'Existing runtime required; no installation fallback.'
uploaded=files.upload() # Upload ONLY osediff_full100_input.zip.
assert len(uploaded)==1
name=next(iter(uploaded));INPUT_ZIP_SHA256=hashlib.sha256(uploaded[name]).hexdigest()
assert INPUT_ZIP_SHA256=='''+repr(checksum)+''', 'Wrong input ZIP'
INPUT=Path('/content')/('full100_input_'+uuid.uuid4().hex[:8]);INPUT.mkdir(exist_ok=False)
with zipfile.ZipFile(name) as z:
    assert z.testzip() is None
    seen=set()
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in info.filename and not stat.S_ISLNK(info.external_attr>>16)
        assert info.filename not in seen;seen.add(info.filename)
    z.extractall(INPUT)
for rel,h in json.loads((INPUT/'bundle_checksums.json').read_text()).items():
    assert hashlib.sha256((INPUT/rel).read_bytes()).hexdigest()==h,rel
PACKAGE=INPUT/'package'
if MODE=='resume':
    assert RUN_ROOT,'Enter the existing full100 root'
    ROOT=Path(RUN_ROOT)
    BUNDLE=Path(json.loads((ROOT/'config.json').read_text())['bundle'])
    assert (BUNDLE/'data').is_dir(), 'Original input extraction missing; stop rather than change config'
else:
    ROOT=Path(RUN_ROOT) if RUN_ROOT else Path('/content')/('osediff_full100_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    BUNDLE=INPUT
sys.path.insert(0,str(PACKAGE/'scripts'))
for module in ('full100_workflow','full100_evidence'):sys.modules.pop(module,None)
import full100_workflow
assert Path(full100_workflow.__file__).resolve()==(PACKAGE/'scripts/full100_workflow.py').resolve()
workflow=full100_workflow.Workflow(ROOT,PACKAGE,BUNDLE,REPO,PYTHON,MODE)
workflow.prepare()
record=ROOT/'input_bundle_record.json'
value={'zip_sha256':INPUT_ZIP_SHA256,'pairs':100,'data_extraction':str(BUNDLE),'measured_labels':full100_workflow.PROTOCOL['methods']}
if record.exists():assert json.loads(record.read_text())==value
else:record.write_text(json.dumps(value,indent=2))
print('Preflight passed. Actual output:',ROOT)
'''))
 cells.append(code("# CELL 2 — one-pair labeled smoke0%/5%; historical equality is diagnostic\nworkflow.smoke()\n"))
 cells.append(code("# CELL 3 — five separately labeled full100 runs; original is the fresh pruning0 control\nsummary=workflow.evaluate()\nprint(json.dumps(summary,indent=2))\n"))
 cells.append(code("# CELL 4 — shared saved-PNG HR PSNR/SSIM for all five runs\nquality=workflow.score()\nprint(json.dumps(quality,indent=2))\n"))
 cells.append(code("# CELL 5 — verified export; includes executed code, config, logs, predictions and raw measurements\narchive=workflow.export()\nprint('Download:',archive)\nfiles.download(str(archive))\n"))
 for i,c in enumerate(cells):c['id']=f'full100-{i:03}'
 target.write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'cells':cells},indent=2)+'\n')
 report={'notebook':str(target),'notebook_sha256':sha(target.read_bytes()),'input_zip':str(archive),'input_zip_sha256':checksum,'input_zip_bytes':archive.stat().st_size,
         'pairs':100,'images':200,'all_pair_hashes_dimensions_validated':True,'bundle_checksums_validated':True,'all_code_cells_and_runner_syntax_validated':True,
         'main_measured_runs':['original_control0 (pruned_0 alias)','packed_int8','pruned_5','pruned_10','pruned_20'],
         'per_main_variant_timings_expected':500,'colab_launched':False,'execution_validated':False,'pruning_pin':PIN}
 p=args.report;assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
