"""Build a new paired notebook from Mary's notebook; package verified pilot data."""
import copy
import hashlib
import json
from pathlib import Path
import zipfile
import ast

TEAM = Path(__file__).resolve().parents[1]
PROJECT = TEAM.parent
SOURCE = TEAM/'notebooks/osediff_quantization.ipynb'
TARGET = TEAM/'notebooks/osediff_paired_evaluation.ipynb'
ZIP = PROJECT/'osediff_paired_input.zip'

def code(s): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(keepends=True)}
def markdown(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def text(c): return ''.join(c['source'])

def main():
    assert not TARGET.exists() and not ZIP.exists()
    original=json.loads(SOURCE.read_text()); cells=copy.deepcopy(original['cells'])
    replacements={}
    replacements[3]=text(cells[3]).replace("REPO_COMMIT = ''", "REPO_COMMIT = 'cdd3b7b04850fa9bb7faf8f2187edd279cc96507'")
    replacements[3]=replacements[3].replace("if REPO_COMMIT:\n    run(['git','-C',REPO,'checkout',REPO_COMMIT])", "if REPO.exists():\n    assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip(), 'Use a fresh runtime: existing OSEDiff tree is modified'\nrun(['git','-C',REPO,'checkout','--detach',REPO_COMMIT])")
    replacements[12]='''import json, time, shutil, hashlib, uuid, platform
ROOT = Path('/content') / ('osediff_paired_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
ROOT.mkdir(exist_ok=False)
INPUT_PATH = BUNDLE/'data/test_LR'
HR_DIR = BUNDLE/'data/test_HR'
MERGE_LORA = True
WARMUP = 2
REPEATS = 5
SEED = 42
from PIL import Image
manifest=json.loads((BUNDLE/'manifests/realsr_pilot10.json').read_text())
inputs=[INPUT_PATH/p['filename'] for p in manifest['pairs']]
assert len(inputs)==10 and len({p.name for p in inputs})==10
for pair in manifest['pairs']:
    for kind in ('lr','hr'):
        path=BUNDLE/'data'/pair[kind]['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pair[kind]['sha256']
        with Image.open(path) as im:
            assert im.mode=='RGB' and list(im.size)==pair[kind]['dimensions_wh']
assert {p.name for p in INPUT_PATH.glob('*.png')}=={p.name for p in inputs}
config=dict(commit=COMMIT, manifest_sha256=hashlib.sha256((BUNDLE/'manifests/realsr_pilot10.json').read_bytes()).hexdigest(),
            input=str(INPUT_PATH),hr_dir=str(HR_DIR),merge_lora=MERGE_LORA,warmup=WARMUP,repeats=REPEATS,
            seed=SEED,precision='fp16',upscale=4,process_size=512,align_method='adain',
            method='symmetric per-output-channel INT8 weight storage; FP16 linear compute',
            notebook_source='Mary notebooks/osediff_quantization.ipynb; derived paired evaluation')
(ROOT/'config.json').write_text(json.dumps(config,indent=2))
shutil.copytree(BUNDLE/'manifests',ROOT/'manifests')
shutil.copytree(BUNDLE/'scripts',ROOT/'scripts')
shutil.copytree(BUNDLE/'docs',ROOT/'docs')
with (ROOT/'requirements_resolved.txt').open('w') as f:
    run(['uv','pip','freeze','--python',PYTHON],stdout=f)
env={'python':subprocess.check_output([PYTHON,'--version'],text=True).strip(),
     'platform':platform.platform(),'gpu':subprocess.check_output(['nvidia-smi'],text=True),
     'upstream_commit':COMMIT,'input_zip_sha256':INPUT_ZIP_SHA256,
     'model_file_bytes':{str(p.relative_to(REPO)):p.stat().st_size for p in (REPO/'preset/models').rglob('*') if p.is_file() and p.suffix in ('.pth','.pkl','.bin','.safetensors')},
     'model_file_sha256':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (REPO/'preset/models').rglob('*') if p.is_file() and p.suffix in ('.pth','.pkl','.bin','.safetensors','.json')},
     'shared_metrics_sha256':hashlib.sha256((BUNDLE/'scripts/evaluation_metrics.py').read_bytes()).hexdigest()}
(ROOT/'environment.json').write_text(json.dumps(env,indent=2))
print('Fresh output:',ROOT)
print(json.dumps(config,indent=2))
'''
    # Keep Mary's packed storage/FP16 compute and CUDA benchmark implementation.
    runner=text(cells[14]).split('\n',1)[1]
    ast.parse(runner)
    replacements[14]="(ROOT/'quant_benchmark.py').write_text("+repr(runner)+")\n"
    replacements[16]=text(cells[16]).replace("    # Remove stale outputs for this variant only, to prevent mixing old results.\n    if out.exists(): shutil.rmtree(out)\n    out.mkdir()", "    # Never overwrite or delete earlier variant outputs.\n    out.mkdir(exist_ok=False)")
    replacements[16]=replacements[16].replace("    metrics_path.unlink(missing_ok=True)", "    assert not metrics_path.exists()")
    replacements[16]=replacements[16].replace("'--mixed_precision','fp16','--upscale','4','--align_method','adain'", "'--mixed_precision','fp16','--upscale','4','--process_size','512','--align_method','adain'")
    replacements[21]='''# Score saved PNGs with the exact shared luminance definitions, never the old RGB cell.
# Uses model venv in a fresh subprocess; no framework imported for metrics.
run([PYTHON,BUNDLE/'scripts/score_predictions.py',
     '--manifest',BUNDLE/'manifests/realsr_pilot10.json','--data',BUNDLE/'data',
     '--prediction','original='+str(ROOT/'baseline'),
     '--prediction','packed_int8='+str(ROOT/'int8'),
     '--output',ROOT/'shared_quality'],cwd=ROOT)
display(json.loads((ROOT/'shared_quality/summary.json').read_text()))
'''
    replacements[24]='''from google.colab import files
# Exact source names are preserved in baseline/ and int8/. Archive excludes data/models.
for variant in ('baseline','int8'):
    assert {p.name for p in (ROOT/variant).glob('*.png')}=={p.name for p in inputs}
archive=shutil.make_archive(str(ROOT),'zip',ROOT)
print('Download:',archive)
files.download(archive)
'''
    # Avoid shell magic entirely so every code cell can be parsed with Python AST.
    replacements[2]="run(['nvidia-smi'])\n"
    replacements[4]="run([sys.executable,'-m','pip','-q','install','uv'])\nrun(['uv','python','install','3.10'])\nif not Path(PYTHON).exists():\n    run(['uv','venv','/content/osediff-venv','--python','3.10'])\nrun([PYTHON,'--version'])\n"
    replacements[7]="print('Available disk:',shutil.disk_usage('/content'))\nprint(list((REPO/'preset/models').iterdir()))\n"
    # pandas is used only for presentation, not shared metrics.
    replacements[20]=text(cells[20])
    upload='''from pathlib import Path
import sys, subprocess, json, hashlib, zipfile, shutil, uuid
from google.colab import files
uploaded=files.upload()  # Upload only osediff_paired_input.zip, not the review ZIP.
assert len(uploaded)==1
filename=next(iter(uploaded))
INPUT_ZIP_SHA256=hashlib.sha256(uploaded[filename]).hexdigest()
BUNDLE=Path('/content')/('paired_input_'+uuid.uuid4().hex[:8])
BUNDLE.mkdir(exist_ok=False)
with zipfile.ZipFile(filename) as z:
    assert z.testzip() is None
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
    z.extractall(BUNDLE)
checks=json.loads((BUNDLE/'bundle_checksums.json').read_text())
for name,sha in checks.items():
    assert hashlib.sha256((BUNDLE/name).read_bytes()).hexdigest()==sha,name
m=json.loads((BUNDLE/'manifests/realsr_pilot10.json').read_text())
expected={p['filename'] for p in m['pairs']}
assert len(m['pairs'])==10 and len(expected)==10
from PIL import Image
for pair in m['pairs']:
    for kind in ('lr','hr'):
        p=BUNDLE/'data'/pair[kind]['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==pair[kind]['sha256']
        with Image.open(p) as im:
            assert list(im.size)==pair[kind]['dimensions_wh'] and im.mode=='RGB'
for folder in ('test_LR','test_HR'):
    assert {p.name for p in (BUNDLE/'data'/folder).glob('*.png')}==expected
print('Verified 10 original-named LR/HR pairs and all bundled code hashes.')
'''
    result=[markdown('''# Paired RealSR OSEDiff evaluation — prepared, not executed
Derived from Mary's `osediff_quantization.ipynb`; originals are unchanged.
Select a CUDA GPU runtime, upload the prepared input ZIP when prompted, then run cells in order.
Original = matched FP16 merged-LoRA baseline; packed INT8 = symmetric per-output-channel U-Net linear weight storage with FP16 linear computation, not an INT8 compute kernel.

Timing scope is Mary's OSEDiff model forward only (including diffusion/VAE forward, excluding RAM captioning, image preprocessing, loading, saving, quality scoring, and host/device transfers in the upstream runner). Seed resets occur before each timed forward; synchronize CUDA before/after. Two warmups, five measurements per image. Raw latency and CUDA peak allocated/reserved bytes are saved. CUDA peaks cover the whole process allocator during the timed model call (including resident RAM/model allocations), not total device hardware usage; model_tensor_bytes excludes the separately held RAM caption model. Logical model/U-Net tensor sizes are distinct from checkpoint disk bytes. FP16 packed layers dequantize on each forward; no speedup is assumed.

A fresh UUID output directory is mandatory; rerunning a variant fails rather than deleting results. Output export includes all predictions, raw measurements, configuration, environment and code. Shared PSNR/SSIM evaluates saved uint8 RGB PNGs with no extra crops; LPIPS is not calculated by this notebook. CPU/shared metrics and CUDA efficiency are separate from local SPAN MPS timings.
'''),code(upload)]
    # Put setup cell before nvidia cell (original assumes run already defined).
    order=[3,2,4,5,7,8,9,10,12,14,16,18,20,21,22,24]
    for i in order:
        result.append(code(replacements.get(i,text(cells[i]))))
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'name':TARGET.name},'accelerator':'GPU'},'cells':result}
    for cell in notebook['cells']:
        if cell['cell_type']=='code': ast.parse(text(cell))
    TARGET.write_text(json.dumps(notebook,indent=2)+'\n')
    members={}
    for p in [TEAM/'manifests/realsr_pilot10.json',TEAM/'scripts/evaluation_metrics.py',TEAM/'scripts/score_predictions.py',TEAM/'docs/evaluation_protocol.md',TEAM/'docs/metric_sources/pyiqa_0.1.10_LICENSE']:
        members[p.relative_to(TEAM).as_posix()]=p.read_bytes()
    manifest=json.loads((TEAM/'manifests/realsr_pilot10.json').read_text())
    assert len(manifest['pairs'])==10
    for pair in manifest['pairs']:
        for kind in ('lr','hr'):
            p=PROJECT/'data/realsr_osediff'/pair[kind]['path']; b=p.read_bytes()
            assert hashlib.sha256(b).hexdigest()==pair[kind]['sha256']
            members['data/'+pair[kind]['path']]=b
    members['bundle_checksums.json']=(json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()},indent=2)+'\n').encode()
    with zipfile.ZipFile(ZIP,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in members.items(): z.writestr(n,b)
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert sum(n.startswith('data/test_LR/') for n in z.namelist())==10
        assert sum(n.startswith('data/test_HR/') for n in z.namelist())==10
        for n,b in members.items(): assert z.read(n)==b
    for i,c in enumerate(notebook['cells']):
        c['id']=f'paired-{i:03}'
        if c['cell_type']=='code' and 'INPUT_ZIP_SHA256=hashlib' in text(c):
            c['source']=text(c).replace("INPUT_ZIP_SHA256=hashlib.sha256(uploaded[filename]).hexdigest()","INPUT_ZIP_SHA256=hashlib.sha256(uploaded[filename]).hexdigest()\nassert INPUT_ZIP_SHA256=='"+hashlib.sha256(ZIP.read_bytes()).hexdigest()+"', 'Wrong input ZIP; use the prepared paired bundle'").splitlines(keepends=True)
    TARGET.write_text(json.dumps(notebook,indent=2)+'\n')
    report={'notebook':str(TARGET),'source_notebook_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'notebook_sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),'code_cells_ast_validated':len(order)+1,
            'zip':str(ZIP),'zip_bytes':ZIP.stat().st_size,'zip_sha256':hashlib.sha256(ZIP.read_bytes()).hexdigest(),
            'pairs':10,'image_files':20,'all_manifest_hashes_verified':True,'osediff_launched':False}
    p=TEAM/'results/osediff_paired_preparation.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
