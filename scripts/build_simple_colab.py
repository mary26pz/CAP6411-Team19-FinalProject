"""New independent pilot10 combined + one-cell-per-variant full100 notebook."""
import ast,hashlib,json,zipfile
from pathlib import Path
from io import BytesIO
from PIL import Image
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent;PIN='1768444c245a969334c80ff981fba32cc2a0b525'
sha=lambda b:hashlib.sha256(b).hexdigest()

def main():
    notebook=TEAM/'notebooks/osediff_simple_pilot10_full100.ipynb';archive=PROJECT/'osediff_simple_input.zip'
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--notebook',type=Path);parser.add_argument('--zip',type=Path);parser.add_argument('--report',type=Path);args=parser.parse_args()
    notebook=args.notebook or notebook;archive=args.zip or archive
    notebook.parent.mkdir(parents=True,exist_ok=True);archive.parent.mkdir(parents=True,exist_ok=True)
    assert not notebook.exists() and not archive.exists(),'New artifacts only; previous notebooks/bundles preserved'
    members={}
    for name in ['simple_sr_io.py','simple_runtime_probe.py','simple_osediff_setup.py','simple_osediff_runner.py','simple_osediff_results.py','simple_compression.py','simple_tokenizer_assets.py','merged_scale_compat.py','evaluation_metrics.py','score_predictions.py']:
        b=(TEAM/'scripts'/name).read_bytes();ast.parse(b);assert b'from persistent_' not in b and b'import persistent_' not in b;members['scripts/'+name]=b
    source=TEAM/'docs/persistent_sources'/PIN
    for name in ['updated_osediff.py','updated_test_osediff.py','pruning/__init__.py','pruning/feed_forward_pruning.py','quantization/weight_packing.py']:
        members['source/'+name]=(source/name).read_bytes()
    for name in ['realsr_pilot10.json','realsr_full100.json']:members['manifests/'+name]=(TEAM/'manifests'/name).read_bytes()
    for name in ['requirements_resolved.txt','environment.json']:members['reference/'+name]=(TEAM/'results/osediff_paired10'/name).read_bytes()
    members['reference/sd21_required_assets.json']=(TEAM/'docs/sd21_required_assets.json').read_bytes()
    members['reference/prompts.json']=(TEAM/'results/osediff_pruning_paired10/prepared_sources/reference/prompts.json').read_bytes()
    widths=json.loads((TEAM/'results/osediff_pruning_paired10/pruned_0_metrics.json').read_text())['ffn_widths'];members['reference/expected_ffn_widths.json']=json.dumps(widths,indent=2).encode()
    packing=json.loads((TEAM/'results/osediff_paired10/int8_metrics.json').read_text())['quantization'];members['reference/expected_packing.json']=json.dumps(packing,indent=2).encode()
    members['reference/span_bicubic_final100.json']=(TEAM/'results/realsr_final100/audited_summary.json').read_bytes()
    members['reference/span_bicubic_pilot10.json']=(TEAM/'results/realsr_pilot10/summary.json').read_bytes()
    members['reference/span_bicubic_pilot10_lpips.json']=(TEAM/'results/realsr_pilot10_lpips/summary.json').read_bytes()
    for name in ['evaluation_protocol.md','metric_sources/pyiqa_0.1.10_LICENSE','metric_sources/osediff_LICENCE','metric_sources/pyiqa_0.1.10_pyiqa_archs_psnr_arch.py','metric_sources/pyiqa_0.1.10_pyiqa_archs_ssim_arch.py','metric_sources/pyiqa_0.1.10_pyiqa_utils_color_util.py','metric_sources/pyiqa_0.1.10_pyiqa_archs_func_util.py','metric_sources/pyiqa_0.1.10_pyiqa_matlab_utils_functions.py']:
        members['docs/'+name]=(TEAM/'docs'/name).read_bytes()
    members['checksums.json']=(json.dumps({n:sha(b) for n,b in members.items()},indent=2)+'\n').encode()
    full=json.loads(members['manifests/realsr_full100.json']);pilot=json.loads(members['manifests/realsr_pilot10.json']);assert len(full['pairs'])==100 and len(pilot['pairs'])==10
    for pair in full['pairs']:
        for k in ['lr','hr']:
            entry=pair[k];data=(PROJECT/'data/realsr_osediff'/entry['path']).read_bytes();assert sha(data)==entry['sha256']
            with Image.open(BytesIO(data)) as im:assert im.mode=='RGB' and list(im.size)==entry['dimensions_wh'];im.verify()
            members['data/'+entry['path']]=data
    members['bundle_checksums.json']=(json.dumps({n:sha(b) for n,b in members.items()},indent=2)+'\n').encode()
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in members.items():z.writestr(n,b)
    checksum=sha(archive.read_bytes());cells=[];labels=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s,label):ast.parse(s);cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)});labels.append(label)
    md('''# Team19 — simple combined pilot10, then full100
**NEW independent notebook.** Old notebooks/results remain unchanged. No migration, transaction or recovery framework is imported. Select **T4 GPU**. Computation/models/venvs/caches are temporary under `/content`; only inputs, code/config snapshots, outputs/raw timings/logs/metrics/completion records go to the NEW Drive experiment.

**Phase1:** one combined5 smoke image, then combined5/10/20 on the frozen pilot10 (Canon/Nikon001–005). Each inference cell is followed by its own HR scoring cell and downloadable ZIP cell. Combined pilots must finish before Phase2. **Phase2:** original control, packed INT8, pruning5/10/20, combined5/10/20, one variant per cell, each independently scoreable/exportable. No inference cell launches multiple variants. The original full100 run is also the ONE fresh0% pruning control.

Farhan's reviewed combination/pruning and Mary's unchanged INT8 packer are pinned to '''+PIN+'''. Upstream OSEDiff is pinned to cdd3b7b04850fa9bb7faf8f2187edd279cc96507. Order: merge LoRA→prune→pack→legacy scale compatibility→inference. Packing BEFORE scale subclassing prevents skipping pruned FFNs. Every model records actual FFN widths, all216packed layer names/count, bytes and state hash. Storage is INT8; computation stays FP16.

Seed42 reset before every caption/warmup/measured forward; FP16, merged LoRA, x4/process512/AdaIN;2warmups/5CUDA-synchronized measured forwards. Only text encoder/VAE/UNet forward is timed; captions, loading, preprocessing, transfers, saving/Drive and metrics are excluded. CUDA allocator peaks include resident RAM+OSEDiff; logical tensor bytes exclude RAM and are not peak memory or disk checkpoint bytes.

Saved PNGs are compared with unchanged paired HR using shared PSNR-Y/SSIM-Y (same pinned definitions). LPIPS stays **pending/null**, exported for the established local CPU AlexNet-v0.1 environment. Audited SPAN/bicubic summaries are included as references; this notebook never reruns them. Never label pilot results as full100 or baseline-agreement scores as HR scores.

**Saving:** first save PNG/raw timings locally; copy each to Drive and verify hashes; write a small completion record last. Rerunning a variant validates identity/config/model/files before skipping. Unsealed partial image files are retained under `partials/`; the image is recomputed. No existing completion is silently overwritten. One writer per experiment. Exports are optional per variant and do not wait for the others.

Estimated Drive budget~2GB for831PNG outputs+records/code/input snapshots and one ZIP per main/pilot variant, plus reserve; extra exports/partials add space. Models (~11GB) and environments remain TEMPORARY. No cloud execution has been performed by the preparer. Local syntax/operator/save/skip/metric tests do not establish CUDA execution success.
''')
    code('''# SETUP A — mount Drive; NEW experiment, separate from all earlier runs
from google.colab import drive,files
from pathlib import Path,PurePosixPath
import os,sys,json,hashlib,zipfile,stat,subprocess,shutil,time,uuid
drive.mount('/content/drive')
MODE='new' # Later: 'resume' with the SAME experiment name; no code/config migration.
EXPERIMENT='simple_20261207_v1'
DRIVE=Path('/content/drive/MyDrive/CAP6411_Team19/simple_experiments')/EXPERIMENT
LOCAL=Path('/content/team19_simple')/EXPERIMENT
assert MODE in ('new','resume') and '/' not in EXPERIMENT
if MODE=='new':DRIVE.mkdir(parents=True,exist_ok=False)
else:assert (DRIVE/'experiment.json').exists(),'Resume requires this notebook’s completed setup'
LOCAL.mkdir(parents=True,exist_ok=True)
os.chdir('/content');os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
CACHE=Path('/content/osediff-cache');CACHE.mkdir(exist_ok=True)
for name,rel in {'HF_HOME':'huggingface','HF_HUB_CACHE':'huggingface/hub','UV_CACHE_DIR':'uv','UV_PYTHON_INSTALL_DIR':'python','PIP_CACHE_DIR':'pip','TORCH_HOME':'torch','XDG_CACHE_HOME':'xdg','TMPDIR':'tmp','TRITON_CACHE_DIR':'triton','CUDA_CACHE_PATH':'cuda'}.items():
    path=CACHE/rel;path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
os.environ.pop('TRANSFORMERS_CACHE',None);os.environ.pop('HF_HUB_OFFLINE',None);os.environ['MPLBACKEND']='Agg'
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
assert 'T4' in gpu,'Select a T4 GPU to preserve the established comparison'
print('NEW experiment Drive:',DRIVE,'Temporary computation:',LOCAL)
print('Models/caches/venvs stay under /content. No old experiment is touched.')
''','Setup A')
    code('''# SETUP B — frozen100pairs+pilot manifest; verify every input and code hash
BUNDLE=LOCAL/'input'
if not BUNDLE.exists():
    BUNDLE.mkdir()
    if MODE=='resume':
        shutil.copytree(DRIVE/'code',BUNDLE,dirs_exist_ok=True)
        shutil.copytree(DRIVE/'data',BUNDLE/'data')
    else:
        uploaded=files.upload() # Upload ONLY osediff_simple_input.zip.
        assert len(uploaded)==1
        name=next(iter(uploaded));assert hashlib.sha256(uploaded[name]).hexdigest()=='''+repr(checksum)+'''
        with zipfile.ZipFile(name) as z:
            assert z.testzip() is None;seen=set()
            for info in z.infolist():
                p=PurePosixPath(info.filename)
                assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in info.filename and not stat.S_ISLNK(info.external_attr>>16)
                assert info.filename not in seen;seen.add(info.filename)
            z.extractall(BUNDLE)
        for n,h in json.loads((BUNDLE/'bundle_checksums.json').read_text()).items():assert hashlib.sha256((BUNDLE/n).read_bytes()).hexdigest()==h
for n,h in json.loads((BUNDLE/'checksums.json').read_text()).items():assert hashlib.sha256((BUNDLE/n).read_bytes()).hexdigest()==h
sys.path.insert(0,str(BUNDLE/'scripts'))
from simple_sr_io import sha,load,copy_verified
for pair in load(BUNDLE/'manifests/realsr_full100.json')['pairs']:
    for k in ('lr','hr'):assert sha(BUNDLE/'data'/pair[k]['path'])==pair[k]['sha256']
print('Verified100pairs and source bundle; pilot10 has its separate frozen manifest.')
# Each subprocess log is saved locally, then copied to Drive after it exits (including failure).
def run_logged(command,label):
    log=LOCAL/'logs'/(label+'_'+uuid.uuid4().hex[:8]+'.log');log.parent.mkdir(exist_ok=True)
    tail=[]
    with log.open('x') as f:
        process=subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:
            f.write(line);f.flush();tail=(tail+[line])[-60:];print(line.rstrip(),flush=True)
        process.wait()
    copy_verified(log,DRIVE/'logs'/log.name)
    if process.returncode:raise RuntimeError(''.join(tail)+f'\\nSaved log: {DRIVE/"logs"/log.name}')
    return log
''','Setup B')
    code('''# SETUP C — inspect/reuse a COMPATIBLE existing environment; otherwise fresh pinned setup
candidates=[Path('/content/osediff-persistent-venv/bin/python'),Path('/content/osediff-venv/bin/python'),Path('/content/team19-simple-venv/bin/python')]
PYTHON=None
for candidate in candidates:
    if not candidate.exists():continue
    attempt=subprocess.run([candidate,'-B',BUNDLE/'scripts/simple_runtime_probe.py'],capture_output=True,text=True)
    try:inspection=json.loads(attempt.stdout.strip().splitlines()[-1])
    except Exception:inspection={'compatible':False,'reason':attempt.stderr[-500:]}
    print('Inspect',candidate,inspection)
    if inspection.get('compatible'):PYTHON=candidate;break
if PYTHON is None:
    # Old environments are NEVER upgraded or overwritten.
    UV=Path('/content/osediff-bootstrap-uv-0.13.13/bin/uv')
    if not UV.exists():run_logged([sys.executable,'-m','pip','install','--target',UV.parent.parent,'uv==0.13.13'],'bootstrap_uv')
    run_logged([UV,'python','install','cpython-3.10.22-linux-x86_64-gnu'],'python31022')
    target=Path('/content/team19-simple-venv')
    if target.exists():target=Path('/content')/('team19-simple-venv_'+uuid.uuid4().hex[:8])
    run_logged([UV,'venv',target,'--python','3.10.22'],'new_venv');PYTHON=target/'bin/python'
    lock=BUNDLE/'reference/requirements_resolved.txt'
    run_logged([UV,'pip','install','--python',PYTHON,'--dry-run','-r',lock],'resolve_locked_environment')
    run_logged([UV,'pip','install','--python',PYTHON,'-r',lock],'install_fresh_locked_environment')
inspection=json.loads(subprocess.check_output([PYTHON,'-B',BUNDLE/'scripts/simple_runtime_probe.py'],text=True).strip().splitlines()[-1]);assert inspection['compatible'],inspection
# Reuse only a pinned checkout with the recognized portable RAM patch; never reset an existing repo.
UPSTREAM='cdd3b7b04850fa9bb7faf8f2187edd279cc96507'
REPO=None
for candidate in [Path('/content/OSEDiff_persistent'),Path('/content/OSEDiff'),Path('/content/OSEDiff_simple')]:
    if not (candidate/'.git').exists():continue
    head=subprocess.check_output(['git','-C',candidate,'rev-parse','HEAD'],text=True).strip()
    changed=subprocess.check_output(['git','-C',candidate,'diff','HEAD','--name-only'],text=True).splitlines()
    if head!=UPSTREAM or not set(changed)<={'ram/models/utils.py'}:continue
    original=subprocess.check_output(['git','-C',candidate,'show','HEAD:ram/models/utils.py'],text=True)
    old="BertTokenizer.from_pretrained('/home/notebook/data/group/LowLevelLLM/LLM/bert-base-uncased', local_files_only=True)"
    portable="BertTokenizer.from_pretrained('bert-base-uncased')"
    known_bad="BertTokenizer.from_pretrained('bert-base-uncased',local_files_only=a.repair_small_assets_only)"
    if (candidate/'ram/models/utils.py').read_text() not in (original,original.replace(old,portable),original.replace(old,known_bad)):
        print('Preserved checkout with unknown RAM patch:',candidate);continue
    REPO=candidate;break
if REPO is None:
    REPO=Path('/content/OSEDiff_simple')
    if REPO.exists():REPO=Path('/content')/('OSEDiff_simple_'+uuid.uuid4().hex[:8])
    run_logged(['git','clone','https://github.com/cswry/OSEDiff.git',REPO],'clone_upstream')
    run_logged(['git','-C',REPO,'checkout','--detach',UPSTREAM],'pin_upstream')
print('Selected existing/pinned model Python:',PYTHON,'Checkout:',REPO)
''','Setup C')
    code('''# SETUP D — reuse hash-matching weights; provision COMPLETE tokenizer/config assets
# Missing assets only; hashes/revision never silently change. Offline tokenizer test precedes READY.
log=run_logged([PYTHON,'-B',BUNDLE/'scripts/simple_osediff_setup.py','--bundle',BUNDLE,'--repo',REPO,'--drive',DRIVE,'--local',LOCAL],'validate_assets_data_and_offline_tokenizer')
STATE=Path(next(line.split('=',1)[1] for line in log.read_text().splitlines() if line.startswith('RUNTIME_STATE=')))
print('Runtime state:',STATE)
def run_variant(cohort,variant):
    return run_logged([PYTHON,'-B',BUNDLE/'scripts/simple_osediff_runner.py','--state',STATE,'--cohort',cohort,'--variant',variant],cohort+'_'+variant)
def score_variant(cohort,variant):
    return run_logged([PYTHON,'-B',BUNDLE/'scripts/simple_osediff_results.py','--state',STATE,'--cohort',cohort,'--variant',variant,'--action','score'],cohort+'_'+variant+'_quality')
def export_variant(cohort,variant):
    log=run_logged([PYTHON,'-B',BUNDLE/'scripts/simple_osediff_results.py','--state',STATE,'--cohort',cohort,'--variant',variant,'--action','export'],cohort+'_'+variant+'_export')
    archive=Path(next(line.split('=',1)[1] for line in log.read_text().splitlines() if line.startswith('DOWNLOAD_ZIP=')))
    print('Already verified on Drive. Download:',archive);files.download(str(archive))
''','Setup D')
    md('''## Phase1 — combined pilot10 parity
Run the smoke cells first. Inspect the compression proof (reduced FFN widths, all216packed layers including32FFN projections, logical bytes) and finite512×512RGB output/HR metric range checks. Smoke is separate evidence, not part of pilot means. Then complete each combined pilot independently; export/download immediately after its scoring cell if desired.''')
    for cohort,tag,title in [('smoke','combined5','One-image combined5 smoke'),('pilot10','combined5','Combined5 pilot10'),('pilot10','combined10','Combined10 pilot10'),('pilot10','combined20','Combined20 pilot10')]:
        md('### '+title)
        code(f"# {title}: inference ONLY this variant\nrun_variant({cohort!r},{tag!r})\n",title+' inference')
        code(f"# {title}: shared HR PSNR-Y/SSIM-Y\nscore_variant({cohort!r},{tag!r})\n",title+' scoring')
        code(f"# {title}: independent ZIP (optional download)\nexport_variant({cohort!r},{tag!r})\n",title+' export')
    md('''## Phase2 — full100, one variant per cell
Pilot combined5/10/20 and their HR scoring must be complete. Original establishes the fresh control/prompts. Each following variant requires that original run but does NOT require any other full100 variant. Each has its own score/export cells. No cell launches all variants in a loop. LPIPS remains pending established local scoring after import.''')
    for tag,title in [('original','Original full100 / fresh0% control'),('packed_int8','Quantization-only full100'),('pruned5','Pruning5 full100'),('pruned10','Pruning10 full100'),('pruned20','Pruning20 full100'),('combined5','Combined5 full100'),('combined10','Combined10 full100'),('combined20','Combined20 full100')]:
        md('### '+title)
        code(f"# {title}: ONE variant only\nrun_variant('full100',{tag!r})\n",title+' inference')
        code(f"# {title}: independent shared HR scoring\nscore_variant('full100',{tag!r})\n",title+' scoring')
        code(f"# {title}: independent ZIP/download\nexport_variant('full100',{tag!r})\n",title+' export')
    for i,c in enumerate(cells):c['id']=f'simple-{i:03}'
    notebook.write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'cells':cells},indent=2)+'\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,b in members.items():assert z.read(n)==b
    report={'notebook':str(notebook),'notebook_sha256':sha(notebook.read_bytes()),'bundle':str(archive),'bundle_sha256':checksum,'bundle_bytes':archive.stat().st_size,'code_cells':len(labels),'cell_order':labels,'pilot_pairs':10,'full_pairs':100,'input_pngs':200,'all_input_hashes_dimensions_checked':True,'syntax_checked':True,'imports_no_recovery_framework':True,'cloud_executed':False,'upstream_pin':'cdd3b7b04850fa9bb7faf8f2187edd279cc96507','combined_pin':PIN,'drive_default':'/content/drive/MyDrive/CAP6411_Team19/simple_experiments/simple_20261207_v1'}
    target=args.report or TEAM/'results/simple_colab_preparation.json';assert not target.exists();target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
