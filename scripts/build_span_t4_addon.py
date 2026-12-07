"""Prepare standalone SPAN add-on for the CURRENT Colab runtime. No execution/install."""
import ast,hashlib,json,subprocess,zipfile
from pathlib import Path
TEAM=Path(__file__).resolve().parents[1];PROJECT=TEAM.parent
sha=lambda b:hashlib.sha256(b).hexdigest()

def main():
    notebook=TEAM/'notebooks/span_t4_additive.ipynb';archive=PROJECT/'span_t4_addon.zip'
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--notebook',type=Path);parser.add_argument('--zip',type=Path);parser.add_argument('--report',type=Path);args=parser.parse_args()
    notebook=args.notebook or notebook;archive=args.zip or archive
    assert not notebook.exists() and not archive.exists(),'Fresh output paths required'
    notebook.parent.mkdir(parents=True,exist_ok=True);archive.parent.mkdir(parents=True,exist_ok=True)
    ref=json.loads((TEAM/'results/realsr_final100/environment.json').read_text());assert subprocess.check_output(['git','-C',PROJECT/'SPAN','rev-parse','HEAD'],text=True).strip()==ref['architecture_commit']
    architecture=(PROJECT/'SPAN/basicsr/archs/span_arch.py').read_bytes();weight=(PROJECT/'span_unzipped/spanx4_ch48.pth').read_bytes()
    assert sha(architecture)==ref['architecture_sha256'] and sha(weight)==ref['checkpoint_sha256']
    members={'architecture/span_arch.py':architecture,'weights/spanx4_ch48.pth':weight,'manifests/realsr_full100.json':(TEAM/'manifests/realsr_full100.json').read_bytes(),'reference/m4_environment.json':(TEAM/'results/realsr_final100/environment.json').read_bytes(),'reference/m4_audited_summary.json':(TEAM/'results/realsr_final100/audited_summary.json').read_bytes()}
    for name in ['span_t4_runner.py','span_t4_results.py','simple_sr_io.py','evaluation_metrics.py','score_predictions.py']:
        b=(TEAM/'scripts'/name).read_bytes();ast.parse(b);members['scripts/'+name]=b
    members['licenses/SPAN_LICENSE.txt']=(PROJECT/'SPAN/LICENSE.txt').read_bytes()
    for f in (PROJECT/'SPAN/LICENSE').rglob('*'):
        if f.is_file():members['licenses/SPAN/'+str(f.relative_to(PROJECT/'SPAN/LICENSE'))]=f.read_bytes()
    for n in ['evaluation_protocol.md','metric_sources/pyiqa_0.1.10_LICENSE']:members['docs/'+n]=(TEAM/'docs'/n).read_bytes()
    members['checksums.json']=(json.dumps({n:sha(b) for n,b in members.items()},indent=2)+'\n').encode()
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in members.items():z.writestr(n,b)
    checksum=sha(archive.read_bytes());cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s):ast.parse(s);cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)})
    md('''# Additive standalone SPAN T4 — CURRENT working Colab runtime
Append these cells to the existing working notebook, or attach this add-on to the same runtime. It reuses the actual model Python and frozen100inputs. **No pip/uv install, environment upgrade, model download or OSEDiff rerun.** Upload the small SPAN add-on ZIP (checkpoint included); it stays under temporary /content, never Drive/Git.

Exact M4 official SPAN architecture c77a5917759f09e66fbc7124220c5afc5ee221e5 / ch48 x4 / img_range255 / default RGB mean / params_ema strict. Only registry import/decorator removed in memory. Repeated fusion is retained on every forward. LR128→HR512; raw finite preflight before timing; saved clamp/round RGB PNGs scored against paired HR with shared definitions.

**Separate FP32 and FP16 subprocesses**, batch1,2warmups/5synchronized forwards per image. One finite preflight forward per image is unmeasured. No autocast; TF32 disabled/recorded. The FP32 comparison to FP16 OSEDiff is NOT precision matched. FP16 labels also do not imply identical internal arithmetic/pipeline. Timing excludes loading/preprocessing/transfers/preflight/PNG/Drive/metrics.

SPAN runs alone: no OSEDiff/RAM imported or allocated in its child process. Before launch, block other CUDA processes; an empty host-only CUDA context may remain if it has no model allocations. No processes/models are automatically killed/deleted. Model/input/activations/fusion allocator peaks are standalone-SPAN scope; OSEDiff's recorded pipeline memory includes resident text/VAE/UNet and separate RAM. Those scopes differ and are not total device memory.

After EVERY image, locally saved PNG/raw timings/memory records are copied to Drive and rehashed; completion JSON is written last. Per-precision image/config checks allow verified skips; partials are preserved. Model weights stay temporary. Quality/export cells are separate and per precision. LPIPS is deferred to established local CPU metrics after import. This notebook is prepared, not CUDA execution-validated by the assistant.
''')
    code('''# CELL 1 — current runtime, frozen inputs, upload checkpoint bundle (NO installs)
from pathlib import Path,PurePosixPath
from google.colab import files
import os,sys,json,hashlib,zipfile,stat,subprocess,uuid,shutil
SPAN_PYTHON=Path(globals().get('PYTHON','/content/team19-simple-venv/bin/python'))
SPAN_PARENT=Path(globals().get('DRIVE','/content/drive/MyDrive/CAP6411_Team19/simple_experiments/simple_20261207_v1'))
SPAN_SOURCE_DATA=Path(globals().get('BUNDLE','/content/team19_simple/simple_20261207_v1/input'))/'data'
if not SPAN_SOURCE_DATA.is_dir():SPAN_SOURCE_DATA=SPAN_PARENT/'data'
assert SPAN_PYTHON.is_file() and SPAN_SOURCE_DATA.is_dir() and SPAN_PARENT.is_dir(),'Use the CURRENT working runtime/Drive and existing verified inputs'
SPAN_MODE='new' # Later use resume with the SAME SPAN_RUN.
SPAN_RUN='span_t4_20261207_v1'
SPAN_DRIVE=SPAN_PARENT/'span_t4'/SPAN_RUN
if SPAN_MODE=='new':SPAN_DRIVE.mkdir(parents=True,exist_ok=False)
else:assert SPAN_MODE=='resume' and SPAN_DRIVE.is_dir()
SPAN_LOCAL=Path('/content')/('span_t4_work_'+uuid.uuid4().hex[:8]);SPAN_LOCAL.mkdir()
os.chdir('/content');sys.dont_write_bytecode=True;os.environ['PYTHONDONTWRITEBYTECODE']='1'
uploaded=files.upload() # Upload ONLY span_t4_addon.zip (checkpoint included).
assert len(uploaded)==1
name=next(iter(uploaded));assert hashlib.sha256(uploaded[name]).hexdigest()=='''+repr(checksum)+'''
SPAN_ADDON=SPAN_LOCAL/'addon';SPAN_ADDON.mkdir()
with zipfile.ZipFile(name) as z:
    assert z.testzip() is None;seen=set()
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in info.filename and not stat.S_ISLNK(info.external_attr>>16)
        assert info.filename not in seen;seen.add(info.filename)
    z.extractall(SPAN_ADDON)
for n,h in json.loads((SPAN_ADDON/'checksums.json').read_text()).items():assert hashlib.sha256((SPAN_ADDON/n).read_bytes()).hexdigest()==h,n
sys.path.insert(0,str(SPAN_ADDON/'scripts'))
from simple_sr_io import sha,copy_verified,load
SPAN_DATA=SPAN_LOCAL/'data'
for pair in load(SPAN_ADDON/'manifests/realsr_full100.json')['pairs']:
    for kind in ('lr','hr'):
        item=pair[kind];source=SPAN_SOURCE_DATA/item['path'];assert sha(source)==item['sha256']
        copy_verified(source,SPAN_DATA/item['path']) # Compute/read from temporary runtime, not Drive.
probe=json.loads(subprocess.check_output([SPAN_PYTHON,'-c',"import torch,numpy,PIL,json;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'numpy':numpy.__version__,'pillow':PIL.__version__}))"],text=True).strip().splitlines()[-1])
assert probe['torch'].split('+')[0]=='2.0.1' and probe['cuda']=='11.7' and 'T4' in probe['gpu'],probe
print('Reuse environment:',SPAN_PYTHON,probe)
print('Standalone SPAN output:',SPAN_DRIVE)
''')
    code('''# CELL 2 — GPU isolation check and subprocess/log helpers (does NOT launch inference)
def span_gpu_isolation():
    allowed=None
    host_torch=sys.modules.get('torch')
    if host_torch is not None and host_torch.cuda.is_initialized():
        assert host_torch.cuda.memory_allocated()==0,'Host has resident tensors/models. Finish/release them explicitly; no automatic deletion.'
        host_torch.cuda.empty_cache();allowed=os.getpid()
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    for line in text.splitlines():
        if not line.strip():continue
        pid,memory=line.split(',')[:2]
        assert allowed is not None and int(pid)==allowed,('Another/nonempty GPU process is resident. Do not benchmark alongside OSEDiff/RAM:',line)
    return allowed,text

def span_logged(command,label):
    path=SPAN_LOCAL/'logs'/(label+'_'+uuid.uuid4().hex[:8]+'.log');path.parent.mkdir(exist_ok=True);tail=[]
    with path.open('x') as f:
        process=subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:f.write(line);f.flush();tail=(tail+[line])[-60:];print(line.rstrip(),flush=True)
        process.wait()
    copy_verified(path,SPAN_DRIVE/'logs'/path.name)
    if process.returncode:raise RuntimeError(''.join(tail)+f'\\nPreserved log: {SPAN_DRIVE/"logs"/path.name}')
    return path

def span_benchmark(precision):
    allowed,processes=span_gpu_isolation();print('Pre-run GPU processes (no OSEDiff/RAM):',processes or '(none)')
    cmd=[SPAN_PYTHON,'-B',SPAN_ADDON/'scripts/span_t4_runner.py','--addon',SPAN_ADDON,'--data',SPAN_DATA,'--drive',SPAN_DRIVE,'--local',SPAN_LOCAL,'--precision',precision]
    if allowed is not None:cmd+=['--allowed-empty-context-pid',str(allowed)]
    return span_logged(cmd,precision)

def span_score(precision):
    return span_logged([SPAN_PYTHON,'-B',SPAN_ADDON/'scripts/span_t4_results.py','--addon',SPAN_ADDON,'--data',SPAN_DATA,'--drive',SPAN_DRIVE,'--local',SPAN_LOCAL,'--precision',precision,'--action','score'],precision+'_score')

def span_export(precision):
    log=span_logged([SPAN_PYTHON,'-B',SPAN_ADDON/'scripts/span_t4_results.py','--addon',SPAN_ADDON,'--data',SPAN_DATA,'--drive',SPAN_DRIVE,'--local',SPAN_LOCAL,'--precision',precision,'--action','export'],precision+'_export')
    target=Path(next(line.split('=',1)[1] for line in log.read_text().splitlines() if line.startswith('SPAN_DOWNLOAD=')))
    files.download(str(target))
span_gpu_isolation()
''')
    for precision in ('fp32','fp16'):
        md('## Standalone SPAN '+precision.upper())
        code(f"# {precision.upper()} ONLY — finite preflight, then100images,2warmups/5timings each\nspan_benchmark({precision!r})\n")
        code(f"# Shared saved-PNG HR PSNR-Y/SSIM-Y (separate process, untimed)\nspan_score({precision!r})\n")
        code(f"# Independent export including every prediction/raw timing/memory/config/source record\nspan_export({precision!r})\n")
    for i,c in enumerate(cells):c['id']=f'span-t4-{i:03}'
    notebook.write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'cells':cells},indent=2)+'\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,b in members.items():assert z.read(n)==b
    report={'notebook':str(notebook),'notebook_sha256':sha(notebook.read_bytes()),'bundle':str(archive),'bundle_sha256':checksum,'bundle_bytes':archive.stat().st_size,'architecture_commit':ref['architecture_commit'],'architecture_sha256':ref['architecture_sha256'],'checkpoint_sha256':ref['checkpoint_sha256'],'checkpoint_file_bytes':len(weight),'separate_precision_subprocesses':['fp32','fp16'],'source_and_notebook_syntax_validated':True,'checkpoint_and_architecture_match_verified_M4':True,'cuda_execution_validated':False,'no_local_SPAN_forward_or_benchmark':True,'no_dependency_install_or_cloud_launch':True}
    p=args.report or TEAM/'results/span_t4_preparation.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
