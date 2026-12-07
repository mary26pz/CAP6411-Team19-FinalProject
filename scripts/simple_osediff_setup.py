"""Straightforward environment/asset validation; new experiment only, no migrations."""
import argparse,importlib.metadata,json,os,shutil,subprocess,sys,uuid
from pathlib import Path
from simple_sr_io import sha,load,write,copy_verified,canonical,immutable_json
from simple_runtime_probe import probe
from simple_tokenizer_assets import ensure_small_assets,validate_offline,required_spec
UPSTREAM='cdd3b7b04850fa9bb7faf8f2187edd279cc96507';COMBINED='1768444c245a969334c80ff981fba32cc2a0b525'
PROTOCOL={'seed':42,'precision':'fp16','merge_lora':True,'upscale':4,'process_size':512,'align_method':'adain','warmup':2,'repeats':5,'alignment':32,'region':'all','rng_reset':'before every caption and every warmup/measured forward'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--drive',type=Path,required=True);p.add_argument('--local',type=Path,required=True);a=p.parse_args()
    bundle=a.bundle.resolve();repo=a.repo.resolve();drive=a.drive.resolve();local=a.local.resolve();local.mkdir(parents=True,exist_ok=True)
    env=probe();assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==UPSTREAM
    # The known portable RAM tokenizer patch only. Also recognize the previous broken repair literal.
    path=repo/'ram/models/utils.py';original=subprocess.check_output(['git','-C',str(repo),'show','HEAD:ram/models/utils.py'],text=True)
    old="BertTokenizer.from_pretrained('/home/notebook/data/group/LowLevelLLM/LLM/bert-base-uncased', local_files_only=True)"
    portable="BertTokenizer.from_pretrained('bert-base-uncased')"
    broken="BertTokenizer.from_pretrained('bert-base-uncased',local_files_only=a.repair_small_assets_only)"
    assert path.read_text() in (original,original.replace(old,portable),original.replace(old,broken)), 'Unknown RAM source patch; preserve it and inspect'
    if path.read_text()!=original.replace(old,portable):path.write_text(original.replace(old,portable))
    changes=subprocess.check_output(['git','-C',str(repo),'diff','HEAD','--name-only'],text=True).splitlines();assert set(changes)<={'ram/models/utils.py'}
    ref=load(bundle/'reference/environment.json');expected={n.removeprefix('preset/models/'):h for n,h in ref['model_file_sha256'].items() if '/.cache/' not in n and not n.endswith('osediff_face.pkl')}
    spec=required_spec(bundle)
    for rel,record in spec['files'].items():
        n='sd21-base/'+rel
        if n in expected:assert expected[n]==record['sha256']
        expected[n]=record['sha256']
    weights={n:h for n,h in expected.items() if Path(n).suffix in ('.pth','.pkl','.safetensors','.bin')}
    candidates=[Path('/content/osediff-assets'),Path('/content/OSEDiff_persistent/preset/models'),Path('/content/OSEDiff/preset/models'),Path('/content/team19-simple-assets')]
    usable=[]
    for candidate in candidates:
        if candidate.exists() and all(not (candidate/n).exists() or sha(candidate/n)==h for n,h in weights.items()):
            usable.append((sum((candidate/n).stat().st_size for n in weights if (candidate/n).exists()),candidate))
    assets=max(usable,key=lambda x:x[0])[1] if usable else Path('/content')/('team19-simple-assets_'+uuid.uuid4().hex[:6])
    assert assets.resolve().is_relative_to('/content') and not assets.resolve().is_relative_to('/content/drive')
    assets.mkdir(parents=True,exist_ok=True)
    missing=sum(ref['model_file_bytes'].get('preset/models/'+n,1024**2) for n in expected if not (assets/n).exists())
    assert shutil.disk_usage(assets).free>missing+2*1024**3,'Insufficient temporary runtime disk'
    from huggingface_hub import hf_hub_download
    for n,h in expected.items():
        target=assets/n
        if target.exists():assert sha(target)==h,('Existing mismatched asset preserved',target);continue
        if n in ('osediff.pkl','DAPE.pth'):shutil.copy2(repo/'preset/models'/n,target)
        elif n=='ram_swin_large_14m.pth':hf_hub_download(repo_id='xinyu1205/recognize-anything',repo_type='space',filename=n,local_dir=str(assets))
        elif n.startswith('sd21-base/'):hf_hub_download(repo_id=spec['repo_id'],revision=spec['revision'],filename=n.removeprefix('sd21-base/'),local_dir=str(assets/'sd21-base'))
        else:raise RuntimeError(n)
        assert sha(target)==h,('Wrong model/config hash',target)
    ensure_small_assets(bundle,assets,download=True);offline=validate_offline(bundle,assets)
    from transformers import BertTokenizer
    tokenizer=BertTokenizer.from_pretrained('bert-base-uncased');ram_dir=assets/'ram_tokenizer'
    if not ram_dir.exists():tokenizer.save_pretrained(ram_dir)
    assert tokenizer.get_vocab()==BertTokenizer.from_pretrained(ram_dir,local_files_only=True).get_vocab()
    expected.update({str(f.relative_to(assets)):sha(f) for f in ram_dir.rglob('*') if f.is_file()})
    # Verify all100 frozen inputs and the10-pair subset, without resizing or recropping references.
    from score_predictions import verify_manifest
    full=load(bundle/'manifests/realsr_full100.json');pilot=load(bundle/'manifests/realsr_pilot10.json')
    verify_manifest(full,bundle/'data');verify_manifest(pilot,bundle/'data');assert len(full['pairs'])==100 and len(pilot['pairs'])==10
    assert {p['filename'] for p in pilot['pairs']}<={p['filename'] for p in full['pairs']}
    files={n:sha(repo/n) for n in subprocess.check_output(['git','-C',str(repo),'ls-files'],text=True).splitlines() if Path(n).suffix in ('.py','.json') and not n.startswith('preset/') and (repo/n).is_file()}
    config={'protocol':PROTOCOL,'upstream_commit':UPSTREAM,'combined_commit':COMBINED,'package_sha256':load(bundle/'checksums.json'),
            'manifest_sha256':{s:sha(bundle/'manifests'/('realsr_'+s+'.json')) for s in ('pilot10','full100')},
            'asset_sha256':expected,'sd21_provenance':spec,'runtime_source_sha256':files,'core_environment':{'python':env['python'],'packages':env['packages'],'cuda':env['cuda'],'device_class':'T4'},
            'timing_scope':'Synchronized OSEDiff forward (text encoding/VAE/UNet), excluding RAM captions/preprocess/transfers/load/save/Drive/metrics',
            'memory_scope':'CUDA process allocator peaks during forwards, including resident OSEDiff and RAM; not total GPU memory',
            'footprint_scope':'Unique registered OSEDiff parameter/buffer bytes; excludes separate RAM and activations; separate from original checkpoint disk bytes',
            'credits':{'pruning_combined':'Farhan Mahbub','INT8_packing':'Mary-Elena Perez','paired_evaluation_integration':'Aisha Fathalla'}}
    immutable_json(local/'experiment.json',drive/'experiment.json',config)
    immutable_json(local/'tokenizer_validation.json',drive/'tokenizer_validation.json',{k:v for k,v in offline.items() if k!='sys_executable'})
    for rel in load(bundle/'checksums.json'):copy_verified(bundle/rel,drive/'code'/rel)
    copy_verified(bundle/'checksums.json',drive/'code/checksums.json')
    for pair in full['pairs']:
        for kind in ('lr','hr'):copy_verified(bundle/'data'/pair[kind]['path'],drive/'data'/pair[kind]['path'])
    for n in files:copy_verified(repo/n,drive/'runtime_source'/n)
    environment={'selected_python':sys.executable,'repo':str(repo),'assets':str(assets),'inspection':env,'all_packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},'offline_tokenizer_validation':offline}
    stamp=uuid.uuid4().hex[:8];write(local/('environment_'+stamp+'.json'),environment);copy_verified(local/('environment_'+stamp+'.json'),drive/('environment_'+stamp+'.json'))
    # This runtime-path file is temporary and can be recreated on a later runtime.
    state={'bundle':str(bundle),'repo':str(repo),'assets':str(assets),'drive':str(drive),'local':str(local),'experiment_sha256':sha(drive/'experiment.json')}
    target=local/('runtime_'+stamp+'.json');write(target,state)
    print('SETUP READY: offline tokenizer/components and all data/assets verified.',flush=True);print('RUNTIME_STATE='+str(target),flush=True)
if __name__=='__main__':main()
