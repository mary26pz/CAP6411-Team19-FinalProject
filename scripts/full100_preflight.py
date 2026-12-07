"""Fail-closed compatibility check; no installs, source edits or model inference."""
import argparse,hashlib,importlib.metadata,json,os,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--addon',type=Path,required=True)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();assert not a.report.exists()
    addon=a.addon.resolve();repo=a.repo.resolve()
    assert Path(sys.prefix).resolve()==Path('/content/osediff-venv').resolve(),sys.prefix
    ref=json.loads((addon/'reference/environment.json').read_text())
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    assert commit==ref['upstream_commit']=='cdd3b7b04850fa9bb7faf8f2187edd279cc96507'
    current={}
    for line in (addon/'reference/requirements_resolved.txt').read_text().splitlines():
        if '==' not in line: continue
        name,version=line.split('==',1)
        actual=importlib.metadata.version(name);current[name]=actual
        assert actual.split('+')[0]==version.split('+')[0],('Environment drift',name,version,actual)
    assert sys.version_info[:2]==(3,10)
    assert '.'.join(map(str,sys.version_info[:3]))==ref['python'].split()[1]
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    # Permit only the known tokenizer portability patch in the tracked checkout.
    changes=subprocess.check_output(['git','-C',str(repo),'diff','HEAD','--name-only'],text=True).splitlines()
    assert set(changes)<= {'ram/models/utils.py'},('Unexpected tracked source changes',changes)
    original=subprocess.check_output(['git','-C',str(repo),'show','HEAD:ram/models/utils.py'],text=True)
    old="BertTokenizer.from_pretrained('/home/notebook/data/group/LowLevelLLM/LLM/bert-base-uncased', local_files_only=True)"
    new="BertTokenizer.from_pretrained('bert-base-uncased')"
    assert (repo/'ram/models/utils.py').read_text() in [original,original.replace(old,new)]
    for n in ('osediff.py','test_osediff.py'):
        assert (repo/n).read_bytes()==(addon/'source'/('upstream_'+n)).read_bytes()
    verified={}
    for rel,h in ref['model_file_sha256'].items():
        if '/.cache/' in rel:continue
        path=repo/rel;assert path.is_file() and sha(path)==h,rel;verified[rel]=h
    manifest=json.loads((addon/'manifests/realsr_full100.json').read_text())
    sys.path.insert(0,str(addon/'scripts'))
    from score_predictions import verify_manifest
    verify_manifest(manifest,a.bundle/'data')
    assert {p.name for p in (a.bundle/'data/test_LR').glob('*.png')}=={p['filename'] for p in manifest['pairs']}
    os.chdir(repo);sys.path.insert(0,str(repo));sys.path.insert(0,str(addon/'source'))
    import torch
    assert torch.cuda.is_available() and torch.__version__=='2.0.1+cu117',torch.__version__
    assert torch.cuda.get_device_name(0)=='Tesla T4','Use the same device class for matched efficiency'
    import updated_osediff  # Verify the actual pinned imports under the reused environment.
    from pruning.feed_forward_pruning import prune_geglu_ffn
    from merged_scale_compat import accept_merged_scale
    assert Path(updated_osediff.__file__).resolve()==addon/'source/updated_osediff.py'
    # Tiny CPU GEGLU-shaped module checks pruning operators without loading assets.
    class Gate(torch.nn.Module):
        def __init__(self):super().__init__();self.proj=torch.nn.Linear(16,128)
        def forward(self,x,scale=1.0):v,g=self.proj(x,scale).chunk(2,-1);return v*torch.nn.functional.gelu(g)
    class FF(torch.nn.Module):
        def __init__(self):super().__init__();self.net=torch.nn.ModuleList([Gate(),torch.nn.Dropout(0),torch.nn.Linear(64,16)])
        def forward(self,x):return self.net[2](self.net[1](self.net[0](x)),scale=1.0)
    checks=[]
    for ratio in (0.,.05,.1,.2):
        ff=FF().eval();before=sum(t.numel() for t in ff.parameters())
        removed=prune_geglu_ffn(ff,ratio=ratio,alignment=32)
        compatibility=accept_merged_scale(ff,merged_lora=True)
        result=ff(torch.ones(1,16))
        after=sum(t.numel() for t in ff.parameters())
        assert result.shape==(1,16) and torch.isfinite(result).all()
        assert (removed==0 and before==after) if ratio==0 else (removed>0 and after<before)
        checks.append({'ratio':ratio,'removed':removed,'parameters_before':before,'parameters_after':after,'scale_compatibility':compatibility})
    from packed_int8_reference import PackedLinear,tensor_bytes
    linear=torch.nn.Linear(16,8).eval();packed=PackedLinear(linear).eval()
    assert packed.qweight.dtype==torch.int8 and tensor_bytes(packed)<tensor_bytes(linear)
    assert torch.isfinite(packed(torch.ones(1,16),scale=1.)).all()
    report={'passed':True,'source_commit':'39dc0715b260a748f0c7bde7289a3a95776cb6e4','upstream_commit':commit,
            'python':sys.version,'python_executable':sys.executable,'packages':current,
            'model_asset_sha256':verified,'gpu':torch.cuda.get_device_name(0),'synthetic_pruning_checks':checks,
            'limitations':'Import/operator checks passed, but actual checkpoint/UNet pruning still requires the fresh 0% control and variant runs; historical hash equality is diagnostic, not a gate. No packages or source were changed.'}
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Compatibility preflight passed; no environment/source substitution.')

if __name__=='__main__':main()
