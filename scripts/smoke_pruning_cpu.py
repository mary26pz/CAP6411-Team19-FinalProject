"""Operator-only smoke test of pinned Farhan pruning; no OSEDiff model loaded."""
import hashlib,importlib.util,json
from pathlib import Path
import torch

TEAM=Path(__file__).resolve().parents[1]
def main():
 source=TEAM/'docs/pruning_sources/39dc0715b260a748f0c7bde7289a3a95776cb6e4/pruning/feed_forward_pruning.py'
 spec=importlib.util.spec_from_file_location('farhan_pinned_smoke',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 class Gate(torch.nn.Module):
  def __init__(self):super().__init__();self.proj=torch.nn.Linear(16,1280)
  def forward(self,x):v,g=self.proj(x).chunk(2,-1);return v*torch.nn.functional.gelu(g)
 class FF(torch.nn.Module):
  def __init__(self):super().__init__();self.net=torch.nn.ModuleList([Gate(),torch.nn.Dropout(0),torch.nn.Linear(640,16)])
  def forward(self,x):return self.net[2](self.net[1](self.net[0](x)))
 rows=[]
 for ratio in [0.,.05,.1,.2]:
  torch.manual_seed(42);ff=FF().eval();before=sum(p.numel() for p in ff.parameters());state={k:v.clone() for k,v in ff.state_dict().items()};x=torch.randn(2,16);original=ff(x).detach()
  removed=module.prune_geglu_ffn(ff,ratio=ratio,alignment=32)
  actual=ff(x);after=sum(p.numel() for p in ff.parameters())
  assert actual.shape==(2,16) and torch.isfinite(actual).all()
  if ratio==0:
   assert removed==0 and torch.equal(actual,original) and all(torch.equal(v,state[k]) for k,v in ff.state_dict().items())
  else:
   assert after<before and removed==int(640*ratio) and ff.net[0].proj.out_features==2*ff.net[2].in_features
  rows.append({'ratio':ratio,'removed_neurons':removed,'retained_width':ff.net[2].in_features,'parameters_before':before,'parameters_after':after,'finite':True})
 report={'passed':True,'source_commit':'39dc0715b260a748f0c7bde7289a3a95776cb6e4','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
         'torch':torch.__version__,'device':'cpu','rows':rows,'scope':'Synthetic GEGLU operator smoke only. Not an OSEDiff checkpoint/inference smoke and not proof of current Colab torch 2.0.1 compatibility. Runtime preflight and fresh 0% gate remain mandatory.'}
 p=TEAM/'results/pruning_cpu_smoke.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
