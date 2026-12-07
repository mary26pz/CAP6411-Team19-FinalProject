import argparse, json, os, runpy, statistics, sys, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Runner is saved outside the upstream repository; make its modules importable.
sys.path.insert(0, os.getcwd())
import osediff

p=argparse.ArgumentParser()
p.add_argument('--mode',choices=['baseline','int8'],required=True)
p.add_argument('--metrics',required=True)
p.add_argument('--warmup',type=int,default=2)
p.add_argument('--repeats',type=int,default=5)
p.add_argument('--seed',type=int,default=42)
a, upstream_args=p.parse_known_args()

def seed_all():
    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

class PackedLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        w=layer.weight.detach().float()
        maximum=w.abs().amax(dim=1,keepdim=True)
        scale=torch.where(maximum>0,maximum/127,torch.ones_like(maximum))
        q=(w/scale).round().clamp(-127,127).to(torch.int8)
        self.register_buffer('qweight',q)
        self.register_buffer('scale',scale)
        self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
        self.compute_dtype=layer.weight.dtype
        self.in_features=layer.in_features
        self.out_features=layer.out_features
    @property
    def weight(self):
        return (self.qweight.float()*self.scale).to(self.compute_dtype)
    def forward(self,x,scale=1.0):
        return F.linear(x,self.weight,self.bias)

def tensor_bytes(m):
    # Logical bytes of unique parameter/buffer tensors, not on-disk size.
    seen=set(); total=0
    for t in list(m.parameters())+list(m.buffers()):
        if id(t) not in seen:
            seen.add(id(t)); total+=t.numel()*t.element_size()
    return total

def eligible(name,m):
    # Avoid active PEFT adapters and their nested base layers if unmerged.
    if any(k in name.lower().split('.') for k in ('base_layer','lora_a','lora_b','lora_embedding_a','lora_embedding_b','modules_to_save')):
        return False
    return type(m) is nn.Linear or (type(m).__name__=='LoRACompatibleLinear' and getattr(m,'lora_layer',None) is None)

def pack_unet(unet):
    targets=[(name,m) for name,m in unet.named_modules() if name and eligible(name,m)]
    if not targets:
        raise RuntimeError('No eligible U-Net linear layers found; inspect architecture.')
    count=0; elems=0; before=0; after=0; names=[]
    for name,m in targets:
        parent_name,_,child=name.rpartition('.')
        parent=unet.get_submodule(parent_name) if parent_name else unet
        replacement=PackedLinear(m)
        before+=tensor_bytes(m); after+=tensor_bytes(replacement)
        elems+=m.weight.numel(); count+=1; names.append(name)
        setattr(parent,child,replacement)
    return dict(layers=count,weight_elements=elems,selected_before_bytes=before,
                selected_after_bytes=after,layer_names=names)

# Minimal CPU unit check before loading large models.
with torch.no_grad():
    test=nn.Linear(16,8).eval()
    packed=PackedLinear(test)
    assert packed.qweight.dtype==torch.int8 and packed.qweight.shape==test.weight.shape
    assert torch.all((packed.weight-test.weight).abs() <= packed.scale/2+1e-6)
    assert packed(torch.randn(2,16)).shape==(2,8)
    assert tensor_bytes(packed)<tensor_bytes(test)

metrics=dict(mode=a.mode,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
             warmup=a.warmup,repeats=a.repeats,seed=a.seed,images=[])
Original=osediff.OSEDiff_test

class BenchModel(Original):
    def __init__(self,args):
        seed_all()
        super().__init__(args)
        self.eval()
        metrics['merge_lora']=bool(args.merge_and_unload_lora)
        metrics['model_before_bytes']=tensor_bytes(self)
        metrics['unet_before_bytes']=tensor_bytes(self.unet)
        if a.mode=='int8':
            with torch.no_grad():
                metrics['quantization']=pack_unet(self.unet)
            assert any(isinstance(m,PackedLinear) for m in self.unet.modules())
        self.eval()
        metrics['model_tensor_bytes']=tensor_bytes(self)
        metrics['unet_tensor_bytes']=tensor_bytes(self.unet)
        torch.cuda.empty_cache()
        print('Model tensor footprint MiB:',metrics['model_tensor_bytes']/2**20,flush=True)

    @torch.no_grad()
    def forward(self,lq,prompt):
        for _ in range(a.warmup):
            seed_all(); warm=super().forward(lq,prompt)
            del warm
        torch.cuda.synchronize()
        times=[]; allocated=[]; reserved=[]
        for i in range(a.repeats):
            seed_all()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            result=super().forward(lq,prompt)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
            allocated.append(torch.cuda.max_memory_allocated())
            reserved.append(torch.cuda.max_memory_reserved())
            if not torch.isfinite(result).all():
                raise RuntimeError('Non-finite inference output')
            if i<a.repeats-1:
                del result
        entry=dict(index=len(metrics['images']),input_tensor_shape=list(lq.shape),
                   prompt=prompt,latency_ms=times,median_latency_ms=statistics.median(times),
                   peak_allocated_bytes=max(allocated),peak_reserved_bytes=max(reserved))
        metrics['images'].append(entry)
        print('BENCHMARK:',entry['median_latency_ms'],'ms; peak allocated MiB:',max(allocated)/2**20,flush=True)
        return result

osediff.OSEDiff_test=BenchModel
seed_all()
sys.argv=['test_osediff.py',*upstream_args]
runpy.run_path('test_osediff.py',run_name='__main__')
assert metrics['images'], 'No images processed'
Path(a.metrics).write_text(json.dumps(metrics,indent=2))
