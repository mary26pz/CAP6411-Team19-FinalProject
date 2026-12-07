"""Mary's paired-run packed INT8 storage / FP16 compute method.
Extracted unchanged function/class bodies from archived quant_benchmark.py.
No combined compression; use only with pruning ratio zero.
"""
import torch
from torch import nn
import torch.nn.functional as F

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
