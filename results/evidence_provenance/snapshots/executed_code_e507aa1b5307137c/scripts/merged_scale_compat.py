"""Wrapper-only compatibility for plain linear layers after LoRA merging.

Matches the successful archived runner's scale-acceptance behavior. Scale is
unused after adapter merging. No parameters, storage, or pruning sources change.
"""
import torch

class MergedScaleLinear(torch.nn.Linear):
    def forward(self, x, scale=1.0):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def logical_bytes(model):
    return sum(t.numel()*t.element_size() for t in {id(t):t for t in list(model.parameters())+list(model.buffers())}.values())


def accept_merged_scale(unet, *, merged_lora):
    if not merged_lora:raise ValueError('Scale compatibility is only valid after LoRA merging')
    before=[(id(t),t.data_ptr(),t.numel(),t.element_size()) for t in unet.parameters()]
    old_bytes=logical_bytes(unet);changed=[]
    for name,module in unet.named_modules():
        layers=getattr(module,'net',None)
        if isinstance(layers,torch.nn.ModuleList):
            for i,layer in enumerate(layers):
                projection=getattr(layer,'proj',None)
                if type(projection) is torch.nn.Linear:
                    projection.__class__=MergedScaleLinear;changed.append(f'{name}.net.{i}.proj')
                if type(layer) is torch.nn.Linear:
                    layer.__class__=MergedScaleLinear;changed.append(f'{name}.net.{i}')
    assert before==[(id(t),t.data_ptr(),t.numel(),t.element_size()) for t in unet.parameters()]
    assert old_bytes==logical_bytes(unet)
    return {'changed_modules':changed,'logical_bytes_before':old_bytes,'logical_bytes_after':logical_bytes(unet),
            'parameter_identities_and_storage_unchanged':True,'scale':'accepted and unused only after LoRA merging'}
