"""Audit Farhan's structural pruning + Mary's unchanged INT8 packing.

Important: pack BEFORE accepting legacy scale on plain Linear. Mary's exact-type
eligibility test would otherwise skip MergedScaleLinear. No source algorithms
are patched; adapters are applied only after merging and packing.
"""
import torch
from merged_scale_compat import accept_merged_scale,logical_bytes


def widths(unet):
    result={}
    for n,m in unet.named_modules():
        net=getattr(m,'net',None)
        if isinstance(net,torch.nn.ModuleList) and len(net)>=3 and hasattr(net[0],'proj') and hasattr(net[2],'in_features'):
            result[n]={'input':net[0].proj.in_features,'hidden':net[2].in_features,'gate_output':net[0].proj.out_features,'output':net[2].out_features}
    return result


def pack_checked(unet,pack_unet,PackedLinear,*,pack):
    before=logical_bytes(unet);ww=widths(unet)
    q=pack_unet(unet) if pack else None
    if pack:
        assert q['layers']==len(q['layer_names'])>0 and len(set(q['layer_names']))==q['layers']
        assert logical_bytes(unet)<before
        for name in ww:
            for suffix in ('.net.0.proj','.net.2'):
                target=name+suffix if name else suffix[1:]
                assert target in q['layer_names'] and isinstance(unet.get_submodule(target),PackedLinear),('FFN skipped',target)
        assert all(isinstance(unet.get_submodule(n),PackedLinear) for n in q['layer_names'])
    compatibility=accept_merged_scale(unet,merged_lora=True)
    assert widths(unet)==ww
    return {'ffn_widths':ww,'quantization':q,'scale_compatibility':compatibility,'unet_bytes_before_pack':before,'unet_bytes_after_pack':logical_bytes(unet)}
