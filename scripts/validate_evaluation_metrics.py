"""Compare lightweight metrics with pinned upstream function/class bodies.

Imports no PyIQA framework: selects definitions by AST from archived sources.
"""
import ast
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from evaluation_metrics import quality_metrics, rgb_tensor

ROOT = Path(__file__).resolve().parents[1]


def reference_namespace():
    ns = {'torch':torch, 'nn':torch.nn, 'F':F, 'np':np,
          'to_2tuple':lambda x:(x,x) if isinstance(x,int) else x}
    selected = {
        'utils_color_util':['rgb2ycbcr','to_y_channel'],
        'matlab_utils_functions':['fspecial','filter2'],
        'archs_func_util':['preprocess_rgb'],
        'archs_psnr_arch':['psnr','PSNR'],
        'archs_ssim_arch':['ssim','SSIM'],
    }
    for suffix, names in selected.items():
        path=ROOT/'docs/metric_sources'/('pyiqa_0.1.10_pyiqa_'+suffix+'.py')
        tree=ast.parse(path.read_text())
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        assert len(nodes)==len(names)
        for node in nodes:
            node.decorator_list=[]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns


def main():
    torch.set_num_threads(1)
    ns=reference_namespace()
    psnr=ns['PSNR'](test_y_channel=True,color_space='ycbcr')
    ssim=ns['SSIM'](test_y_channel=True,color_space='ycbcr')
    rng=np.random.default_rng(19)
    a=rng.integers(0,256,(32,35,3),dtype=np.uint8)
    b=np.clip(a.astype(int)+rng.integers(-20,21,a.shape),0,255).astype(np.uint8)
    cases=[('random',a,b),('identity',a,a),
           ('black_white',np.zeros_like(a),np.full_like(a,255))]
    data=ROOT.parent/'data/realsr_osediff'
    from PIL import Image
    with Image.open(data/'test_LR/Canon_001_LR4.png') as im:
        bicubic=np.array(im.resize((512,512),Image.Resampling.BICUBIC))
    with Image.open(data/'test_HR/Canon_001_LR4.png') as im:
        hr=np.array(im)
    cases.append(('real_bicubic_pair',bicubic,hr))
    results=[]
    for name,a,b in cases:
        actual=quality_metrics(a,b)
        with torch.inference_mode():
            expected={'psnr_y_db':psnr(rgb_tensor(a),rgb_tensor(b)).item(),
                      'ssim_y':ssim(rgb_tensor(a),rgb_tensor(b)).item()}
        errors={k:abs(actual[k]-v) for k,v in expected.items()}
        assert errors['psnr_y_db']<=1e-6 and errors['ssim_y']<=1e-12,(name,errors)
        results.append({'case':name,'actual':actual,'reference':expected,'absolute_error':errors})
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/realsr_pilot10_metric_validation.json')
    path=parser.parse_args().output
    assert not path.exists()
    path.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
