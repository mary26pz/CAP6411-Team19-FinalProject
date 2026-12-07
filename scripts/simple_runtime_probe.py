"""Inspect a candidate interpreter without installs or model inference."""
import importlib.metadata,json,sys
CORE={'torch':'2.0.1','torchvision':'0.15.2','numpy':'1.26.4','pillow':'9.5.0','diffusers':'0.25.0','transformers':'4.28.1','peft':'0.9.0','huggingface-hub':'0.25.0','xformers':'0.0.20','einops':'0.7.0','accelerate':'1.15.0','timm':'1.0.31'}

def probe():
    versions={n:importlib.metadata.version(n) for n in CORE}
    assert sys.version_info[:3]==(3,10,22),'Python3.10.22 required'
    for n,v in CORE.items():assert versions[n].split('+')[0]==v,(n,v,versions[n])
    import torch,torchvision,diffusers,transformers,peft
    assert torch.cuda.is_available() and torch.version.cuda=='11.7','CUDA11.7 build/GPU required'
    gpu=torch.cuda.get_device_name(0);assert 'T4' in gpu,'Use T4 for matched OSEDiff timings'
    return {'compatible':True,'python':sys.version.split()[0],'executable':sys.executable,'packages':versions,'cuda':torch.version.cuda,'gpu':gpu}
if __name__=='__main__':
    try:print(json.dumps(probe()))
    except Exception as e:print(json.dumps({'compatible':False,'reason':repr(e),'executable':sys.executable}))
