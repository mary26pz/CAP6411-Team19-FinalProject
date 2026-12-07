"""Standalone SPAN CUDA benchmark; no OSEDiff/RAM imports, no dependency installs."""
import argparse,importlib.metadata,json,os,platform,random,statistics,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from simple_sr_io import sha,load,write,canonical,copy_verified,immutable_json,valid_image,preserve_unsealed
ARCH_COMMIT='c77a5917759f09e66fbc7124220c5afc5ee221e5'
ARCH_SHA='9ff5a8d5b570877a5cdb09e0ca31c9313b2a07177fb63d91d1c02d05c3118cd1'
WEIGHT_SHA='28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402'

def footprint(model):
    ps=list(model.parameters());bs=list(model.buffers());ts={id(t):t for t in ps+bs}
    return {'parameter_count':sum(t.numel() for t in ps),'parameter_bytes':sum(t.numel()*t.element_size() for t in ps),'buffer_bytes':sum(t.numel()*t.element_size() for t in bs),'unique_parameter_buffer_logical_bytes':sum(t.numel()*t.element_size() for t in ts.values()),'definition':'Unique registered parameter/buffer tensor objects, numel*element_size; excludes activations/allocator overhead/unregistered mean and fusion aliases; not peak memory.'}

def seed():random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def completed(root,name,key):
    receipt=root/'complete'/(name+'.json')
    if not receipt.exists():return None
    r=load(receipt);pred=root/'predictions'/name;raw=root/'measurements'/(name+'.json');assert r['identity']==key and r['filename']==name
    assert sha(pred)==r['prediction_sha256'] and sha(raw)==r['measurement_sha256'];valid_image(pred);m=load(raw)
    assert m['filename']==name and m['identity']==key and m['prediction_sha256']==sha(pred)
    assert m['input_shape']==[1,3,128,128] and m['output_shape']==[1,3,512,512] and m['finite_preflight']
    assert m['warmup']==2 and m['repeats']==5 and len(m['latency_ms'])==5 and all(np.isfinite(t) and t>0 for t in m['latency_ms'])
    assert m['median_latency_ms']==statistics.median(m['latency_ms'])
    for k in ('allocated_bytes_per_forward','reserved_bytes_per_forward'):assert len(m[k])==5 and all(isinstance(v,int) and v>0 for v in m[k])
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--addon',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--drive',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--precision',choices=['fp32','fp16'],required=True);p.add_argument('--allowed-empty-context-pid',type=int);a=p.parse_args()
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    assert torch.__version__.split('+')[0]=='2.0.1' and torch.version.cuda=='11.7','Use the existing proven environment; do not upgrade'
    assert not any(n=='ram' or n.startswith('ram.') or n=='updated_osediff' or n.startswith('diffusers') for n in sys.modules)
    torch.cuda.init();torch.cuda.empty_cache();baseline={'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()};assert baseline['allocated']==0 and baseline['reserved']==0,'Fresh subprocess must have no other model allocation'
    gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    allowed={os.getpid()}
    if a.allowed_empty_context_pid:allowed.add(a.allowed_empty_context_pid)
    for line in gpu_processes.splitlines():
        if line.strip():assert int(line.split(',')[0]) in allowed,('Another GPU process is resident; preserve/stop it before SPAN',line)
    addon=a.addon.resolve();drive=a.drive.resolve();local=a.local.resolve();data=a.data.resolve();tag=a.precision
    for n,h in load(addon/'checksums.json').items():assert sha(addon/n)==h
    manifest=load(addon/'manifests/realsr_full100.json')
    from score_predictions import verify_manifest
    pairs=verify_manifest(manifest,data);assert len(pairs)==100
    architecture=addon/'architecture/span_arch.py';checkpoint=addon/'weights/spanx4_ch48.pth'
    assert sha(architecture)==ARCH_SHA and sha(checkpoint)==WEIGHT_SHA
    source=architecture.read_text();assert source.count('from basicsr.utils.registry import ARCH_REGISTRY')==1 and source.count('@ARCH_REGISTRY.register()')==1
    source=source.replace('from basicsr.utils.registry import ARCH_REGISTRY','').replace('@ARCH_REGISTRY.register()','')
    namespace={'__name__':'standalone_span'};exec(compile(source,str(architecture),'exec'),namespace)
    seed();model=namespace['SPAN'](num_in_ch=3,num_out_ch=3,feature_channels=48,upscale=4,img_range=255.,rgb_mean=(.4488,.4371,.4040))
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);loaded=model.load_state_dict(state['params_ema'],strict=True);assert not loaded.missing_keys and not loaded.unexpected_keys
    dtype=torch.float32 if tag=='fp32' else torch.float16;model.eval().to(device='cuda',dtype=dtype)
    # Explicit precision controls: no autocast; FP32 TF32 disabled and recorded, not claimed matched to OSEDiff FP16.
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    logical=footprint(model);assert logical['parameter_count']==2236728
    config={'model':'official pretrained SPANx4 ch48 params_ema strict','architecture_commit':ARCH_COMMIT,'architecture_sha256':ARCH_SHA,'checkpoint_sha256':WEIGHT_SHA,'checkpoint_file_bytes':checkpoint.stat().st_size,'architecture_adaptation':'Only registry import/decorator removed in memory; repeated weight fusion unchanged',
            'feature_channels':48,'upscale':4,'img_range':255.,'rgb_mean':[.4488,.4371,.4040],'precision':tag,'batch':1,'warmup':2,'repeats':5,'seed':42,'preflight_forwards_per_image':1,
            'input':'Native RGB128x128 -> FP32[0,1] -> requested dtype; no bicubic pre-enlargement','predictions':'Last measured output; CPU float32 clamp/rint*255 -> uint8 RGB PNG, same save convention as M4',
            'manifest_sha256':sha(addon/'manifests/realsr_full100.json'),'source_sha256':load(addon/'checksums.json'),'dtype':str(dtype),'tf32_matmul':False,'tf32_cudnn':False,'autocast':False,
            'torch':torch.__version__,'cuda':torch.version.cuda,'pillow':importlib.metadata.version('pillow'),'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0),
            'timing_scope':'Standalone SPAN forward with repeated fusion; synchronization before/after; excludes loading/preprocessing/transfers/finite preflight/save/Drive/metrics',
            'memory_scope':'Peak CUDA process allocator allocated/reserved during each forward, including SPAN/input/activations/fusion temporaries; no OSEDiff or RAM model in process. Not total GPU memory. Differs from OSEDiff pipeline peaks with RAM and diffusion/text/VAE resident.',
            'comparison_limit':'FP32 SPAN versus FP16 OSEDiff is NOT precision matched; FP16 labels also do not prove identical internal arithmetic or pipeline scope.', 'footprint':logical}
    out=drive/tag;work=local/tag;immutable_json(work/'config.json',out/'config.json',config)
    env={'sys_executable':sys.executable,'python':sys.version,'platform':platform.platform(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},'gpu_processes_before_model_load':gpu_processes,'allocator_baseline_before_model':baseline,'process_pid':os.getpid(),'allowed_host_empty_context_pid':a.allowed_empty_context_pid,'cudnn':torch.backends.cudnn.version(),'cudnn_deterministic':torch.backends.cudnn.deterministic,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()}
    stamp=uuid.uuid4().hex[:8];write(work/('environment_'+stamp+'.json'),env);copy_verified(work/('environment_'+stamp+'.json'),out/('environment_'+stamp+'.json'))
    for n in load(addon/'checksums.json'):
        if not n.startswith('weights/'):copy_verified(addon/n,drive/'code'/n)
    for i,pair in enumerate(pairs):
        name=pair['filename'];key=canonical({'config':canonical(config),'pair':pair})
        if completed(out,name,key):print('SPAN VERIFIED SKIP',tag,name,flush=True);continue
        preserve_unsealed(out,name);attempt=work/'local_images'/(Path(name).stem+'_'+uuid.uuid4().hex[:8]);attempt.mkdir(parents=True)
        with Image.open(data/pair['lr']['path']) as im:lr=np.array(im)
        x=torch.from_numpy(lr.astype(np.float32)/255.).permute(2,0,1).unsqueeze(0).to(device='cuda',dtype=dtype)
        timings=[];allocated=[];reserved=[]
        try:
            with torch.inference_mode():
                seed();check=model(x);torch.cuda.synchronize();assert list(check.shape)==[1,3,512,512] and torch.isfinite(check).all(), 'Finite-output preflight failed; no precision fallback';del check
                assert footprint(model)==logical
                for _ in range(2):seed();warm=model(x);del warm
                for j in range(5):
                    seed();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();result=model(x);torch.cuda.synchronize()
                    timings.append((time.perf_counter()-start)*1000);allocated.append(torch.cuda.max_memory_allocated());reserved.append(torch.cuda.max_memory_reserved());assert torch.isfinite(result).all()
                    if j<4:del result
                pixels=np.rint(np.clip(result[0].float().cpu().numpy().transpose(1,2,0),0,1)*255).astype(np.uint8);del result
            Image.fromarray(pixels).save(attempt/name);valid_image(attempt/name)
            m={'filename':name,'identity':key,'input_lr_sha256':pair['lr']['sha256'],'input_hr_sha256':pair['hr']['sha256'],'precision':tag,'input_shape':[1,3,128,128],'output_shape':[1,3,512,512],'finite_preflight':True,'seed':42,'warmup':2,'repeats':5,'latency_ms':timings,'median_latency_ms':statistics.median(timings),'allocated_bytes_per_forward':allocated,'reserved_bytes_per_forward':reserved,'prediction_sha256':sha(attempt/name)}
            write(attempt/'measurement.json',m);copy_verified(attempt/name,out/'predictions'/name);copy_verified(attempt/'measurement.json',out/'measurements'/(name+'.json'))
            receipt={'filename':name,'identity':key,'prediction_sha256':sha(out/'predictions'/name),'measurement_sha256':sha(out/'measurements'/(name+'.json'))};write(attempt/'complete.json',receipt);copy_verified(attempt/'complete.json',out/'complete'/(name+'.json'));assert completed(out,name,key)
            print(f'SPAN SAVED VERIFIED {tag} {i+1}/100 {name} {statistics.median(timings):.3f}ms',flush=True)
        except BaseException as e:
            failure={'filename':name,'precision':tag,'exception':repr(e),'no_cpu_or_precision_fallback':True};write(attempt/'failure.json',failure);copy_verified(attempt/'failure.json',out/'failures'/(name+'_'+uuid.uuid4().hex[:8]+'.json'));raise
    print('SPAN VARIANT COMPLETE',tag,flush=True)
if __name__=='__main__':main()
