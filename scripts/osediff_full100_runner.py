"""Additive benchmark wrapper; uses Farhan's pinned model/pruning sources unchanged.

Model-forward timing follows the paired original/packed run. No quantization.
"""
import argparse,json,random,runpy,statistics,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from merged_scale_compat import accept_merged_scale


def tensor_bytes(model):
    ts={id(t):t for t in list(model.parameters())+list(model.buffers())}
    return sum(t.numel()*t.element_size() for t in ts.values())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--reference-prompts',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--ratio',type=float,required=True,choices=[0.0,0.05,0.1,0.2])
    p.add_argument('--metrics',type=Path,required=True)
    p.add_argument('--limit',type=int,choices=[1,100],default=100)
    p.add_argument('--run-label',required=True)
    p.add_argument('--method',choices=['pruning','packed_int8'],default='pruning')
    p.add_argument('--establish-prompts',action='store_true')
    a,upstream_args=p.parse_known_args()
    assert not a.establish_prompts or (a.method=='pruning' and a.ratio==0)
    assert not a.metrics.exists()
    assert a.method!='packed_int8' or a.ratio==0, 'Combined compression is not implemented'
    assert len(json.loads(a.manifest.read_text())['pairs'])==100
    assert torch.cuda.is_available()
    sys.path.insert(0,str(Path.cwd()))
    sys.path.insert(0,str(a.source))
    import updated_osediff as model_module
    prompts=json.loads(a.reference_prompts.read_text())
    pairs=json.loads(a.manifest.read_text())['pairs']
    names=sorted(pair['filename'] for pair in pairs)[:a.limit]
    def seed_all():
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    metrics={'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'compatibility_module_sha256':hashlib.sha256(Path(__file__).with_name('merged_scale_compat.py').read_bytes()).hexdigest(),
             'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
             'reference_prompts_sha256':hashlib.sha256(a.reference_prompts.read_bytes()).hexdigest(),
             'command_argv':[sys.executable]+sys.argv,
             'run_label':a.run_label,'method':a.method, 'ratio':a.ratio,'seed':42,'warmup':2,'repeats':5,'precision':'fp16','merge_lora':True,
             'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'images':[],
             'source_sha256':{str(p.relative_to(a.source)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in a.source.rglob('*.py') if '__pycache__' not in p.parts},
             'timing_scope':'OSEDiff model forward only; seed reset before interval; CUDA synchronize before/after. Excludes RAM captioning, input preprocessing/transfers, loading, saving and metrics.',
             'memory_scope':'CUDA process allocator peak during measured forward including resident models; not total hardware usage. Logical tensor bytes exclude the separate RAM caption model.'}
    Original=model_module.OSEDiff_test
    class BenchModel(Original):
        def __init__(self,args):
            assert args.seed==42 and args.mixed_precision=='fp16' and args.merge_and_unload_lora
            assert args.upscale==4 and args.process_size==512 and args.align_method=='adain'
            assert args.prune_ffn_ratio==a.ratio and args.prune_ffn_alignment==32 and args.prune_ffn_region=='all'
            seed_all();super().__init__(args);self.eval()
            metrics['model_before_bytes']=tensor_bytes(self)
            metrics['unet_before_bytes']=tensor_bytes(self.unet)
            if a.method=='packed_int8':
                from packed_int8_reference import pack_unet
                with torch.no_grad():
                    metrics['quantization']=pack_unet(self.unet)
                metrics['packed_reference_sha256']=hashlib.sha256(Path(__file__).with_name('packed_int8_reference.py').read_bytes()).hexdigest()
            self.eval()
            metrics['scale_compatibility']=accept_merged_scale(self.unet, merged_lora=bool(args.merge_and_unload_lora))
            metrics['model_tensor_bytes']=tensor_bytes(self)
            metrics['unet_tensor_bytes']=tensor_bytes(self.unet)
            metrics['model_parameter_count']=sum(t.numel() for t in self.parameters())
            metrics['unet_parameter_count']=sum(t.numel() for t in self.unet.parameters())
            metrics['ffn_widths']={n:int(m.net[2].in_features) for n,m in self.unet.named_modules()
                                   if hasattr(m,'net') and isinstance(m.net,torch.nn.ModuleList)
                                   and len(m.net)>=3 and hasattr(m.net[0],'proj') and isinstance(m.net[2],torch.nn.Linear)}
            torch.cuda.empty_cache()
        @torch.no_grad()
        def forward(self,lq,prompt):
            i=len(metrics['images']);name=names[i]
            if name in prompts:
                assert prompt==prompts[name],('Caption mismatch',name,prompt,prompts[name])
            else:
                assert a.establish_prompts, ('Missing fresh-control prompt',name)
            assert list(lq.shape)==[1,3,512,512]
            for _ in range(2):
                seed_all();warm=super().forward(lq,prompt);del warm
            torch.cuda.synchronize()
            times=[];allocated=[];reserved=[]
            for j in range(5):
                seed_all();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter();result=super().forward(lq,prompt);torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
                allocated.append(torch.cuda.max_memory_allocated());reserved.append(torch.cuda.max_memory_reserved())
                assert torch.isfinite(result).all()
                if j<4:del result
            metrics['images'].append({'filename':name,'index':i,'prompt':prompt,'input_tensor_shape':list(lq.shape),
                                      'latency_ms':times,'median_latency_ms':statistics.median(times),
                                      'peak_allocated_bytes':max(allocated),'peak_reserved_bytes':max(reserved),
                                      'allocated_bytes_per_forward':allocated,'reserved_bytes_per_forward':reserved})
            print(f'{a.method} ratio={a.ratio}: {i+1}/{len(names)} {name}, median {statistics.median(times):.3f} ms',flush=True)
            partial=a.metrics.with_name(a.metrics.stem+'_partial.json')
            partial.write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
            return result
    model_module.OSEDiff_test=BenchModel
    seed_all();sys.argv=['updated_test_osediff.py',*upstream_args]
    runpy.run_path(str(a.source/'updated_test_osediff.py'),run_name='__main__')
    assert len(metrics['images'])==a.limit
    a.metrics.write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
