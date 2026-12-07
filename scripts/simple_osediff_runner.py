"""One explicitly selected variant: local computation, verified copies after each image."""
import argparse,hashlib,os,random,statistics,sys,uuid
from pathlib import Path
from types import SimpleNamespace
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import torch
from PIL import Image
from simple_sr_io import sha,canonical,load,write,immutable_json,completed,preserve_unsealed,save_image
from simple_compression import widths,pack_checked
from merged_scale_compat import logical_bytes

def seed_all():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def state_hash(model):
    h=hashlib.sha256()
    for n,t in sorted(model.state_dict().items()):
        h.update(n.encode());h.update(str((list(t.shape),str(t.dtype))).encode());h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def variant_rows(drive,cohort,tag):
    directory=drive/cohort/tag;meta=load(directory/'model.json');config=load(drive/'experiment.json');manifest=load(drive/'code/manifests'/('realsr_'+('pilot10' if cohort=='smoke' else cohort)+'.json'))
    pairs=manifest['pairs'][:1] if cohort=='smoke' else manifest['pairs'];rows=[]
    for pair in pairs:
        key=canonical({'experiment':sha(drive/'experiment.json'),'model':canonical(meta),'pair':pair,'cohort':cohort,'variant':tag})
        row=completed(directory,pair['filename'],key);assert row,('Missing completed image',cohort,tag,pair['filename']);rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--cohort',choices=['smoke','pilot10','full100'],required=True);p.add_argument('--variant',choices=['original','packed_int8','pruned5','pruned10','pruned20','combined5','combined10','combined20'],required=True);a=p.parse_args()
    s=load(a.state);bundle=Path(s['bundle']);repo=Path(s['repo']);assets=Path(s['assets']);drive=Path(s['drive']);local=Path(s['local']);config=load(drive/'experiment.json')
    assert sha(drive/'experiment.json')==s['experiment_sha256']
    for n,h in config['package_sha256'].items():assert sha(bundle/n)==h
    for n,h in config['asset_sha256'].items():assert sha(assets/n)==h
    for n,h in config['runtime_source_sha256'].items():assert sha(repo/n)==h
    from simple_runtime_probe import probe
    environment=probe();assert environment['packages']==config['core_environment']['packages']
    if a.cohort=='pilot10':assert a.variant.startswith('combined')
    if a.cohort=='smoke':assert a.variant=='combined5'
    if a.cohort!='smoke':
        smoke=variant_rows(drive,'smoke','combined5');assert len(smoke)==1
        q=load(drive/'smoke/combined5/quality/summary.json');assert q['pairs']==1
    if a.cohort=='full100':
        for tag in ('combined5','combined10','combined20'):
            assert len(variant_rows(drive,'pilot10',tag))==10
            assert load(drive/'pilot10'/tag/'quality/summary.json')['pairs']==10
        if a.variant!='original':assert len(variant_rows(drive,'full100','original'))==100
    tag=a.variant;ratio=0 if tag in ('original','packed_int8') else int(''.join(c for c in tag if c.isdigit()))/100
    pack=tag=='packed_int8' or tag.startswith('combined')
    cohort='pilot10' if a.cohort=='smoke' else a.cohort;manifest=load(bundle/'manifests'/('realsr_'+cohort+'.json'));pairs=manifest['pairs'][:1] if a.cohort=='smoke' else manifest['pairs']
    from score_predictions import verify_manifest
    verify_manifest(manifest,bundle/'data')
    sys.path[:0]=[str(bundle/'source'),str(repo)];os.chdir(repo)
    import updated_osediff
    from pruning import feed_forward_pruning as pruning
    from quantization.weight_packing import pack_unet,PackedLinear
    from torchvision import transforms
    import torchvision.transforms.functional as TF
    from my_utils.wavelet_color_fix import adain_color_fix
    audit={};old_prune=pruning.prune_unet_ffn
    def audited_prune(unet,**kw):
        before=widths(unet);before_bytes=logical_bytes(unet);result=old_prune(unet,**kw);after=widths(result)
        assert before and set(before)==set(after)
        for n,w in before.items():assert after[n]['hidden']==max(32,(int(w['hidden']*(1-ratio))//32)*32)<w['hidden']
        assert logical_bytes(result)<before_bytes
        audit.update({'before':before,'after':after,'before_unet_bytes':before_bytes,'after_unet_bytes':logical_bytes(result)})
        return result
    pruning.prune_unet_ffn=audited_prune
    args=SimpleNamespace(pretrained_model_name_or_path=str(assets/'sd21-base'),osediff_path=str(assets/'osediff.pkl'),mixed_precision='fp16',merge_and_unload_lora=True,prune_ffn_ratio=ratio,prune_ffn_alignment=32,prune_ffn_region='all',vae_encoder_tiled_size=1024,vae_decoder_tiled_size=224,latent_tiled_size=96,latent_tiled_overlap=32,upscale=4,process_size=512,align_method='adain',seed=42)
    seed_all();model=updated_osediff.OSEDiff_test(args).eval()
    assert not any('lora_' in n.lower() for n,_ in model.named_parameters())
    if ratio:assert audit
    expected=load(bundle/'reference/expected_ffn_widths.json');actual=widths(model.unet);assert set(actual)==set(expected)
    for n,w in expected.items():assert actual[n]['hidden']==(w if ratio==0 else max(32,(int(w*(1-ratio))//32)*32))
    before=logical_bytes(model)
    with torch.no_grad():compression=pack_checked(model.unet,pack_unet,PackedLinear,pack=pack)
    if pack:
        assert logical_bytes(model)<before
        assert compression['quantization']['layer_names']==load(bundle/'reference/expected_packing.json')['layer_names']
        assert compression['quantization']['layers']==216
    model.eval()
    meta={'cohort':a.cohort,'variant':tag,'ratio':ratio,'pack':pack,'pruning':audit,'compression':compression,'model_state_sha256':state_hash(model),'model_tensor_bytes':logical_bytes(model),'unet_tensor_bytes':logical_bytes(model.unet),'parameter_count':sum(t.numel() for t in model.parameters()),'model_bytes_before_pack':before,'operation_order':['merge_lora']+(['structural_pruning'] if ratio else [])+(['INT8_packing'] if pack else [])+['scale_compatibility','inference'],'original_checkpoint_file_bytes':{n:(assets/n).stat().st_size for n in config['asset_sha256'] if Path(n).suffix in ('.pkl','.pth','.safetensors','.bin')}}
    directory=drive/a.cohort/tag;work=local/a.cohort/tag
    immutable_json(work/'model.json',directory/'model.json',meta)
    print('COMPRESSION VERIFIED:',a.cohort,tag,'FFNs',len(actual),'packed',compression['quantization']['layers'] if pack else 0,'logical bytes',meta['model_tensor_bytes'],flush=True)
    torch.cuda.empty_cache()
    from ram.models.ram_lora import ram
    from ram import inference_ram
    seed_all();dape=ram(pretrained=str(assets/'ram_swin_large_14m.pth'),pretrained_condition=str(assets/'DAPE.pth'),image_size=384,vit='swin_l').eval().to('cuda',dtype=torch.float16)
    ram_transform=transforms.Compose([transforms.Resize((384,384)),transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    known=load(bundle/'reference/prompts.json')
    for i,pair in enumerate(pairs):
        name=pair['filename'];key=canonical({'experiment':sha(drive/'experiment.json'),'model':canonical(meta),'pair':pair,'cohort':a.cohort,'variant':tag})
        if completed(directory,name,key):print('VERIFIED SKIP',a.cohort,tag,name,flush=True);continue
        preserve_unsealed(directory,name)
        attempt=work/'local_images'/(Path(name).stem+'_'+uuid.uuid4().hex[:8]);attempt.mkdir(parents=True,exist_ok=False)
        seed_all()
        with Image.open(bundle/'data'/pair['lr']['path']) as im:
            assert im.mode=='RGB' and im.size==(128,128);input_image=im.copy().resize((512,512))
        input_image=input_image.resize((512,512),Image.LANCZOS)
        lq=TF.to_tensor(input_image).unsqueeze(0).to('cuda')
        seed_all()
        with torch.no_grad():caption=inference_ram(ram_transform(lq).to(torch.float16),dape)
        prompt=f'{caption[0]}, ,'
        if name in known:assert prompt==known[name],('Pilot caption mismatch',name)
        if a.cohort=='full100' and tag!='original':assert load(drive/'full100/original/measurements'/(name+'.json'))['prompt']==prompt
        lq=lq*2-1;times=[];allocated=[];reserved=[]
        with torch.no_grad():
            for _ in range(2):seed_all();warm=model(lq,prompt=prompt);del warm
            for j in range(5):
                seed_all();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                import time
                start=time.perf_counter();result=model(lq,prompt=prompt);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
                allocated.append(torch.cuda.max_memory_allocated());reserved.append(torch.cuda.max_memory_reserved());assert torch.isfinite(result).all()
                if j<4:del result
            output=transforms.ToPILImage()(result[0].cpu()*.5+.5);output=adain_color_fix(target=output,source=input_image).convert('RGB');assert output.size==(512,512)
            output.save(attempt/name,format='PNG');del result
        m={'prompt':prompt,'input_lr_sha256':pair['lr']['sha256'],'input_hr_sha256':pair['hr']['sha256'],'input_shape':[1,3,512,512],'seed':42,'warmup':2,'repeats':5,'precision':'fp16','latency_ms':times,'median_latency_ms':statistics.median(times),'allocated_bytes_per_forward':allocated,'reserved_bytes_per_forward':reserved}
        save_image(attempt,directory,name,key,m)
        print(f'SAVED VERIFIED {a.cohort}/{tag} {i+1}/{len(pairs)} {name} {statistics.median(times):.3f}ms',flush=True)
if __name__=='__main__':main()
