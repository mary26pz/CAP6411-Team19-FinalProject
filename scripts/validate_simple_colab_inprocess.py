"""Limited IN-PROCESS scoring/export checks; failed native child-process check remains failed. CPU/filesystem only, no inference."""
import json,shutil,subprocess,sys,tempfile,uuid
from pathlib import Path
import torch
from PIL import Image
from simple_sr_io import sha,load,write,canonical,save_image,completed,preserve_unsealed
from simple_compression import pack_checked
from merged_scale_compat import accept_merged_scale,logical_bytes


def main():
    team=Path(__file__).resolve().parents[1];source=team/'docs/persistent_sources/1768444c245a969334c80ff981fba32cc2a0b525';sys.path.insert(0,str(source))
    from pruning.feed_forward_pruning import prune_geglu_ffn
    from quantization.weight_packing import pack_unet,PackedLinear
    class Gate(torch.nn.Module):
        def __init__(self):super().__init__();self.proj=torch.nn.Linear(16,256)
        def forward(self,x):v,g=self.proj(x,scale=1.).chunk(2,-1);return v*torch.nn.functional.gelu(g)
    class FF(torch.nn.Module):
        def __init__(self):super().__init__();self.net=torch.nn.ModuleList([Gate(),torch.nn.Dropout(0),torch.nn.Linear(128,16)])
        def forward(self,x):return self.net[2](self.net[0](x),scale=1.)
    compression=[]
    for ratio in (.05,.1,.2):
        torch.manual_seed(42);m=FF().eval();old=logical_bytes(m);removed=prune_geglu_ffn(m,ratio=ratio,alignment=32);assert removed>0 and logical_bytes(m)<old
        plain=torch.nn.Linear(16,8);x=torch.randn(2,16);before=plain(x).detach();ids=[id(t) for t in plain.parameters()]
        wrapper=torch.nn.Module();wrapper.net=torch.nn.ModuleList([plain]);accept_merged_scale(wrapper,merged_lora=True)
        assert torch.equal(before,plain(x,scale=.2)) and ids==[id(t) for t in plain.parameters()]
        audit=pack_checked(m,pack_unet,PackedLinear,pack=True);assert audit['quantization']['layers']==2
        assert torch.isfinite(m(x)).all();compression.append({'ratio':ratio,'hidden':m.net[2].in_features,'packed_layers':audit['quantization']['layers']})
    with tempfile.TemporaryDirectory(prefix='aisha_simple_') as tmp:
        root=Path(tmp).resolve();drive=root/'drive';local=root/'local';bundle=root/'bundle';drive.mkdir();local.mkdir();(bundle/'manifests').mkdir(parents=True)
        manifest=load(team/'manifests/realsr_pilot10.json');pair=manifest['pairs'][0];name=pair['filename']
        shutil.copy2(team/'manifests/realsr_pilot10.json',bundle/'manifests/realsr_pilot10.json')
        (drive/'code/manifests').mkdir(parents=True);shutil.copy2(bundle/'manifests/realsr_pilot10.json',drive/'code/manifests/realsr_pilot10.json')
        (bundle/'scripts').mkdir();shutil.copy2(team/'scripts/evaluation_metrics.py',bundle/'scripts/evaluation_metrics.py')
        for k in ('lr','hr'):
            f=bundle/'data'/pair[k]['path'];f.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(team.parent/'data/realsr_osediff'/pair[k]['path'],f)
        write(drive/'experiment.json',{'TEST_ONLY':'synthetic measurements, not inference'})
        write(drive/'tokenizer_validation.json',{'TEST_ONLY':'export fixture; no tokenizer loaded'})
        write(drive/'environment_TEST.json',{'TEST_ONLY':'export environment fixture'})
        (drive/'runtime_source').mkdir();(drive/'runtime_source/test.py').write_text('# TEST ONLY runtime source')
        (drive/'logs').mkdir();(drive/'logs/smoke_combined5_TEST.log').write_text('TEST ONLY log')
        meta={'model_tensor_bytes':0,'unet_tensor_bytes':0,'original_checkpoint_file_bytes':{'TEST_ONLY':0}}
        directory=drive/'smoke/combined5';write(directory/'model.json',meta)
        key=canonical({'experiment':sha(drive/'experiment.json'),'model':canonical(meta),'pair':pair,'cohort':'smoke','variant':'combined5'})
        attempt=local/'one_image';attempt.mkdir();shutil.copy2(bundle/'data'/pair['hr']['path'],attempt/name)
        measurement={'prompt':'TEST ONLY, ,','seed':42,'warmup':2,'repeats':5,'input_shape':[1,3,512,512],'latency_ms':[1.,2.,3.,4.,5.],'median_latency_ms':3.,'allocated_bytes_per_forward':[10]*5,'reserved_bytes_per_forward':[20]*5,'input_lr_sha256':pair['lr']['sha256'],'input_hr_sha256':pair['hr']['sha256']}
        save_image(attempt,directory,name,key,measurement);assert completed(directory,name,key)
        command="from pathlib import Path;from simple_sr_io import completed;import sys;assert completed(Path(sys.argv[1]),sys.argv[2],sys.argv[3]);print('verified new-process skip')"
        out=subprocess.run([sys.executable,'-B','-c',command,str(directory),name,key],cwd=team/'scripts',capture_output=True,text=True);assert out.returncode==0,out.stderr
        try:completed(directory,name,'wrong config identity')
        except AssertionError:pass
        else:raise AssertionError('Identity drift accepted')
        # Actual shared scorer and per-variant ZIP, on an HR identity prediction.
        state=local/'state.json';write(state,{'drive':str(drive),'local':str(local),'bundle':str(bundle)})
        script=team/'scripts/simple_osediff_results.py'
        for action in ('score','score','export'):
            import runpy,contextlib,io
            previous=list(sys.argv);sys.argv=[str(script),'--state',str(state),'--cohort','smoke','--variant','combined5','--action',action]
            try:
                with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(script),run_name='__main__')
            finally:sys.argv=previous
        summary=load(directory/'quality/summary.json');assert abs(summary['mean']['psnr_y_db']-80)<1e-5 and abs(summary['mean']['ssim_y']-1)<1e-12 and summary['lpips'] is None
        assert list((drive/'exports').glob('smoke_combined5_*.zip'))
        import zipfile
        with zipfile.ZipFile(next((drive/'exports').glob('*.zip'))) as z:
            assert {'environment_TEST.json','runtime_source/test.py','logs/smoke_combined5_TEST.log'}<=set(z.namelist())
        # Preserve unsealed partials; sealed corruption is rejected.
        unsealed='Nikon_999_LR4.png';(directory/'predictions'/unsealed).write_bytes(b'TEST ONLY partial');preserve_unsealed(directory,unsealed);assert list((directory/'partials').rglob(unsealed))
        with (directory/'predictions'/name).open('ab') as f:f.write(b'TEST corruption')
        try:completed(directory,name,key)
        except AssertionError:pass
        else:raise AssertionError('Corrupt prediction accepted')
    report={'limited_inprocess_checks_completed':True,'native_child_cli_check':'FAILED / unresolved; see simple_colab_validation_failure.json','test_type':'CPU toy FFN + real HR identity PNG + explicitly synthetic TEST-ONLY timing records; no model inference',
            'compression_checks':compression,'scale_linear_outputs_and_parameter_identities_unchanged':True,'local_then_drive_copy_hashes_verified':True,'new_process_completion_skip':True,'config_drift_and_corrupt_image_rejected':True,'unsealed_files_preserved':True,'shared_score_identity_psnr':80,'shared_score_identity_ssim':1,'lpips_pending_not_zero':True,'score_repeat_and_independent_variant_export':True,'actual_colab_cuda_execution':False}
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
