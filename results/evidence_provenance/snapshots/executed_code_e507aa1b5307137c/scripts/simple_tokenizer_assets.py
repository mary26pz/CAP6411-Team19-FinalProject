"""Complete pinned SD2.1 non-weight inventory and real offline component validation."""
import hashlib,importlib.metadata,json,os,sys
from pathlib import Path
from simple_sr_io import sha,canonical


def required_spec(package):return json.loads((Path(package)/'reference/sd21_required_assets.json').read_text())


def ensure_small_assets(package,assets,download):
    spec=required_spec(package);root=Path(assets)/'sd21-base'
    for rel,record in spec['files'].items():
        path=root/rel
        if not path.exists():
            assert download,'Missing required small asset: '+rel
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=spec['repo_id'],revision=spec['revision'],filename=rel,local_dir=str(root))
        assert path.is_file() and path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],('Pinned small-asset mismatch; preserved without overwrite',path)
    return spec


def validate_offline(package,assets):
    """Run with the selected compatible isolated model Python, not Colab host Python.
    local_files_only=True on every loader; no model weights instantiated/forwards.
    """
    spec=ensure_small_assets(package,assets,download=False);root=Path(assets)/'sd21-base'
    from transformers import AutoTokenizer,CLIPTokenizer,CLIPTokenizerFast,CLIPTextConfig,CLIPImageProcessor
    from diffusers import AutoencoderKL,UNet2DConditionModel,DDPMScheduler
    old={k:os.environ.get(k) for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')}
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    try:
        tokenizer=AutoTokenizer.from_pretrained(str(root),subfolder='tokenizer',local_files_only=True)
        assert isinstance(tokenizer,(CLIPTokenizer,CLIPTokenizerFast)) and tokenizer.model_max_length==77
        batch=tokenizer(['','a photograph of a building'],padding='max_length',max_length=77,truncation=True,return_tensors='pt')
        assert list(batch['input_ids'].shape)==[2,77] and batch['input_ids'].min()>=0
        assert batch['input_ids'].max()<len(tokenizer)
        assert tokenizer.decode(batch['input_ids'][1],skip_special_tokens=True).strip()
        text=CLIPTextConfig.from_pretrained(str(root/'text_encoder'),local_files_only=True)
        unet=UNet2DConditionModel.load_config(str(root/'unet'),local_files_only=True)
        vae=AutoencoderKL.load_config(str(root/'vae'),local_files_only=True)
        # Preserve actual OSEDiff DDPM usage, irrespective of pipeline model_index's PNDM label.
        scheduler=DDPMScheduler.from_pretrained(str(root),subfolder='scheduler',local_files_only=True)
        processor=CLIPImageProcessor.from_pretrained(str(root),subfolder='feature_extractor',local_files_only=True)
        assert text.vocab_size==len(tokenizer) and unet['in_channels']==4 and vae['latent_channels']==4
        assert len(scheduler.alphas_cumprod)>0
        return {'passed':True,'offline':True,'local_files_only':True,'python':sys.version.split()[0],'sys_executable':sys.executable,
                'transformers':importlib.metadata.version('transformers'),'diffusers':importlib.metadata.version('diffusers'),
                'tokenizer_class':type(tokenizer).__name__,'vocab_size':len(tokenizer),'model_max_length':77,
                'sample_input_ids_sha256':canonical(batch['input_ids'].tolist()),'loaded_without_weight_or_forward':['AutoTokenizer','CLIPTextConfig','UNet config','VAE config','DDPM scheduler','CLIPImageProcessor'],
                'sd21_repo_id':spec['repo_id'],'sd21_revision':spec['revision'],
                'small_asset_sha256':{rel:r['sha256'] for rel,r in spec['files'].items()},
                'spec_sha256':sha(Path(package)/'reference/sd21_required_assets.json')}
    finally:
        for k,v in old.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
