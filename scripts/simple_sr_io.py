"""Small local-save / verified-Drive-copy helpers; no recovery/migration framework."""
import hashlib,json,math,os,shutil,statistics,uuid
from pathlib import Path
from PIL import Image


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(p):return json.loads(Path(p).read_text())

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    assert load(p)==v


def copy_verified(local,destination):
    local=Path(local);destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():assert sha(local)==sha(destination),('Existing different file preserved',destination);return
    tmp=destination.with_name(destination.name+'.copy_'+uuid.uuid4().hex)
    shutil.copy2(local,tmp)
    with tmp.open('rb') as f:os.fsync(f.fileno())
    assert sha(tmp)==sha(local)
    assert not destination.exists();tmp.rename(destination)
    assert sha(destination)==sha(local)


def immutable_json(local,destination,v):
    local=Path(local)
    if local.exists():assert load(local)==v
    else:write(local,v)
    copy_verified(local,destination)


def valid_image(p):
    with Image.open(p) as im:assert im.mode=='RGB' and im.format=='PNG' and im.size==(512,512);im.verify()


def check_measurement(m,name,key):
    assert m['filename']==name and m['identity']==key
    assert m['seed']==42 and m['warmup']==2 and m['repeats']==5 and m['input_shape']==[1,3,512,512]
    assert len(m['latency_ms'])==5 and all(math.isfinite(x) and x>0 for x in m['latency_ms'])
    assert m['median_latency_ms']==statistics.median(m['latency_ms'])
    for k in ('allocated_bytes_per_forward','reserved_bytes_per_forward'):
        assert len(m[k])==5 and all(isinstance(x,int) and x>0 for x in m[k])
    assert isinstance(m['prompt'],str) and m['prompt']


def completed(directory,name,key):
    directory=Path(directory);receipt=directory/'complete'/(name+'.json')
    if not receipt.exists():return None
    r=load(receipt);assert r['filename']==name and r['identity']==key,'Image/config identity changed'
    pred=directory/'predictions'/name;raw=directory/'measurements'/(name+'.json')
    assert sha(pred)==r['prediction_sha256'] and sha(raw)==r['measurement_sha256'],'Saved evidence changed'
    valid_image(pred);m=load(raw);check_measurement(m,name,key);assert m['prediction_sha256']==sha(pred)
    return m


def preserve_unsealed(directory,name):
    """Only image files without a completion record; keep them, never overwrite."""
    directory=Path(directory);files=[directory/'predictions'/name,directory/'measurements'/(name+'.json')]
    existing=[p for p in files if p.exists()]
    if existing:
        partial=directory/'partials'/(Path(name).stem+'_'+uuid.uuid4().hex[:8]);partial.mkdir(parents=True)
        for p in existing:p.rename(partial/p.name)
        print('Preserved unsealed image files:',partial,flush=True)


def save_image(local,directory,name,key,measurement):
    local=Path(local);directory=Path(directory);pred=local/name;raw=local/(name+'.json')
    valid_image(pred);measurement=dict(measurement,filename=name,identity=key,prediction_sha256=sha(pred))
    check_measurement(measurement,name,key);write(raw,measurement)
    # All Drive activity happens AFTER the timed forward, output conversion and local saving.
    copy_verified(pred,directory/'predictions'/name);copy_verified(raw,directory/'measurements'/(name+'.json'))
    record={'filename':name,'identity':key,'prediction_sha256':sha(directory/'predictions'/name),'measurement_sha256':sha(directory/'measurements'/(name+'.json'))}
    receipt=local/'complete.json';write(receipt,record);copy_verified(receipt,directory/'complete'/(name+'.json'))
    assert completed(directory,name,key)
