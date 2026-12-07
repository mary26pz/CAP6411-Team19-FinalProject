"""Download/verify only frozen OSEDiff RealSR evaluation files, outside Git.
Existing verified files are reused; mismatching existing files are never replaced.
"""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path
from PIL import Image
TEAM=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--manifest',type=Path,default=TEAM/'manifests/realsr_full100.json')
 p.add_argument('--data',type=Path,default=TEAM.parent/'data/realsr_osediff')
 p.add_argument('--verify-only',action='store_true')
 a=p.parse_args();a.data=a.data.resolve();assert not a.data.is_relative_to(TEAM)
 m=json.loads(a.manifest.read_text());assert m['dataset_source_commit']=='cdd3b7b04850fa9bb7faf8f2187edd279cc96507'
 if not a.verify_only:
  a.data.mkdir(parents=True,exist_ok=True)
  assert shutil.disk_usage(a.data).free>100*1024**2,'Need at least100MiB available'
 total=0
 for pair in m['pairs']:
  for key in ('lr','hr'):
   entry=pair[key];rel=Path(entry['path'])
   assert rel.parts==(f'test_{key.upper()}',pair['filename']) and '..' not in rel.parts
   target=a.data/rel
   if not target.exists():
    assert not a.verify_only,f'Missing {target}'
    target.parent.mkdir(parents=True,exist_ok=True)
    part=target.with_suffix('.png.part');offset=part.stat().st_size if part.exists() else 0
    url=f"https://raw.githubusercontent.com/cswry/OSEDiff/{m['dataset_source_commit']}/preset/datasets/benchmark_realsr/{rel.as_posix()}"
    req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
    with urllib.request.urlopen(req,timeout=60) as response:
     with part.open('ab' if offset and response.status==206 else 'wb') as f:shutil.copyfileobj(response,f)
    assert hashlib.sha256(part.read_bytes()).hexdigest()==entry['sha256'],f'Partial file retained after integrity failure: {part}'
    part.rename(target)
   assert hashlib.sha256(target.read_bytes()).hexdigest()==entry['sha256'],f'Existing mismatch preserved: {target}'
   with Image.open(target) as im:
    assert im.mode=='RGB' and list(im.size)==entry['dimensions_wh'];im.verify()
   total+=target.stat().st_size
 print(json.dumps({'pairs':len(m['pairs']),'verified_image_files':2*len(m['pairs']),'bytes':total,'data':str(a.data)},indent=2))
if __name__=='__main__':main()
