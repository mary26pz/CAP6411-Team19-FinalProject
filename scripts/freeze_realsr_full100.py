"""Freeze all distributed OSEDiff RealSR test pairs; no inference or resizing."""
from pathlib import Path
import hashlib,json
from collections import Counter
from PIL import Image

TEAM=Path(__file__).resolve().parents[1]
def main():
 data=TEAM.parent/'data/realsr_osediff'
 pilot=json.loads((TEAM/'manifests/realsr_pilot10.json').read_text())
 names=[f'{camera}_{n:03}_LR4.png' for camera in ('Canon','Nikon') for n in range(1,51)]
 for folder in ['test_LR','test_HR']: assert sorted(p.name for p in (data/folder).glob('*.png'))==names
 pairs=[]
 for name in names:
  item={'scene_id':name.removesuffix('_LR4.png'),'filename':name}
  for kind in ('lr','hr'):
   rel=Path('test_'+kind.upper())/name;p=data/rel
   with Image.open(p) as im:
    assert im.mode=='RGB' and im.format=='PNG'
    size=list(im.size);im.verify()
   assert size==([128,128] if kind=='lr' else [512,512])
   item[kind]={'path':str(rel),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'dimensions_wh':size,'mode':'RGB'}
  assert item['hr']['dimensions_wh']==[4*x for x in item['lr']['dimensions_wh']]
  pairs.append(item)
 for p in pilot['pairs']: assert p==next(x for x in pairs if x['filename']==p['filename'])
 manifest={k:v for k,v in pilot.items() if k not in ['pairs','selection']}
 manifest.update(selection='All 100 OSEDiff-distributed RealSR test pairs, Canon_001..050 and Nikon_001..050, sorted exact filenames; no visual selection, resize, extra crop, or synthetic pairs.',pairs=pairs)
 out=TEAM/'manifests/realsr_full100.json';assert not out.exists();out.write_text(json.dumps(manifest,indent=2)+'\n')
 report={'manifest_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'pairs':100,'lr_images':100,'hr_images':100,
         'scenes_by_camera':dict(Counter(p['scene_id'].split('_')[0] for p in pairs)),
         'all_lr_dimensions':[128,128],'all_hr_dimensions':[512,512],'all_hr_exactly_4x_lr':True,
         'all_pilot_pairs_retained_with_same_hashes':True,'all_images_decoded_verified':True,
         'dataset_source_commit':manifest['dataset_source_commit'],'runs_launched':False}
 p=TEAM/'results/realsr_full100_manifest_validation.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
