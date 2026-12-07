"""Safe additive import of completed pruning evidence, preserving original bytes."""
from pathlib import Path,PurePosixPath
import zipfile,stat,hashlib,json
TEAM=Path(__file__).resolve().parents[1]
def main():
 archive=TEAM.parent/'osediff_pruning_paired_20261207_014229_e8b2ba88_retry_2d4700b5.zip'
 history=TEAM.parent/'osediff_paired_pruning_debug_history.ipynb.ipynb'
 dest=TEAM/'results/osediff_pruning_paired10';assert not dest.exists()
 with zipfile.ZipFile(archive) as z:
  names=set();size=0
  for i in z.infolist():
   p=PurePosixPath(i.filename)
   assert not p.is_absolute() and '..' not in p.parts and '\\' not in i.filename and ':' not in p.parts[0]
   assert i.filename not in names and not stat.S_ISLNK(i.external_attr>>16)
   names.add(i.filename);size+=i.file_size
  assert size<200*1024**2 and z.testzip() is None
  dest.mkdir()
  for i in z.infolist():
   if '__pycache__' in PurePosixPath(i.filename).parts:continue
   p=dest/i.filename;assert p.resolve().is_relative_to(dest.resolve())
   if i.is_dir():p.mkdir(parents=True,exist_ok=True)
   else:
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(z.read(i))
 audit=dest/'audit';audit.mkdir()
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file() and not p.is_relative_to(audit)}
 record={'archive':str(archive),'archive_sha256':sha(archive),'history':str(history),'history_sha256':sha(history),
         'history_separator_cell':next(i for i,c in enumerate(json.loads(history.read_text())['cells']) if c['cell_type']=='markdown' and 'separator' in ''.join(c['source']).lower()),
         'files_sha256':files,'archive_paths_validated':True,'excluded':'__pycache__',
         'known_limitations':['config.fresh_output is stale: points to pre-retry root; archive filename/actual history identifies retry root',
         'prepared_sources runner is unpatched; actual executed runner is pruning_paired_runner_used.py',
         'Original smoke_5 attempt failed; successful 5% smoke resides in fixed5_6df63f0a, with metrics.json/log.']}
 (audit/'import_record.json').write_text(json.dumps(record,indent=2)+'\n')
 backup=TEAM/'docs/pruning_cleanup_previous';backup.mkdir(exist_ok=False)
 for rel in ['notebooks/osediff_paired_pruning.ipynb','scripts/pruning_paired_runner.py','scripts/pruning_preflight.py','scripts/build_pruning_addon.py','results/pruning_paired_preparation.json']:
  p=backup/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((TEAM/rel).read_bytes())
 old=TEAM.parent/'osediff_pruning_addon.zip';(backup/'osediff_pruning_addon.zip').write_bytes(old.read_bytes())
 print('Imported',dest,'and preserved prior generated notebook/scripts/add-on.')
if __name__=='__main__':main()
