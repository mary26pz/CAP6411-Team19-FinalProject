"""Resolve owner-provided PRIVATE local archives; never download evidence."""
import argparse,json,os
from pathlib import Path
TEAM=Path(__file__).resolve().parents[1]
def index():return json.loads((TEAM/'results/artifact_index.json').read_text())
def registry():
 p=Path(os.environ.get('TEAM19_EVIDENCE_REGISTRY',str(TEAM.parent/'evidence_archive/local_registry.json')))
 if not p.is_file():raise FileNotFoundError('Private evidence unavailable: obtain an owner-provided archive and local registry; no public download is advertised.')
 return json.loads(p.read_text())
def archived(archive_id,relative):
 root=Path(registry()['archives'][archive_id]).resolve();p=(root/relative).resolve()
 if not p.is_relative_to(root):raise ValueError('Archive path escapes root')
 if not p.exists():raise FileNotFoundError(p)
 return p
def resolve_repo_path(path):
 p=Path(path);p=p if p.is_absolute() else TEAM/p
 if p.exists():return p
 rel=p.relative_to(TEAM).as_posix()
 for m in sorted(index()['path_mappings'],key=lambda m:len(m['repo_prefix']),reverse=True):
  prefix=m['repo_prefix']
  if rel==prefix or rel.startswith(prefix+'/'):
   return archived(m['local_archive_id'],m['archive_relative_path']+rel[len(prefix):])
 raise FileNotFoundError(p)
def resolve_export(cohort,variant):
 c=index()['cases'][cohort+'/'+variant]
 return archived(c['local_archive_id'],c['external_export_directory'])
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--path');a.add_argument('--case');n=a.parse_args()
 print(resolve_export(*n.case.split('/')) if n.case else resolve_repo_path(n.path))
