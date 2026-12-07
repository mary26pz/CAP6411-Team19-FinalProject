"""Build a reviewable source ZIP from the current worktree without staging it."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

TEAM = Path(__file__).resolve().parents[1]

def excluded(path):
    parts = set(path.parts)
    return bool(parts & {'.git', '.venv', '.venv-metrics', '__pycache__', '.pytest_cache',
                         '.ipynb_checkpoints', 'report_drafts', 'evidence_archive',
                         'data', 'datasets', 'weights', 'node_modules'}) or (
        path.name == '.DS_Store' or path.suffix.lower() in {
            '.zip', '.pth', '.pt', '.pkl', '.safetensors', '.ckpt', '.pyc', '.tex', '.bib'})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == TEAM or TEAM in output.parents:
        parser.error('Output must be outside the repository')
    inventory = output.with_suffix('.inventory.json')
    if output.exists() or inventory.exists():
        parser.error('Fresh ZIP and inventory paths required')
    tracked = subprocess.check_output(
        ['git', '-C', str(TEAM), 'ls-files', '--cached', '--others', '--exclude-standard', '-z'])
    members = {}
    for name in sorted(set(tracked.decode().split('\0')) - {''}):
        rel = Path(name)
        source = TEAM / rel
        if excluded(rel) or not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError(f'Symlink requires explicit review: {name}')
        members[name] = source.read_bytes()
    assert 'Final_Report.pdf' in members and 'README.md' in members
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(members)
        for name, data in members.items():
            assert archive.read(name) == data
    digest = lambda data: hashlib.sha256(data).hexdigest()
    report = {'scope': 'Current worktree, including unstaged additions; not a Git commit',
              'zip_sha256': digest(output.read_bytes()), 'zip_bytes': output.stat().st_size,
              'files': {name: {'sha256': digest(data), 'bytes': len(data)}
                        for name, data in members.items()}}
    inventory.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'zip': str(output), 'inventory': str(inventory),
                      'files': len(members), 'bytes': report['zip_bytes'],
                      'sha256': report['zip_sha256']}, indent=2))

if __name__ == '__main__':
    main()
