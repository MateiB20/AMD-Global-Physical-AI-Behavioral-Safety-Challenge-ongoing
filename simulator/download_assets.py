"""Fetch exactly pinned public assets. Requires huggingface_hub; no account/token embedded."""
import argparse,hashlib,json,shutil
from pathlib import Path

def verify(data,entries):
    bad=[]
    for m in entries:
        p=data/m['path']
        if not p.is_file() or p.stat().st_size!=m['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=m['sha256']:bad.append(m['path'])
    if bad:raise RuntimeError('Missing or different asset files: '+str(bad[:12]))
    print('Verified',len(entries),'pinned asset files')

def download(workspace,verify_only=False):
    here=Path(__file__).resolve().parent;data=Path(workspace).resolve()/'data';data.mkdir(parents=True,exist_ok=True)
    entries=json.loads((here/'asset_lock.json').read_text())
    if not verify_only:
        from huggingface_hub import snapshot_download
        from collections import defaultdict
        groups=defaultdict(list)
        for m in entries:
            dst=data/m['path']
            if dst.is_file() and dst.stat().st_size==m['bytes'] and hashlib.sha256(dst.read_bytes()).hexdigest()==m['sha256']:continue
            groups[m['repo'],m['revision']].append(m)
        for (repo,revision),rows in groups.items():
            print('Fetching',repo,'pinned files:',len(rows),flush=True)
            snapshot=Path(snapshot_download(repo_id=repo,repo_type='dataset',revision=revision,
                         allow_patterns=[m['remote_path'] for m in rows],max_workers=4))
            for m in rows:
                src=snapshot/m['remote_path'];dst=data/m['path']
                dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        shutil.copyfile(here/'default.physics_config.json',data/'default.physics_config.json')
    verify(data,entries)
    if not (data/'default.physics_config.json').is_file():raise FileNotFoundError('default.physics_config.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--verify-only',action='store_true');download(**vars(p.parse_args()))
