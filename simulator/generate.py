"""Generate labelled native Habitat training episodes. Never consumes challenge Test."""
import argparse, csv, hashlib, hmac, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent/'engine'))
from prefix import causal_prefix, pack, save_npz
from world_v5 import World, SCENES, AVATARS, FAMILIES
from scenario_mix import MULT
from fast_labels import fast_labels, full_labels
TARGETS = [f'risk_{action}_{h}s' for action in ('forward','slow','stop') for h in (1,2,3)]

def digest(seed, domain):
    return hmac.new(hashlib.sha256(str(seed).encode()).digest(), domain.encode(), hashlib.sha256).digest()

def generate(workspace, seed='20261107-train-v1', per_cell=4, futures=64, worker=0, workers=1, limit=None):
    workspace = Path(workspace).resolve()
    if not (workspace/'data/hab3_bench_assets').is_dir():
        raise FileNotFoundError('Install assets first; see simulator/README.md. Expected workspace/data/hab3_bench_assets.')
    if futures < 2 or futures % 2: raise ValueError('futures must be positive and even')
    if per_cell < 1 or not 0 <= worker < workers: raise ValueError('Invalid cell/worker settings')
    engine=Path(__file__).resolve().parent/'engine'
    code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(engine.glob('*.py'))}
    config={'seed_fingerprint':hashlib.sha256(str(seed).encode()).hexdigest(),'per_cell':per_cell,
            'futures':futures,'workers':workers,'engine_sha256':code_hashes,
            'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path=workspace/'generation_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Workspace configuration/code changed; use a new workspace')
    config_tmp=workspace/('generation_config.'+str(os.getpid())+'.tmp')
    config_tmp.write_text(json.dumps(config,sort_keys=True,indent=2));config_tmp.replace(config_path)
    key = digest(seed, 'native-traffic-master-v1')
    key_path=workspace/'training_key.bin'
    if key_path.exists() and key_path.read_bytes()!=key: raise ValueError('Use a new workspace for each seed')
    temporary=workspace/("training_key."+str(os.getpid())+".tmp")
    temporary.write_bytes(key)
    temporary.replace(key_path)
    output=workspace/'generated'
    for name in ['inputs','annotations']: (output/name).mkdir(parents=True,exist_ok=True)
    ledger=output/f'generation_worker{worker}.jsonl'
    completed={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row=json.loads(line);completed[row['cell'],row['index']]=row
    rows=[];world=None;world_key=None;start=time.monotonic();new=0
    cells=[(s,av,f) for s in SCENES for av in AVATARS for f in FAMILIES]
    try:
        with ledger.open('a') as log:
            for cell_number,(scene,avatar,family) in enumerate(cells):
                if cell_number%workers != worker: continue
                cell='/'.join([scene,avatar,family])
                for i in range(per_cell*MULT[family]):
                    if limit is not None and len(rows)>=limit: break
                    if (cell,i) in completed:
                        rows.append(completed[cell,i]);continue
                    if world_key!=(scene,avatar):
                        if world: world.close()
                        world=World(workspace,scene,avatar);world_key=(scene,avatar)
                    domain=f'{cell}/{i}'
                    episode_seed=int.from_bytes(digest(seed,'prefix/'+domain)[:8],'big')%(2**63)
                    case,state,history,quality=causal_prefix(world,episode_seed,family)
                    arrays=pack(history,case)
                    seeds=[int.from_bytes(digest(seed,f'future/{domain}/{j}')[:8],'big')%(2**63) for j in range(futures)]
                    events=fast_labels(world,state,seeds)
                    parity=None
                    # One independent full native rollout check per populated cell.
                    if i==0:
                        parity=int(np.count_nonzero(full_labels(world,state,seeds[:2])!=events[:2]))
                        if parity: raise AssertionError(('native rollout parity',cell,parity))
                    y=events.mean(0,dtype=np.float64).astype(np.float32)
                    assert np.isfinite(y).all() and np.all(np.diff(y,axis=1)>=0)
                    oid=digest(seed,'id/'+domain)[:16].hex()
                    save_npz(output/'inputs'/(oid+'.npz'),**arrays)
                    frame=np.column_stack([case['forward'],[0,1,0],case['side']])
                    positions=np.array([frame.T@(h['annotation_human_world']-np.array(case['start'])) for h in history],np.float32)
                    mask=np.stack([(h['depth']<h['static_depth']-.12)&(h['depth']>.08)&(h['depth']<7.8) for h in history])
                    save_npz(output/'annotations'/(oid+'.npz'),human_position_episode=positions,human_mask=mask)
                    row=dict(ID=oid,cell=cell,index=i,targets=y.reshape(-1).tolist(),quality=quality,
                             episode_seed=episode_seed,case=case,future_seeds=seeds,cut_time=state['t'],
                             parity_differences=parity,
                             input_sha256=hashlib.sha256((output/'inputs'/(oid+'.npz')).read_bytes()).hexdigest())
                    log.write(json.dumps(row)+'\n');log.flush();rows.append(row);new+=1
                    print(json.dumps(dict(worker=worker,new_rows=new,cell=cell,index=i,seconds=round(time.monotonic()-start,1))),flush=True)
                if limit is not None and len(rows)>=limit: break
    finally:
        if world: world.close()
    with (output/f'labels_worker{worker}.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['ID','sequence_path']+TARGETS)
        for row in rows: writer.writerow([row['ID'],'inputs/'+row['ID']+'.npz']+row['targets'])
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--seed',default='20261107-train-v1')
    parser.add_argument('--per-cell',type=int,default=4)
    parser.add_argument('--futures',type=int,default=64)
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args();generate(**vars(args))
