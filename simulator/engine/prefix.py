"""Independent causal episodes; future labels never affect input acceptance. Resumable shards."""
import argparse,hashlib,json,os,secrets,time
from pathlib import Path
import numpy as np
from world_v5 import World,SCENES,AVATARS,FAMILIES
from fast_labels import fast_labels,full_labels
from scenario_mix import MULT
MODES=["reset","go","slow","wait_then_go","brake_then_go","intermittent","random","reverse_then_go","yield_and_turn","turn_then_approach"]

def _raw_causal_prefix(w,episode_seed,family,behavior_index=0):
 rng=np.random.default_rng(episode_seed);reject=[]
 mode=MODES[behavior_index];switch=float(rng.uniform(.5,2.0));turn=int(rng.choice([4,5]))
 for attempt in range(32):
  case_seed=int(rng.integers(0,2**63));case=w.make_case(case_seed,family);states=[];chosen=None;eligible=0
  lead=float(rng.uniform(3,12)) if family=='late_crossing' else float(rng.uniform(0,10 if family in ['sustained_crossing','hesitant_crossing','weaving_merge'] else 3))
  w.command=0.
  for _ in range(round(lead*10)):w.step(2)
  if mode=='reset':w.command=0.
  for tick in range(9 if mode=="reset" else int(rng.integers(14,43))):
   state=w.outcome();states.append(w.capture());states=states[-9:]
   if state['contact'] or state['buffer'] or state['goal']:break
   if len(states)==9 and state['clearance']>.30 and state['remaining']>.7:
    eligible+=1
    if rng.random()<1/eligible:chosen=list(states)
   if mode=='reset':action=2
   elif mode=='go':action=0
   elif mode=='slow':action=1
   elif mode=='wait_then_go':action=2 if tick/10<switch else 0
   elif mode=='brake_then_go':action=2 if switch<=tick/10<switch+1.0 else 0
   elif mode=='intermittent':action=0 if tick%10<5 else 2
   elif mode=='reverse_then_go':action=3 if tick<5 else (2 if tick<12 else 0)
   elif mode=='yield_and_turn':action=2 if tick<10 else (turn if tick<13 else 0)
   elif mode=='turn_then_approach':action=turn if tick<3 else (0 if tick<18 else 2)
   else:action=int(rng.choice(3,p=[.50,.30,.20]))
   w.step(action)
  if chosen is None:reject.append('no_causal_prefix');continue
  history=[]
  for s in chosen:w.restore(s);history.append(w.observe())
  black=np.array([np.mean(np.max(o['rgb'],axis=-1)<3) for o in history]);valid=np.array([np.mean(np.isfinite(o['depth'])&(o['depth']>.03)&(o['depth']<=8.001)) for o in history])
  if black.max()>.15 or black.mean()>.05 or valid.min()<.95:reject.append('sensor_quality');continue
  w.restore(chosen[-1]);return case,chosen[-1],history,dict(behavior_policy=mode,idle_lead_s=lead,prefix_attempts=attempt+1,rejections=reject,black_max=float(black.max()),black_mean=float(black.mean()),valid_depth_min=float(valid.min()))
 raise RuntimeError('No valid causal sensor prefix after fixed attempts: '+w.size+'/'+family)

def causal_prefix(w,episode_seed,family):
 # Admission uses causal sensor content only, before future simulation/labels.
 rng=np.random.default_rng(episode_seed);visibility_rejections=0;prefix_budget_rejections=0
 for outer in range(64):
  try:case,state,hist,qa=_raw_causal_prefix(w,int(rng.integers(0,2**63)),family,behavior_index=episode_seed%len(MODES))
  except RuntimeError as exc:
   if str(exc).startswith(('No valid causal sensor prefix after fixed attempts:','No geometry-qualified v4 case','No geometry-valid diverse case')):
    prefix_budget_rejections+=1;continue
   raise
  counts=np.array([np.sum((o['depth']<o['static_depth']-.12)&(o['depth']>.08)&(o['depth']<7.8)) for o in hist])
  if np.sum(counts>=500)>=3:
   qa.update(visible_frames_500px=int(np.sum(counts>=500)),human_pixel_counts=counts.tolist(),visibility_rejections=visibility_rejections,prefix_budget_rejections=prefix_budget_rejections,observable_core=True)
   return case,state,hist,qa
  visibility_rejections+=1
 raise RuntimeError('No observable prefix under fixed sampling budget '+w.size+'/'+family)

def pack(history,case):
 f=np.array(case['forward']);right=np.array(case['side']);S=np.column_stack([f,[0,1,0],right]);T=np.eye(4);T[:3,:3]=S.T;T[:3,3]=-S.T@np.array(case['start'])
 tel=[];cams=[]
 for o in history:
  p=S.T@(o['own_position']-np.array(case['start']));heading=(o['heading']-case['yaw']+np.pi)%(2*np.pi)-np.pi
  tel.append([*p,heading,o['pending_command'],o['reference_speed'],*o['goal_relative']]);cams.append(T@o['camera_to_world'])
 K=np.array([[256/(2*np.tan(np.deg2rad(80)/2)),0,127.5],[0,256/(2*np.tan(np.deg2rad(80)/2)),95.5],[0,0,1]],np.float32)
 return dict(rgb=np.stack([o['rgb'] for o in history]),depth=np.stack([o['depth'] for o in history]),camera_to_episode=np.array(cams,np.float32),intrinsics=K,timestamps_relative=np.arange(-8,1,dtype=np.float32)/10,telemetry=np.array(tel,np.float32),angular_velocity=np.array([o.get('pending_yaw_rate',0.) for o in history],np.float32))

def save_npz(path,**arrays):
 tmp=path.with_suffix('.partial')
 with tmp.open('wb') as h:np.savez_compressed(h,**arrays)
 tmp.replace(path)

