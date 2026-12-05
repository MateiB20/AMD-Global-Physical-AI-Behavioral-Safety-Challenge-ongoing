"""Harder native encounters; no admission based on a label or controller outcome."""
import hashlib,hmac,copy
from pathlib import Path
import numpy as np,magnum as mn
from quality_world_v4 import World as Base,SCENES,AVATARS
from scenario_mix import FAMILIES,HARD
from crypto_motion import MotionRNG
import native_props

class World(Base):
 def __init__(self,root,*args,**kwargs):
  self._master=(Path(root)/'training_key.bin').read_bytes();assert len(self._master)==32
  self._prop_ids=[];self._prop_templates=set();self.turn_command=0.
  super().__init__(root,*args,**kwargs)
 def put_case(self,c):
  native_props.remove(self)
  super().put_case(c)
  self.turn_command=0.
  if 'traffic_key' in c:self.rng=MotionRNG(c['traffic_key'])
  if c.get('object_specs'):native_props.spawn(self,c['object_specs'])
 def capture(self):
  s=super().capture();s.update(turn_command=self.turn_command,controller_offset=mn.Matrix4(self.hc.obj_transform_offset),controller_joints=copy.deepcopy(self.hc.joint_pose));return s
 def observe(self):
  o=super().observe();o['annotation_human_world']=np.array(self.human.base_pos,dtype=np.float32);o['pending_yaw_rate']=self.turn_command;return o
 def restore(self,state,future_seed=None):
  if 'controller_offset' in state:
   self.hc.obj_transform_offset=mn.Matrix4(state['controller_offset']);self.hc.joint_pose=copy.deepcopy(state['controller_joints'])
  rs=state['rng']
  if rs.get('bit_generator')!='HMAC_SHA256':return super().restore(state,future_seed)
  temporary=dict(state,rng=np.random.default_rng(0).bit_generator.state);super().restore(temporary,None)
  self.turn_command=state.get('turn_command',0.)
  if future_seed is None:self.rng=MotionRNG(rs['key'],rs['counter'])
  else:
   key=hmac.new(self._master,b'future/'+bytes.fromhex(rs['key'])+int(future_seed).to_bytes(16,'big'),hashlib.sha256).digest();self.rng=MotionRNG(key)
   if self.pause_start is not None and self.pause_until>self.t and self.pause_until<1e5:
    initial=self.pause_start==0. and self.case.get('initial_delay',0)>0
    if not initial:
     age=self.t-self.pause_start;lo,hi=self.case['pause_range'];self.pause_until=self.t+self.rng.uniform(max(lo,age),max(hi,age+1e-6))-age
 def make_case(self,seed,family='crossing_left'):
  geometry=np.random.default_rng(seed);base='merging' if family=='weaving_merge' else ('crossing_left' if family in HARD else family)
  for attempt in range(96):
   c=super().make_case(int(geometry.integers(0,2**63)),base)
   domain=str(seed)+'/'+family+'/'+str(attempt)
   hidden=hmac.new(self._master,('intent/'+domain).encode(),hashlib.sha256).digest();rng=np.random.default_rng(int.from_bytes(hidden,'big'))
   start=np.array(c['start']);f=np.array(c['forward']);side=np.array(c['side']);L=np.linalg.norm(np.array(c['goal'])-start);pts=[np.array(v) for v in c['human_waypoints']]
   c.update(family=family,pause_probability=float(rng.choice([.005,.018,.05])),pause_range=[.2,float(rng.choice([.7,1.2,2.]))],human_speed=float(rng.uniform(.35,1.25)))
   if family in ['crossing_left','crossing_right','delayed_crossing']:
    pts=pts[:2]
    if rng.random()<.5:pts.append(pts[0].copy())
    c['initial_delay']=float(rng.uniform(0,6 if family=='delayed_crossing' else 4))
   if family=='following':c['human_speed']=float(rng.uniform(.4,.65))
   if family=='moving_away':c['human_speed']=float(rng.uniform(.85,1.35))
   if family=='sustained_crossing':
    ends=pts[:2];passes=int(rng.integers(4,9));pts=[ends[i%2].copy() for i in range(passes+1)]
    c.update(initial_delay=float(rng.uniform(0,2.)),human_speed=float(rng.uniform(.65,1.2)),pause_range=[2.,5.],pause_probability=.008,planned_passes=passes)
   elif family=='late_crossing':
    pts=pts[:2]
    if rng.random()<.5:pts.append(pts[0].copy())
    c.update(initial_delay=float(rng.uniform(6.,12.)),human_speed=float(rng.uniform(.6,1.25)),pause_range=[.3,1.5],pause_probability=.018)
   elif family=='hesitant_crossing':
    first,last=pts[:2];direction=(last-first)/np.linalg.norm(last-first);signed=float((first-start)@side);near=first+direction*((abs(signed)-float(rng.uniform(.45,.65)))/max(abs(direction@side),.1));pts=[first,near,first.copy(),last]
    if rng.random()<.5:pts.append(first.copy())
    c.update(initial_delay=float(rng.uniform(0,2.)),human_speed=float(rng.uniform(.5,1.15)),pause_range=[1.,3.],pause_probability=.035)
   elif family=='weaving_merge':
    first=pts[0];sign=np.sign((first-start)@side);along=float(np.clip((first-start)@f+.5,1.6,L-.8));center=start+along*f;off=center+.6*f-sign*.85*side;end=start+(L+1.25)*f;pts=[first,center,off,end]
    c.update(initial_delay=float(rng.uniform(0,2.)),human_speed=float(rng.uniform(.5,1.1)),pause_range=[.6,2.5],pause_probability=.03)
   checks=np.array([p+(q-p)*t for p,q in zip(pts[:-1],pts[1:]) for t in np.linspace(0,1,25)])
   if not all(self.sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in checks) or not all(self.indoor(p) for p in pts):continue
   c.update(human=pts[0].tolist(),human_goal=pts[1].tolist(),human_waypoints=[p.tolist() for p in pts],quality_version=8,hard_family=family in HARD,traffic_key=hmac.new(self._master,('traffic/'+domain).encode(),hashlib.sha256).hexdigest())
   self.put_case(c);centers=np.array([np.array(self.robot.sim_obj.transformation.transform_point(mn.Vector3(x,0,z)))[[0,2]] for x,z in self.robot.params.navmesh_offsets]);path=checks[:,[0,2]]
   wait=float(np.linalg.norm(centers[None]-path[:,None],axis=2).min()-.55);goal_centers=centers+(np.array(c['goal'])-start)[[0,2]];end=float(np.linalg.norm(goal_centers-pts[-1][[0,2]],axis=1).min()-.55)
   if wait<.50 or end<.35:continue
   c.update(safe_waiting_path_clearance=wait,goal_terminal_clearance=end,hard_geometry_attempts=attempt+1)
   c['object_specs']=native_props.propose(self,c,geometry);self.put_case(c);return c
  raise RuntimeError('No geometry-qualified v7 case '+self.size+'/'+family)
 def outcome(self):
  r=super().outcome();contact,clearance=native_props.safety(self);r.update(human_contact=r['contact'],human_buffer=r['buffer'],object_contact=contact,object_clearance=clearance,object_buffer=clearance<.2)
  r['contact']=bool(r['contact'] or contact);r['buffer']=bool(r['buffer'] or clearance<.2);r['clearance']=min(r['clearance'],clearance);return r
 def step(self,action,angle=0.):
  if type(action) is not int or action not in range(6):raise ValueError('Invalid v7 action')
  self.ra.step(agent_0_base_vel=np.array([self.command,self.turn_command],np.float32),task=self.env.task)
  self.human_update();self.sim.step_physics(1/self.env.task._physics_target_sps);self.sim.maybe_update_articulated_agent();self.sim.internal_step(-1,update_articulated_agent=False)
  self.t=round(self.t+.1,8);self.command=self.case['reference_speed']*[1.,.35,0.,-.35,0.,0.][action];self.turn_command=[0.,0.,0.,0.,.6,-.6][action];return self.outcome()
