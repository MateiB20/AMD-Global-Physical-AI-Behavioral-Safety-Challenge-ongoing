"""Exploratory v3 population: eight interaction families, varied motion timing.
Population and geometry acceptance are fixed before targets; no controller-based filtering.
Uses the same three available buildings; does not claim new-building generalisation.
"""
import numpy as np
import copy
from v2_world import World as Base,SCENES,AVATARS
from habitat.tasks.rearrange.actions.actions import HumanoidJointAction
FAMILIES=['crossing_left','crossing_right','merging','passing','following','moving_away','delayed_crossing','turning_away']

class World(Base):
 def put_case(self,c):
  super().put_case(c)
  for p in c.get('human_waypoints',[]):self.ha._targets[tuple(np.around(np.array(p)/.25)*.25)]=np.array(p)
  if c.get('initial_delay',0)>0:self.pause_start=0.;self.pause_until=c['initial_delay']
 def make_case(self,seed,family='crossing_left'):
  rng=np.random.default_rng(seed);base=family if family in ['crossing_left','crossing_right','merging','passing'] else ('merging' if family in ['following','moving_away'] else 'crossing_left')
  for attempt in range(64):
   c=super().make_case(int(rng.integers(0,2**63)),base);start=np.array(c['start']);f=np.array(c['forward']);side=np.array(c['side']);L=np.linalg.norm(np.array(c['goal'])-start);c['family']=family;c['reference_speed']=float(rng.uniform(.4,.9));c['human_speed']=float(rng.uniform(.35,1.25));c['pause_probability']=float(rng.choice([.005,.018,.05]));c['pause_range']=[.2,float(rng.choice([.7,1.2,2.0]))];c['initial_delay']=float(rng.uniform(0,.4));c['motion_at_end']='hold';human=np.array(c['human']);goal=np.array(c['human_goal']);waypoints=[human,goal]
   if family=='following':
    human=start+f*rng.uniform(1.0,1.5)+side*rng.uniform(-.08,.08);goal=start+f*(L+1.0);waypoints=[human,goal];c['human_speed']=float(rng.uniform(.2,.65))
   elif family=='moving_away':
    human=start+f*rng.uniform(1.0,1.5)+side*rng.uniform(-.1,.1);goal=start+f*(L+1.0);waypoints=[human,goal];c['human_speed']=float(rng.uniform(.85,1.35))
   elif family=='delayed_crossing':c['initial_delay']=float(rng.uniform(.8,2.8));c['pause_probability']=float(rng.uniform(.015,.06))
   elif family=='turning_away':
    center=start+f*float(rng.uniform(1.5,min(2.6,L-.5)));sign=float(rng.choice([-1,1]));human=center+sign*side*1.3;turn=center+sign*side*float(rng.uniform(.9,1.1));goal=turn+f*float(rng.uniform(1.,1.8));waypoints=[human,turn,goal]
   checks=[p+(q-p)*t for p,q in zip(waypoints[:-1],waypoints[1:]) for t in np.linspace(0,1,13)]
   if not all(self.sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in checks):continue
   if not all(self.indoor(p) for p in waypoints):continue
   c.update(human=waypoints[0].tolist(),human_goal=waypoints[1].tolist(),human_waypoints=[p.tolist() for p in waypoints],diversity_attempts=attempt+1);self.put_case(c);return c
  raise RuntimeError('No geometry-valid diverse case '+self.size+'/'+family)
 def restore(self,state,future_seed=None):
  # The original residual-pause sampler assumes <=1 s; this population has longer pauses.
  super().restore(state,None)
  if future_seed is not None:
   self.rng=np.random.default_rng(future_seed)
   if self.pause_start is not None and self.pause_until>self.t and self.pause_until<1e5:
    initial=self.pause_start==0. and self.case.get('initial_delay',0)>0
    if not initial:
     age=self.t-self.pause_start;lo,hi=self.case.get('pause_range',[.2,1.])
     self.pause_until=self.t+float(self.rng.uniform(max(lo,age),max(hi,age+1e-6)))-age
 def human_update(self):
  if 'human_waypoints' not in self.case:return super().human_update()
  points=self.case['human_waypoints']
  if self.t>=self.pause_until:
   self.pause_start=None
   if np.linalg.norm((np.array(self.human.base_pos)-np.array(points[self.target]))[[0,2]])<.1:
    if self.target==len(points)-1:self.pause_start=self.t;self.pause_until=1e6
    else:self.target+=1;self.pause_start=self.t;self.pause_until=self.t+float(self.rng.uniform(*self.case['pause_range']))
   elif self.rng.random()<self.case['pause_probability']:
    self.pause_start=self.t;self.pause_until=self.t+float(self.rng.uniform(*self.case['pause_range']))
  if self.t<self.pause_until:
   self.hc.obj_transform_base=self.human.base_transformation;self.hc.calculate_stop_pose();HumanoidJointAction.step(self.ha,agent_1_human_joints_trans=self.hc.get_pose(),task=self.env.task);return None
  goal=np.array(points[self.target],np.float32);self.ha.step(agent_1_oracle_nav_coord_action=goal,task=self.env.task);return goal
