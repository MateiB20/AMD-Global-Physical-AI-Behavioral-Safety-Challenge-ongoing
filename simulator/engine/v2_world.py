"""Versioned native Habitat world: fixed body camera, indoor geometry and richer encounters."""
import json,copy,math
from pathlib import Path
import magnum as mn,numpy as np,habitat_sim
from habitat_world import World as BaseWorld
from native_demo import command

FAMILIES=['crossing_left','crossing_right','merging','passing']
AVATARS=['female_2','male_0','neutral_0']
SCENES=['small','medium','large']

class World(BaseWorld):
 def __init__(self,root,size='small',avatar='female_2'):
  super().__init__(root,size,seed=421,avatar=avatar);self.avatar=avatar
  self.robot.set_fixed_arm_joint_pos(np.array([0.,-3.14,0.,3.,0.,0.,0.]))
  # Deliberate ideal co-located body RGB/depth, independent of arm initialization.
  for name in ['articulated_agent_arm_rgb','articulated_agent_arm_depth']:
   p=self.robot.params.cameras['agent_0_'+name];p.attached_link_id=-1;p.cam_offset_pos=mn.Vector3(.65,.10,0);p.cam_look_at_pos=mn.Vector3(2.65,.05,0);p.relative_transform=mn.Matrix4.identity_init()
  self.sim.maybe_update_articulated_agent();self.origin=self.sim.capture_state(with_articulated_agent_js=True)
  self.initial_offset=mn.Matrix4(self.human.offset_transform);self.anchors=[];self.roof_trials=0
  oldr=mn.Matrix4(self.robot.sim_obj.transformation);oldh=mn.Matrix4(self.human.sim_obj.transformation)
  self.robot.base_pos=np.array([100,0,100]);self.human.base_pos=np.array([100,0,100]);self.sim.pathfinder.seed(7219)
  for i in range(4096):
   p=np.array(self.sim.pathfinder.get_random_navigable_point());self.roof_trials+=1
   if np.isfinite(p).all() and self.indoor(p):self.anchors.append(p)
   if len(self.anchors)>=256:break
  self.robot.sim_obj.transformation=oldr;self.human.sim_obj.transformation=oldh;self.sim.maybe_update_articulated_agent()
  if len(self.anchors)<8:
   self.close();raise RuntimeError('Insufficient indoor anchors: '+size+' '+str(len(self.anchors)))
  self.geometry_rejections=0;self.route_rejections=0
 def indoor(self,p):
  p=np.asarray(p);res=self.sim.cast_ray(habitat_sim.geo.Ray(mn.Vector3(p+[0,.8,0]),mn.Vector3(0,1,0)),4.)
  excluded={self.robot.sim_obj.object_id,self.human.sim_obj.object_id}
  return any(h.object_id not in excluded and .7<h.ray_distance<4. for h in res.hits)
 def make_case(self,seed,family='crossing_left'):
  rng=np.random.default_rng(seed);self.sim.pathfinder.seed(seed%2**31)
  self.robot.base_pos=np.array([100,0,100]);self.human.base_pos=np.array([100,0,100])
  for attempt in range(3000):
   start=np.array(self.anchors[int(rng.integers(len(self.anchors)))])+np.array([rng.uniform(-.25,.25),0,rng.uniform(-.25,.25)])
   yaw=float(rng.uniform(-np.pi,np.pi));f=np.array([np.cos(yaw),0,-np.sin(yaw)]);side=np.array([-f[2],0,f[0]])
   length=float(rng.uniform(3.2,4.5));cross=float(rng.uniform(1.35,min(2.6,length-.8)));center=start+cross*f;goal=start+length*f
   if family.startswith('crossing'):
    sign=1 if family=='crossing_left' else -1;ang=rng.uniform(np.deg2rad(65),np.deg2rad(115));direction=np.cos(ang)*f+sign*np.sin(ang)*side
    human=center-direction*rng.uniform(.85,1.4);human_goal=center+direction*rng.uniform(.85,1.4)
   elif family=='merging':
    sign=rng.choice([-1,1]);human=center+sign*side*rng.uniform(.85,1.3)-.3*f;human_goal=start+(length+.2)*f
   elif family=='passing':
    offset=float(rng.uniform(.65,1.2))*rng.choice([-1,1]);human=start+(length-.3)*f+offset*side;human_goal=start+.35*f+offset*side
   else:raise ValueError(family)
   checks=[start+v*f for v in np.linspace(0,length,13)]+[human+(human_goal-human)*v for v in np.linspace(0,1,9)]
   if not all(self.sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in checks):self.geometry_rejections+=1;continue
   # Ceilings over the route and the human endpoints, independent of any future/model result.
   if not all(self.indoor(p) for p in [start,center,goal,human,human_goal]):self.geometry_rejections+=1;continue
   c=dict(seed=int(seed),scene=self.size,avatar=self.avatar,family=family,start=start.tolist(),goal=goal.tolist(),human=human.tolist(),human_goal=human_goal.tolist(),yaw=yaw,forward=f.tolist(),side=side.tolist(),reference_speed=float(rng.uniform(.4,.9)),human_speed=float(rng.uniform(.5,1.1)),traffic_seed=int(rng.integers(0,2**32)),placement_attempts=attempt+1)
   self.put_case(c);self.human.base_pos=np.array([100,start[1],100])
   for _ in range(130):
    self.ra.step(agent_0_base_vel=command(self.robot,c['goal'],.65),task=self.env.task)
    if np.linalg.norm((np.array(self.robot.base_pos)-np.array(c['goal']))[[0,2]])<.2:break
   else:self.route_rejections+=1;continue
   c['native_route_feasible']=True;self.put_case(c);return c
  raise RuntimeError('No indoor native route for '+self.size+'/'+family+' after fixed candidate budget')
 def observe(self):
  o=super().observe();o['rgb_camera_to_world']=np.array(self.sim._sensors['agent_0_articulated_agent_arm_rgb']._sensor_object.node.absolute_transformation());return o
