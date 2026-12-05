"""Phase-2 geometry/timing quality correction, independent of controller outcomes.
Safe stationary start and clear final goal; variable single/return crossings.
No filtering by model performance or realized future labels.
"""
import numpy as np,magnum as mn
from diverse_world import World as Base,SCENES,AVATARS,FAMILIES

class World(Base):
 def make_case(self,seed,family='crossing_left'):
  rng=np.random.default_rng(seed)
  for attempt in range(96):
   c=super().make_case(int(rng.integers(0,2**63)),family);f=np.array(c['forward']);L=np.linalg.norm(np.array(c['goal'])-np.array(c['start']));pts=[np.array(v) for v in c['human_waypoints']]
   if family in ['merging','following','moving_away']:pts[-1]=np.array(c['start'])+(L+1.25)*f
   if family=='following':c['human_speed']=max(.4,c['human_speed'])
   if family in ['crossing_left','crossing_right','delayed_crossing']:
    if rng.random()<.5:pts.append(pts[0].copy())
    c['initial_delay']=float(rng.uniform(0,4.0 if family!='delayed_crossing' else 6.0))
   checks=[p+(q-p)*t for p,q in zip(pts[:-1],pts[1:]) for t in np.linspace(0,1,21)]
   if not all(self.sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in checks) or not all(self.indoor(p) for p in pts):continue
   c['human_waypoints']=[p.tolist() for p in pts];c['human_goal']=pts[1].tolist();self.put_case(c)
   centers=np.array([np.array(self.robot.sim_obj.transformation.transform_point(mn.Vector3(x,0,z)))[[0,2]] for x,z in self.robot.params.navmesh_offsets]);path=np.array(checks)[:,[0,2]];wait_clear=float(np.linalg.norm(centers[None]-path[:,None],axis=2).min()-.55)
   goal_centers=centers+(np.array(c['goal'])-np.array(c['start']))[[0,2]][None];end_clear=float(np.linalg.norm(goal_centers-pts[-1][[0,2]][None],axis=1).min()-.55)
   if wait_clear<.35 or end_clear<.35:continue
   c.update(quality_version=4,safe_waiting_path_clearance=wait_clear,goal_terminal_clearance=end_clear,quality_attempts=attempt+1);self.put_case(c);return c
  raise RuntimeError('No geometry-qualified v4 case '+self.size+'/'+family)
