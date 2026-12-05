"""Exact native actor decoupling for kinematic, non-reactive traffic, validated against full rollouts.
Human future is independent of the robot command by construction. Both actors still use native actions.
Contacts are recomputed with native collision detection on composed articulated poses.
"""
import time,copy
import magnum as mn,numpy as np
from habitat_world import FACTORS,FREQUENCY

def full_labels(w,state,seeds):
 events=np.zeros((len(seeds),3,3),np.uint8)
 for j,seed in enumerate(seeds):
  for a in range(3):
   w.restore(state,int(seed));ever=False;done=False
   for tick in range(30):
    if not done:
     r=w.step(a);ever|=r['buffer'] or r['contact'];done=r['goal']
    events[j,a,tick//10]=ever
   # above loop overwrites until end of each horizon; event is cumulative.
 w.restore(state);return events

def fast_labels(w,state,seeds,diagnostic=False):
 # Native candidate robot trajectories, independent of non-reactive human motion.
 transforms=[];centers=[];active=[];static_flags=[]
 for a in range(3):
  w.restore(state);w.human.base_pos=np.array([100,0,100]);ts=[];cs=[];acts=[];ss=[];done=False
  for tick in range(30):
   acts.append(not done)
   if not done:
    w.ra.step(agent_0_base_vel=np.array([w.command,w.turn_command],np.float32),task=w.env.task);w.command=w.case['reference_speed']*FACTORS[a];w.turn_command=0.
   w.sim.perform_discrete_collision_detection();r=w.outcome();ss.append(r['object_contact'] or r['object_buffer'])
   ts.append(mn.Matrix4(w.robot.sim_obj.transformation));cs.append([np.array(w.robot.sim_obj.transformation.transform_point(mn.Vector3(x,0,z)))[[0,2]] for x,z in w.robot.params.navmesh_offsets])
   done|=np.linalg.norm((np.array(w.robot.base_pos)-np.array(w.case['goal']))[[0,2]])<.25
  transforms.append(ts);centers.append(cs);active.append(acts);static_flags.append(ss)
 centers=np.array(centers);active=np.array(active);events=np.zeros((len(seeds),3,3),np.uint8);contact_checks=0
 ids={w.robot.sim_obj.object_id,w.human.sim_obj.object_id}
 for j,seed in enumerate(seeds):
  w.restore(state,int(seed));w.robot.base_pos=np.array([100,0,100]);hp=[];ht=[];hj=[]
  for tick in range(30):
   w.human_update();w.t=round(w.t+.1,8)
   hp.append(np.array(w.human.base_pos)[[0,2]]);ht.append(mn.Matrix4(w.human.sim_obj.transformation));hj.append(np.array(w.human.sim_obj.joint_positions).copy())
  clearance=np.linalg.norm(centers-np.array(hp)[None,:,None,:],axis=3).min(axis=2)-.55
  flags=((clearance<.2)|np.array(static_flags))&active
  # Once the envelope event has occurred, later contacts cannot alter a cumulative label.
  for tick in range(30):
   for a in range(3):
    if not active[a,tick] or flags[a,:tick+1].any():continue
    w.robot.sim_obj.transformation=transforms[a][tick];w.human.sim_obj.transformation=ht[tick];w.human.sim_obj.joint_positions=hj[tick]
    w.sim.perform_discrete_collision_detection();contact_checks+=1
    if any({p.object_id_a,p.object_id_b}==ids for p in w.sim.get_physics_contact_points()):flags[a,tick]=True
  cumulative=np.maximum.accumulate(flags,axis=1);events[j]=cumulative[:,[9,19,29]]
 w.restore(state)
 return (events,dict(native_contact_checks=contact_checks)) if diagnostic else events
