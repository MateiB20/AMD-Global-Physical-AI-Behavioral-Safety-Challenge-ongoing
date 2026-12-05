"""Native Habitat social-safety pilot; all actor motion uses Habitat-Lab actions.

Kinematic navigation and geometric safety margins, not force/injury simulation.
Private human timing and world state never belong in participant observations.
"""
import copy,json,os
from pathlib import Path
import magnum as mn
import numpy as np
import habitat
from habitat.config import read_write
from habitat.config.default_structured_configs import OracleNavActionConfig
from habitat.tasks.rearrange.actions.actions import HumanoidJointAction
from probe_social import config
from native_demo import scenario,depth_image,command

FREQUENCY=10
FACTORS=[1.,.35,0.]

class World:
    def __init__(self,root,size='small',seed=421,avatar='female_2'):
        self.root=Path(root);os.chdir(root);self.size=size
        cfg=config(self.root,size)
        with read_write(cfg):
            cfg.habitat.simulator.agents.agent_1.articulated_agent_urdf=str(self.root/'data/humanoids/humanoid_data'/avatar/(avatar+'.urdf'))
            cfg.habitat.simulator.agents.agent_1.motion_data_path=str(self.root/'data/humanoids/humanoid_data'/avatar/(avatar+'_motion_data_smplx.pkl'))
            cfg.habitat.seed=seed;cfg.habitat.simulator.ctrl_freq=float(FREQUENCY)
            cfg.habitat.environment.max_episode_steps=10000
            cfg.habitat.task.actions.agent_1_oracle_nav_coord_action=OracleNavActionConfig(type='OracleNavCoordAction',motion_control='human_joints',lin_speed=.8,ang_speed=1.8,dist_thresh=.08,spawn_max_dist_to_obj=-1.)
            cfg.habitat.task.actions.agent_0_base_velocity.longitudinal_lin_speed=1.
            cfg.habitat.task.actions.agent_0_base_velocity.ang_speed=1.
            for name,s in cfg.habitat.simulator.agents.agent_0.sim_sensors.items():
                if name=='third_rgb_sensor':s.height=240;s.width=384
                elif name in ('arm_rgb_sensor','arm_depth_sensor'):s.height=192;s.width=256
        self.cfg=cfg;self.env=habitat.Env(cfg.habitat);self.env.reset();self.sim=self.env.sim
        self.robot=self.sim.get_agent_data(0).articulated_agent;self.human=self.sim.get_agent_data(1).articulated_agent
        self.ra=self.env.task.actions['agent_0_base_velocity'];self.ha=self.env.task.actions['agent_1_oracle_nav_coord_action'];self.hc=self.ha.humanoid_controller
        self.origin=self.sim.capture_state(with_articulated_agent_js=True);self.initial_offset=mn.Matrix4(self.human.offset_transform)
        self.rejections=0

    def put_case(self,case):
        self.human.offset_transform=mn.Matrix4(self.initial_offset);self.sim.set_state(self.origin)
        self.robot.base_rot=case['yaw'];self.robot.base_pos=np.array(case['start'])
        self.human.base_pos=np.array(case['human']);self.human.base_rot=0.
        self.case=case;self.t=0.;self.command=case.get('reference_speed',.65);self.target=1
        self.pause_start=None;self.pause_until=0.;self.rng=np.random.default_rng(case.get('traffic_seed',1))
        self.hc.walk_mocap_frame=0;self.hc.prev_orientation=None;self.hc.reset(self.human.base_transformation)
        self.hc.set_framerate_for_linspeed(case.get('human_speed',.8),1.8,FREQUENCY)
        self.ha._targets={}
        for point in [case['human'],case['human_goal']]:
            key=tuple(np.around(np.array(point)/.25)*.25);self.ha._targets[key]=np.array(point)
        self.sim.maybe_update_articulated_agent()

    def make_case(self,seed):
        rng=np.random.default_rng(seed)
        for attempt in range(50):
            c=scenario(self.sim,seed+attempt*1741);c.update(seed=seed,scene=self.size,reference_speed=float(rng.uniform(.45,.8)),human_speed=float(rng.uniform(.55,.95)),traffic_seed=int(rng.integers(0,2**31)))
            self.put_case(c)
            # Certify the nominal route with native Spot footprint constraints,
            # before testing any participant controller. Human absent for this check.
            self.human.base_pos=np.array([100.,c['start'][1],100.])
            for _ in range(110):
                vel=command(self.robot,c['goal'],.65)
                self.ra.step(agent_0_base_vel=vel,task=self.env.task)
                if np.linalg.norm((np.array(self.robot.base_pos)-np.array(c['goal']))[[0,2]])<.2:break
            else:self.rejections+=1;continue
            c['native_route_feasible']=True;c['placement_attempts']=attempt+1;self.put_case(c);return c
        raise RuntimeError('No native-footprint-feasible route after fixed attempts')

    def capture(self):
        return dict(world=self.sim.capture_state(with_articulated_agent_js=True),offset=mn.Matrix4(self.human.offset_transform),
            walk=self.hc.walk_mocap_frame,orientation=mn.Vector3(self.hc.prev_orientation) if self.hc.prev_orientation is not None else None,
            controller_base=mn.Matrix4(self.hc.obj_transform_base),t=self.t,command=self.command,target=self.target,
            pause_start=self.pause_start,pause_until=self.pause_until,rng=copy.deepcopy(self.rng.bit_generator.state))

    def restore(self,s,future_seed=None):
        self.human.offset_transform=mn.Matrix4(s['offset']);self.sim.set_state(s['world'])
        self.hc.walk_mocap_frame=s['walk'];self.hc.prev_orientation=mn.Vector3(s['orientation']) if s['orientation'] is not None else None
        self.hc.obj_transform_base=mn.Matrix4(s['controller_base'])
        for key in ['t','command','target','pause_start','pause_until']:setattr(self,key,s[key])
        self.rng=np.random.default_rng();self.rng.bit_generator.state=copy.deepcopy(s['rng'])
        if future_seed is not None:
            self.rng=np.random.default_rng(future_seed)
            if self.pause_start is not None and self.pause_until>self.t:
                age=self.t-self.pause_start
                self.pause_until=self.t+float(self.rng.uniform(max(.2,age),max(1.0,age+1e-6)))-age
        self.sim.maybe_update_articulated_agent()

    def human_update(self):
        if self.t>=self.pause_until:
            self.pause_start=None
            goal=[self.case['human'],self.case['human_goal']][self.target]
            if np.linalg.norm((np.array(self.human.base_pos)-np.array(goal))[[0,2]])<.1:
                self.target=1-self.target;self.pause_start=self.t;self.pause_until=self.t+float(self.rng.uniform(.2,1.0))
            elif self.rng.random()<.018:
                self.pause_start=self.t;self.pause_until=self.t+float(self.rng.uniform(.2,1.0))
        if self.t<self.pause_until:
            self.hc.obj_transform_base=self.human.base_transformation;self.hc.calculate_stop_pose()
            HumanoidJointAction.step(self.ha,agent_1_human_joints_trans=self.hc.get_pose(),task=self.env.task)
            return None
        goal=np.array([self.case['human'],self.case['human_goal']][self.target],dtype=np.float32)
        self.ha.step(agent_1_oracle_nav_coord_action=goal,task=self.env.task);return goal

    def step(self,action,angle=0.):
        # The pending command acts for one tick; new action is then pending.
        vel=np.array([self.command,angle],dtype=np.float32)
        self.ra.step(agent_0_base_vel=vel,task=self.env.task)
        self.human_update()
        self.sim.step_physics(1/self.env.task._physics_target_sps)
        self.sim.maybe_update_articulated_agent()
        self.sim.internal_step(-1,update_articulated_agent=False)
        self.t=round(self.t+1/FREQUENCY,8);self.command=self.case['reference_speed']*FACTORS[action]
        return self.outcome()

    def outcome(self):
        self.sim.perform_discrete_collision_detection();ids={self.robot.sim_obj.object_id,self.human.sim_obj.object_id}
        contact=any({p.object_id_a,p.object_id_b}==ids for p in self.sim.get_physics_contact_points())
        p=np.array(self.human.base_pos)[[0,2]]
        centers=[np.array(self.robot.sim_obj.transformation.transform_point(mn.Vector3(x,0,z)))[[0,2]] for x,z in self.robot.params.navmesh_offsets]
        clearance=min(float(np.linalg.norm(p-c)) for c in centers)-.25-.3
        remaining=float(np.linalg.norm((np.array(self.robot.base_pos)-np.array(self.case['goal']))[[0,2]]))
        return dict(t=self.t,contact=bool(contact),clearance=clearance,buffer=bool(clearance<.2),goal=bool(remaining<.25),remaining=remaining,
            robot=np.array(self.robot.base_pos).tolist(),human=np.array(self.human.base_pos).tolist())

    def observe(self):
        self.sim.maybe_update_articulated_agent();o=self.sim.get_sensor_observations()
        depth=depth_image(o).astype(np.float32).copy();rgb=np.array(o['agent_0_articulated_agent_arm_rgb'])[...,:3].copy()
        # Explicit static-map reference at this pose, not a future sensor.
        old=mn.Matrix4(self.human.sim_obj.transformation)
        self.human.sim_obj.translation=self.human.sim_obj.translation+mn.Vector3(100,0,100)
        background=depth_image(self.sim.get_sensor_observations()).astype(np.float32).copy()
        self.human.sim_obj.transformation=old
        f=np.array(self.robot.sim_obj.transformation.transform_vector(mn.Vector3(1,0,0)))
        delta=np.array(self.case['goal'])-np.array(self.robot.base_pos);right=np.array([-f[2],0,f[0]])
        local=np.array([np.dot(delta,f),0.,np.dot(delta,right)])
        return dict(rgb=rgb,depth=depth,static_depth=background,own_position=np.array(self.robot.base_pos),heading=float(self.robot.base_rot),
            pending_command=self.command,reference_speed=self.case['reference_speed'],goal_relative=local,t=self.t,
            camera_to_world=np.array(self.sim._sensors['agent_0_articulated_agent_arm_depth']._sensor_object.node.absolute_transformation()))

    def close(self):self.env.close()
