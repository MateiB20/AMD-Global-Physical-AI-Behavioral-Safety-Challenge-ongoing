import numpy as np
import magnum as mn

def scenario(sim,seed):
    rng=np.random.default_rng(seed);sim.pathfinder.seed(seed)
    for attempt in range(5000):
        start=np.array(sim.pathfinder.get_random_navigable_point());ang=rng.uniform(-np.pi,np.pi)
        f=np.array([np.cos(ang),0,-np.sin(ang)]);side=np.array([f[2],0,-f[0]])
        center=start+1.8*f;human=center+1.0*side;target=center-1.0*side;goal=start+3.8*f
        checks=[start,goal,human,target,center]+[start+v*f for v in np.linspace(-.3,4.1,25)]+[center+v*side for v in np.linspace(-1,1,9)]
        if all(sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in checks):
            return dict(start=start.tolist(),goal=goal.tolist(),human=human.tolist(),human_goal=target.tolist(),yaw=float(ang),forward=f.tolist(),side=side.tolist(),attempts=attempt+1)
    raise RuntimeError('Could not find an open crossing on the real furnished navmesh')

def command(robot,goal,speed):
    # Spot's base wrapper has an extra X rotation. Steering must be computed
    # in the world ground plane, not by interpreting wrapper-local Z as lateral.
    f=np.array(robot.sim_obj.transformation.transform_vector(mn.Vector3(1,0,0)))[[0,2]]
    g=(np.array(goal)-np.array(robot.base_pos))[[0,2]]
    angle=np.arctan2(f[1]*g[0]-f[0]*g[1],np.dot(f,g))
    return np.array([speed if abs(angle)<.45 else 0.,float(np.clip(2*angle,-1.2,1.2))],dtype=np.float32)

def depth_image(obs):
    x=np.asarray(obs['agent_0_articulated_agent_arm_depth'])
    return x[...,0] if x.ndim==3 else x

