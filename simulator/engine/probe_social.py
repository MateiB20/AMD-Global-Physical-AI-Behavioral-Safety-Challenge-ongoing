"""Bring up the official Spot + humanoid Habitat 3 social-navigation configuration."""
import argparse,gzip,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
import habitat
from habitat.config import read_write
from habitat.config.default_structured_configs import ThirdRGBSensorConfig
from omegaconf import OmegaConf

def config(root,size='small'):
    source=root/f'data/hab3_bench_assets/episode_datasets/{size}_small.json.gz'
    dataset=json.load(gzip.open(source));dataset['episodes']=dataset['episodes'][:1]
    # Current benchmark metadata references room-semantic aliases unsupported by
    # this pinned 0.3.3 runtime. RGB/depth and agent-instance IDs do not use that
    # taxonomy. Keep all original geometry files; adapt only these scene fields.
    bench=root/'data/hab3_bench_assets/hab3-hssd';compat=root/'runtime_scene_adapter';(compat/'scenes').mkdir(parents=True,exist_ok=True)
    for child in bench.iterdir():
        link=compat/child.name
        if child.is_dir() and child.name!='scenes' and not link.exists():
            try:link.symlink_to(child,target_is_directory=True)
            except FileExistsError:
                if link.resolve()!=child.resolve():raise
    episode=dataset['episodes'][0];original=root/episode['scene_id'];scene=json.loads(original.read_text());scene.pop('semantic_scene_instance',None)
    scene_file=compat/'scenes'/original.name
    if not scene_file.exists():
        temporary=scene_file.with_name(scene_file.name+'.'+str(os.getpid())+'.tmp')
        temporary.write_text(json.dumps(scene,indent=2));temporary.replace(scene_file)
    episode['scene_id']=str(scene_file)
    scene_cfg=json.loads((bench/'hab3-hssd.scene_dataset_config.json').read_text());scene_cfg.pop('semantic_scene_descriptor_instances',None)
    for section in ['stages','objects']:
        for ext,paths in scene_cfg[section].get('paths',{}).items():scene_cfg[section]['paths'][ext]=[str(bench/x) for x in paths]
    scene_cfg['scene_instances']={'paths':{'.json':[str(compat/'scenes')]},'default_attributes':{'default_lighting':''}}
    scene_config=compat/'dataset.scene_dataset_config.json'
    if not scene_config.exists():
        temporary=scene_config.with_name(scene_config.name+'.'+str(os.getpid())+'.tmp')
        temporary.write_text(json.dumps(scene_cfg,indent=2));temporary.replace(scene_config)
    episode['scene_dataset_config']=str(scene_config)
    target=root/f'one_episode_{size}_{os.getpid()}.json.gz'
    with gzip.open(target,'wt') as f:json.dump(dataset,f)
    cfg=habitat.get_config('benchmark/multi_agent/hssd_spot_human_social_nav.yaml')
    with read_write(cfg):
        h=cfg.habitat;h.seed=421
        h.dataset.data_path=str(target);h.dataset.scenes_dir=str(compat)
        h.simulator.scene_dataset=str(scene_config)
        h.simulator.additional_object_paths=[str(root/'data/objects/ycb/configs')]
        h.simulator.concur_render=False;h.simulator.kinematic_mode=True;h.simulator.ctrl_freq=30.;h.simulator.ac_freq_ratio=1
        h.simulator.agents.agent_0.articulated_agent_urdf=str(root/'data/robots/hab_spot_arm/urdf/hab_spot_arm.urdf')
        h.simulator.agents.agent_1.articulated_agent_urdf=str(root/'data/humanoids/humanoid_data/female_2/female_2.urdf')
        h.simulator.agents.agent_1.motion_data_path=str(root/'data/humanoids/humanoid_data/female_2/female_2_motion_data_smplx.pkl')
        h.simulator.agents.agent_0.sim_sensors.third_rgb_sensor=ThirdRGBSensorConfig(height=360,width=640)
        for name in ['arm_rgb_sensor','arm_depth_sensor']:
            s=h.simulator.agents.agent_0.sim_sensors[name];s.height=240;s.width=320;s.hfov=80
        h.simulator.agents.agent_0.sim_sensors.arm_depth_sensor.normalize_depth=False
        h.simulator.agents.agent_0.sim_sensors.arm_depth_sensor.max_depth=8.
        h.task.min_start_distance=1.;h.task.min_distance_start_agents=2.
        h.task.object_in_hand_sample_prob=0.
        h.environment.max_episode_steps=600
    return cfg

