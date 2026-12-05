"""Native static box/cart assemblies. Geometry is checked before any future labels."""
import numpy as np,magnum as mn,habitat_sim

def box_distance(points,center,half):
 return np.linalg.norm(np.maximum(abs(np.asarray(points)-np.asarray(center))-np.asarray(half),0),axis=-1)

def propose(w,c,rng):
 start=np.array(c['start']);f=np.array(c['forward']);side=np.array(c['side']);L=np.linalg.norm(np.array(c['goal'])-start)
 offsets=np.array([np.array(w.robot.sim_obj.transformation.transform_vector(mn.Vector3(x,0,z)))[[0,2]] for x,z in w.robot.params.navmesh_offsets])
 route=(start[None]+np.linspace(0,L,51)[:,None]*f)[:,None,[0,2]]+offsets[None]
 human=np.array([np.array(p)+(np.array(q)-p)*t for p,q in zip(c['human_waypoints'][:-1],c['human_waypoints'][1:]) for t in np.linspace(0,1,100)])[:,[0,2]]
 specs=[];requested=int(rng.choice([0,1,2],p=[.25,.55,.20]))
 for i in range(requested):
  kind=str(rng.choice(['crate','cart']));half=np.array([.3,.3]) if kind=='crate' else np.array([.4,.3]);height=1.1 if kind=='crate' else 1.05
  for attempt in range(40):
   center=start+f*rng.uniform(1.1,L-.2)+side*rng.choice([-1,1])*rng.uniform(1.05,1.7)
   corners=[center+np.array([sx*half[0],0,sz*half[1]]) for sx in [-1,1] for sz in [-1,1]]
   if not all(w.sim.pathfinder.is_navigable(p,max_y_delta=.15) for p in [center]+corners) or not w.indoor(center):continue
   if box_distance(route,center[[0,2]],half).min()-.25<.25:continue
   if box_distance(start[[0,2]]+offsets,center[[0,2]],half).min()-.25<.50:continue
   if box_distance(human,center[[0,2]],half).min()<.80:continue
   if any(np.linalg.norm(center[[0,2]]-np.array(s['center'])[[0,2]])<1.2 for s in specs):continue
   specs.append(dict(kind=kind,center=center.tolist(),half_xz=half.tolist(),height=height));break
 return specs

def remove(w):
 manager=w.sim.get_rigid_object_manager()
 for oid in getattr(w,'_prop_ids',[]):
  if manager.get_object_by_id(oid) is not None:manager.remove_object_by_id(oid)
 w._prop_ids=[]

def spawn(w,specs):
 manager=w.sim.get_object_template_manager();rigids=w.sim.get_rigid_object_manager()
 def part(center,half,sphere=False):
  source=manager.get_template_handles('uvSphereSolid')[0] if sphere else 'cubeSolid';name='v7_'+('sphere_' if sphere else 'box_')+'_'.join(str(v) for v in half)
  if name not in w._prop_templates:
   template=manager.get_template_by_handle(source);template.scale=mn.Vector3(*half);template.margin=.005;template.is_collidable=True;manager.register_template(template,name);w._prop_templates.add(name)
  obj=rigids.add_object_by_template_handle(name);obj.motion_type=habitat_sim.physics.MotionType.KINEMATIC;obj.translation=mn.Vector3(*center);obj.motion_type=habitat_sim.physics.MotionType.STATIC;assert np.max(abs(np.array(obj.translation)-center))<1e-5;w._prop_ids.append(obj.object_id)
 for s in specs:
  p=np.array(s['center']);hx,hz=s['half_xz'];y=p[1]
  if s['kind']=='crate':part(p+np.array([0,.55,0]),[hx,.55,hz])
  else:
   part(p+np.array([0,.32,0]),[hx,.12,hz])
   for x in [-.3,.3]:
    for z in [-.23,.23]:part(p+np.array([x,.13,z]),[.11,.11,.11],True)
   for z in [-.24,.24]:part(p+np.array([-.33,.70,z]),[.035,.35,.035])
   part(p+np.array([-.33,1.02,0]),[.035,.035,.28])

def safety(w):
 specs=w.case.get('object_specs',[])
 if not specs:return False,8.
 robot=w.robot.sim_obj.object_id;ids=set(w._prop_ids);contact=any((p.object_id_a==robot and p.object_id_b in ids) or (p.object_id_b==robot and p.object_id_a in ids) for p in w.sim.get_physics_contact_points())
 centers=np.array([np.array(w.robot.sim_obj.transformation.transform_point(mn.Vector3(x,0,z)))[[0,2]] for x,z in w.robot.params.navmesh_offsets])
 clearance=min(float(box_distance(centers,np.array(s['center'])[[0,2]],s['half_xz']).min()-.25) for s in specs)
 return bool(contact),clearance
