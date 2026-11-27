#!/usr/bin/env python3
"""Strict structural checks for v6 GLB and Godot particle integration files."""
import sys, json, os
import numpy as np
import trimesh
from upgrade_infantry_glb import load_glb,read_accessor
EXPECTED=['idle_loop','move_loop','run_loop','fire','fire_ready','aim_idle_loop','stow_weapon','lie_down','prone_idle_loop','fire_prone','rise_from_prone','hunker_down','hunkered_idle_loop','fire_hunkered','rise_from_hunkered','death','death_armed','hit_react','hit_react_armed','hit_react_hunkered','hit_react_prone','run_rifle_ready_loop','raise_weapon']

def validate(path):
 g,raw=load_glb(path)
 assert len(g['skins'])==1,'Multiple skins'
 nj=len(g['skins'][0]['joints']); assert nj<=64
 all_verts=0;triangles=0;peak_weights=0;multiweight=0;gun_verts=0
 for mesh in g['meshes']:
  for prim in mesh['primitives']:
   at=prim['attributes']
   assert {'POSITION','NORMAL','JOINTS_0','WEIGHTS_0','TEXCOORD_0'}<=set(at)
   vv=read_accessor(g,raw,at['POSITION']);ww=read_accessor(g,raw,at['WEIGHTS_0']);jj=read_accessor(g,raw,at['JOINTS_0']);ff=read_accessor(g,raw,prim['indices']).reshape(-1,3)
   assert ww.shape==(len(vv),4) and jj.shape==(len(vv),4)
   assert np.all(np.isfinite(vv)) and np.all(np.isfinite(ww))
   assert np.all(np.abs(np.sum(ww,axis=1)-1)<2e-4)
   assert np.all(jj<nj) and np.all(ww>=0)
   assert np.all(ff<len(vv))
   n_active=np.count_nonzero(ww>1e-4,axis=1)
   peak_weights=max(peak_weights,int(n_active.max()))
   multiweight+=int(np.count_nonzero(n_active>1))
   all_verts+=len(vv);triangles+=len(ff)
   if mesh['name']=='Kar98k_Slung':
    assert np.all(jj[:,0]==18) and np.all(ww[:,0]==1.0) and np.all(ww[:,1:]==0.0)
    gun_verts+=len(vv)
 assert gun_verts>1000
 assert {'RightGripContact','LeftSupportContact','RifleMuzzle'} <= {n.get('name') for n in g['nodes']}
 ibm=read_accessor(g,raw,g['skins'][0]['inverseBindMatrices'])
 assert len(ibm)==nj and np.all(np.isfinite(ibm))
 names=[a['name'] for a in g['animations']];assert names==EXPECTED,(names,EXPECTED)
 for anim in g['animations']:
  seen=set()
  for ch in anim['channels']:
   tg=(ch['target']['node'],ch['target']['path'])
   assert tg not in seen,('Duplicate channel',anim['name'],tg)
   seen.add(tg)
   s=anim['samplers'][ch['sampler']]
   t=read_accessor(g,raw,s['input']).ravel()
   val=read_accessor(g,raw,s['output'])
   assert len(t)==len(val) and t[0]==0 and t[-1]>0 and np.all(np.diff(t)>0)
   assert np.all(np.isfinite(val))
   if ch['target']['path']=='rotation':
    assert np.max(np.abs(np.linalg.norm(val,axis=1)-1))<2e-4
  assert len(seen)==21, (anim['name'],len(seen))
 gltf_scene=trimesh.load(path,force='scene',process=False)
 assert len(gltf_scene.geometry)>0
 return {'file':os.path.basename(path),'size_bytes':os.stat(path).st_size,'skin_count':1,'bones':nj,'max_weights_per_vertex':peak_weights,'vertices_with_blended_weights':multiweight,'rigid_weapon_vertices':gun_verts,'total_mesh_vertices':all_verts,'total_triangles':triangles,'animation_count':len(names),'animation_names':names,'trimesh_scene_geometry':len(gltf_scene.geometry),'socket_markers': [n['name'] for n in g['nodes'] if n.get('name') in ('RightGripContact','LeftSupportContact','RifleMuzzle')], 'engine_test':'Not tested in Godot; structural validation only'}

if __name__=='__main__':
 r=validate(sys.argv[1]);print(json.dumps(r,indent=2))
 if len(sys.argv)>2:
  with open(sys.argv[2],'w') as f:json.dump(r,f,indent=2)
