#!/usr/bin/env python3
"""Upgrade v4 GLB: continuous blended uniform, non-fatal hit reaction clips.
Preserves the one 19-bone skin, rigid Weapon joint, all original textures/equipment.
Requires numpy scipy trimesh and v4 helper scripts in same folder.
"""
import os, sys, math, json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R
from upgrade_infantry_glb import load_glb, add_accessor, read_accessor
from upgrade_infantry_glb_v4 import (Rig, BONE_NAMES, basic_pose, posture_pose,
    STAND_AIM_LOCAL, start_rifle_local, normalize, rot_x, rot_z, write_glb)

MAT={'feldgrau':0,'trousers':1,'skin':7,'dark':10,'canvas':3}
JOINT={n:i for i,n in enumerate(BONE_NAMES)}
class Builder:
 def __init__(self):self.groups={}
 def add(self,mat, v,f,uv, skin):
  v=np.asarray(v,np.float32); f=np.asarray(f,np.int32)
  uv=np.asarray(uv,np.float32); skin=list(skin)
  if f.min()<0 or f.max()>=len(v):raise ValueError('invalid face')
  self.groups.setdefault(mat,[]).append((v,f,uv,skin))
 def tube(self,mat,centers,radii,weights,sectors=40,folds=.0,phase=0.):
  """One continuous smoothly skinned garment following an anatomically shaped loft."""
  P=np.asarray(centers,float);radii=np.asarray(radii,float)
  assert len(P)==len(radii)==len(weights)
  verts=[];uvs=[];sw=[];faces=[]
  for i,(p,(a,b),wj) in enumerate(zip(P,radii,weights)):
   tan=P[min(i+1,len(P)-1)]-P[max(0,i-1)];tan/=np.linalg.norm(tan)
   anchor=np.array([0.,0.,1.]) if abs(tan[2])<.75 else np.array([0.,1.,0.])
   side=np.cross(anchor,tan);side/=np.linalg.norm(side)
   depth=np.cross(tan,side);depth/=np.linalg.norm(depth)
   if side[0]<0: side=-side;depth=-depth
   for k in range(sectors):
    angle=2*np.pi*k/sectors
    c,s=np.cos(angle),np.sin(angle)
    # Subtle material drape / soft folds, not evenly repeated hard rings.
    wobble=1+folds*(.56*np.sin(5*angle+phase+i*.49)+.25*np.sin(9*angle-phase-i*.37))
    vert=p+(a*c*side+b*s*depth)*wobble
    # Cloth stress lines create contour at knees/elbows but do not create hard facets.
    verts.append(vert)
    uvs.append((k/sectors*2.2,(i/max(1,len(P)-1))*2.7))
    sw.append(wj)
  for i in range(len(P)-1):
   for j in range(sectors):
    a=i*sectors+j;b=i*sectors+(j+1)%sectors
    c=(i+1)*sectors+j;d=(i+1)*sectors+(j+1)%sectors
    radial=(verts[a]-P[i]);n=np.cross(np.array(verts[b])-verts[a],np.array(verts[c])-verts[a])
    if np.dot(n,radial)>=0:faces.extend([[a,b,c],[b,d,c]])
    else:faces.extend([[a,c,b],[b,c,d]])
  # Close the garment at either end (slightly inside to minimize z-fighting).
  for j in [0,len(P)-1]:
   base=len(verts);verts.append(P[j]);uvs.append((.5,.5));sw.append(weights[j])
   for k in range(sectors):
    a=j*sectors+k;b=j*sectors+(k+1)%sectors
    normal=np.cross(np.array(verts[a])-P[j],np.array(verts[b])-P[j]); tangent=P[1]-P[0] if j==0 else P[-1]-P[-2]
    if np.dot(normal,tangent)*(1 if j==len(P)-1 else -1)>0:faces.append([base,a,b])
    else:faces.append([base,b,a])
  self.add(mat,verts,faces,uvs,sw)
 def patch(self,mat,xyz,bone):
  m=trimesh.creation.icosphere(subdivisions=2)
  v=np.array(m.vertices)*np.asarray(xyz[1])+np.asarray(xyz[0]);f=np.array(m.faces)
  uv=np.column_stack((v[:,0]*4.,v[:,1]*4.))
  self.add(mat,v,f,uv,[{bone:1}]*len(v))

def w(**kwargs):return {JOINT[k]:v for k,v in kwargs.items()}
def blend(a,b,f):return {a:1-f,b:f}

def smoothstep(a,b,x):
 y=np.clip((x-a)/(b-a),0,1);return y*y*(3-2*y)

def make_uniform(b):
 # Contoured tunic: fitted collar, shoulder slope, broad chest, waist taper, wool skirt.
 # Unlike v4 it is blended across Hips/Spine/Chest rather than following one rigid chest bone.
 rings=[
  (.976,.211,.123,.012),(.995,.218,.134,.010),(1.025,.223,.134,.011),
  (1.062,.220,.131,.010),(1.105,.216,.124,.009),(1.148,.208,.120,.006),
  (1.190,.205,.118,.003),(1.232,.214,.124,.002),(1.276,.225,.129,0),
  (1.316,.241,.137,0),(1.357,.253,.143,-.004),(1.395,.265,.147,-.004),
  (1.438,.272,.146,0),(1.479,.250,.135,.005),(1.511,.212,.113,.007),
  (1.536,.151,.096,.007),(1.558,.095,.074,.008)]
 weights=[]
 for y,rx,rz,zc in rings:
  if y<1.075:weights.append(w(Hips=.78,Spine=.22))
  elif y<1.19:
   f=smoothstep(1.075,1.19,y);weights.append(w(Hips=.78-.62*f,Spine=.22+.38*f,Chest=.24*f))
  elif y<1.385:
   f=smoothstep(1.19,1.385,y);weights.append(w(Hips=.16*(1-f),Spine=.60*(1-f),Chest=.24+.76*f))
  else:weights.append(w(Chest=1))
 b.tube('feldgrau',[(0,y,z) for y,rx,rz,z in rings],
        [(rx,rz) for y,rx,rz,z in rings],weights,64,.008)
 # Narrow waist-band/pants emerges from beneath tunic; hip-bone follows pelvis.
 b.tube('trousers',[(0,y,0) for y in [.889,.913,.942,.969,.986]],
        [(.194,.117),(.204,.122),(.208,.128),(.208,.128),(.208,.126)],
        [w(Hips=1)]*5,48,.009)
 # Continuous wool sleeves with 2-3-bone blend around shoulder and elbow.
 for sign,side in [(-1,'L'),(1,'R')]:
  shoulder=np.array([sign*.279,1.472,0.]);elbow=np.array([sign*.401,1.216,-.019]);wrist=np.array([sign*.434,.975,-.054]);
  centers=[];radii=[];ww=[]
  for t in np.linspace(0,1,21):
   # Curved anatomical shoulder -> elbow -> wrist, avoid tapered rigid cylinders.
   if t<=.51:
    u=t/.51
    p=shoulder*(1-u)+elbow*u+np.array([sign*.008*math.sin(u*math.pi),-.008*math.sin(u*math.pi),-.004*math.sin(u*math.pi)])
    ra=np.interp(u,[0,.25,.55,.85,1],[.088,.093,.087,.077,.073]); rb=ra*1.05
    mix=smoothstep(.03,.24,u)
    skin={JOINT['Chest']:1-mix,JOINT['UpperArm_'+side]:mix}
   else:
    u=(t-.51)/.49;p=elbow*(1-u)+wrist*u+np.array([sign*.005*math.sin(u*math.pi),0,-.007*math.sin(u*math.pi)])
    ra=np.interp(u,[0,.22,.55,.8,1],[.074,.078,.065,.059,.052]);rb=ra*1.055
    skin={JOINT['UpperArm_'+side]:1.0}
   # Blended elbow ring on both sides of the joint prevents a detached sleeve hinge.
   if p[1]<1.33:
    f=smoothstep(1.33,1.10,float(p[1]))
    skin=blend(JOINT['UpperArm_'+side],JOINT['Forearm_'+side],f)
   centers.append(p);radii.append((ra,rb));ww.append(skin)
  b.tube('feldgrau',centers,radii,ww,36,.012,phase=sign*.5)
  # Soft tight circular cuff follows forearm, not detached block-shaped mitten.
  loc=wrist
  b.tube('feldgrau',[loc+np.array([0,.013,0]),loc,loc+np.array([0,-.017,0])],
    [(.054,.055),(.055,.057),(.050,.052)],[w(**{'Forearm_'+side:1})]*3,32,.004)
  # Flexible trouser legs: smooth pants at knee with Thigh/Shin weight blending.
  hip=np.array([sign*.136,.967,.005]); knee=np.array([sign*.146,.560,-.006]);ankle=np.array([sign*.152,.405,.011])
  centers=[];radii=[];ww=[]
  for t in np.linspace(0,1,27):
   if t<.64:
    u=t/.64; p=hip*(1-u)+knee*u+np.array([sign*.013*math.sin(np.pi*u),.0,-.009*math.sin(np.pi*u)])
    ra=np.interp(u,[0,.22,.44,.65,.84,1],[.116,.113,.103,.093,.087,.082]);rb=ra*1.08
    mix=smoothstep(0,.21,u)
    skin=blend(JOINT['Hips'],JOINT['Thigh_'+side],mix)
   else:
    u=(t-.64)/.36;p=knee*(1-u)+ankle*u
    ra=np.interp(u,[0,.22,.6,1],[.083,.086,.081,.074]);rb=ra*1.10
    skin={JOINT['Shin_'+side]:1.0}
   # Skin the knee across thigh AND shin (without discontinuity at the bend).
   if p[1]<.68:
    f=smoothstep(.68,.45,float(p[1]))
    skin=blend(JOINT['Thigh_'+side],JOINT['Shin_'+side],f)
   centers.append(p);radii.append((ra,rb));ww.append(skin)
  b.tube('trousers',centers,radii,ww,40,.016,phase=sign*1.2)


def _add_uint_accessor(g,raw,arr,type_name):
 arr=np.ascontiguousarray(arr)
 while len(raw)%4:raw.append(0)
 off=len(raw);raw.extend(arr.tobytes())
 vi=len(g['bufferViews']);g['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':arr.nbytes})
 ai=len(g['accessors']);g['accessors'].append({'bufferView':vi,'componentType':5123 if arr.dtype==np.dtype('<u2') else 5125,'count':len(arr),'type':type_name})
 return ai

def add_smooth_mesh(g,raw):
 b=Builder();make_uniform(b)
 # Remove original rigid main tunic and trousers; retain head, boots, leather, equipment, helmet, detailed stitches.
 old=g['meshes'][0]['primitives']
 g['meshes'][0]['primitives']=[p for p in old if p['material'] not in [0,1]]
 info={}
 for mat,sections in b.groups.items():
  verts=[];uvs=[];norms=[];joints=[];weights=[];faces=[];offset=0
  for v,f,uv,skin in sections:
   tm=trimesh.Trimesh(vertices=v,faces=f,process=False)
   n=np.asarray(tm.vertex_normals,np.float32)
   j=np.zeros((len(v),4),np.uint16);wa=np.zeros((len(v),4),np.float32)
   for k,ws in enumerate(skin):
    ordered=sorted(ws.items(),key=lambda item:-item[1]);total=sum(val for _,val in ordered)
    for q,(bone,frac) in enumerate(ordered[:4]):j[k,q]=bone;wa[k,q]=frac/total
   verts.append(v);uvs.append(uv);norms.append(n);joints.append(j);weights.append(wa);faces.append(f.astype(np.uint32)+offset);offset+=len(v)
  v=np.concatenate(verts);f=np.concatenate(faces);uv=np.concatenate(uvs);n=np.concatenate(norms)
  j=np.concatenate(joints);wa=np.concatenate(weights)
  attr={
   'POSITION':add_accessor(g,raw,v,typename='VEC3'),
   'NORMAL':add_accessor(g,raw,n,typename='VEC3'),
   'TEXCOORD_0':add_accessor(g,raw,uv,typename='VEC2'),
   'JOINTS_0':_add_uint_accessor(g,raw,j.astype('<u2'),'VEC4'),
   'WEIGHTS_0':add_accessor(g,raw,wa,typename='VEC4')}
  ind=_add_uint_accessor(g,raw,f.reshape(-1).astype('<u4'),'SCALAR')
  ai=attr['POSITION'];g['accessors'][ai]['min']=v.min(axis=0).astype(float).tolist();g['accessors'][ai]['max']=v.max(axis=0).astype(float).tolist()
  mi=len(g['meshes']);g['meshes'].append({'name':'Blended_Anatomical_'+mat+'_v5','primitives':[{'attributes':attr,'indices':ind,'material':MAT[mat],'mode':4}]})
  ni=len(g['nodes']);g['nodes'].append({'name':'Deforming_'+mat+'_Mesh_v5','mesh':mi,'skin':0});g['nodes'][0]['children'].append(ni)
  info[mat]={'vertices':len(v),'triangles':len(f),'max_influences':int(np.max(np.count_nonzero(wa>1e-6,axis=1)))}
 return info

HIT_NAMES=['hit_react','hit_react_armed','hit_react_hunkered','hit_react_prone']

def hit_pose(rig,kind,u):
 # Smooth flinch with rapid onset & recovery. At first/last key, pose == appropriate idle/aim.
 impact=math.sin(math.pi * (u**.45))**3
 impact=max(0.,impact)
 if kind=='hit_react_hunkered':
  p=posture_pose('hunkered',1);b,_=rig.gun_world(p,STAND_AIM_LOCAL)
  target=rig.gun_local_from_world(p,b,normalize([-.3,.025,-.954]))
 elif kind=='hit_react_prone':
  p=posture_pose('prone',1);target=start_rifle_local(p,rig,'prone')
 else:
  p=basic_pose();target=STAND_AIM_LOCAL
 # Shots to upper body read as a chest compression/recoil, lateral shoulder rotation and head flinch.
 existing=p['rotation']
 existing['Spine']=existing['Spine']*rot_x(7.5*impact)*rot_z(-4.0*impact)
 existing['Chest']=existing['Chest']*rot_x(11.0*impact)*rot_z(7.0*impact)
 existing['Neck']=existing['Neck']*rot_x(-6.0*impact)
 existing['Head']=existing['Head']*rot_z(-5.5*impact)*rot_x(-7.0*impact)
 if kind=='hit_react':
  existing['UpperArm_L']=rot_x(-22*impact)*rot_z(-9*impact)
  existing['UpperArm_R']=rot_x(-32*impact)*rot_z(8*impact)
  existing['Forearm_L']=rot_x(-18*impact)
  existing['Forearm_R']=rot_x(-20*impact)
 else:
  rig.gun_drive(p,target,recoil=.019*impact,hand_alpha_l=1,hand_alpha_r=1)
 return p

def add_hit_clip(g,raw,rig,name):
 duration=.82 if name=='hit_react' else .76
 frames=36;times=np.linspace(0,duration,frames,dtype=np.float32)
 poses=[hit_pose(rig,name,u) for u in np.linspace(0,1,frames)]
 tin=add_accessor(g,raw,times,typename='SCALAR',bounds=True)
 anim={'name':name,'channels':[],'samplers':[], 'extras':{'cycle':False,'purpose':'nonfatal bullet-impact flinch; VFX provided by Godot scene'}}
 for bone in BONE_NAMES:
  vals=np.asarray([p['rotation'][bone].as_quat() for p in poses],np.float32)
  for i in range(1,len(vals)):
   if np.dot(vals[i],vals[i-1])<0:vals[i]*=-1
  ai=add_accessor(g,raw,vals,typename='VEC4')
  si=len(anim['samplers']);anim['samplers'].append({'input':tin,'output':ai,'interpolation':'LINEAR'})
  anim['channels'].append({'sampler':si,'target':{'node':rig.names[bone],'path':'rotation'}})
 for bone in ['Root','Weapon']:
  default=rig.base_t[bone] if bone=='Weapon' else np.zeros(3)
  vals=np.asarray([p['translation'].get(bone,default) for p in poses],np.float32)
  ai=add_accessor(g,raw,vals,typename='VEC3');si=len(anim['samplers'])
  anim['samplers'].append({'input':tin,'output':ai,'interpolation':'LINEAR'})
  anim['channels'].append({'sampler':si,'target':{'node':rig.names[bone],'path':'translation'}})
 g['animations'].append(anim)
 return {'name':name,'duration':duration}

def main(src,dst):
 g,raw=load_glb(src)
 rig=Rig(g)
 geometry=add_smooth_mesh(g,raw)
 clips=[add_hit_clip(g,raw,rig,n) for n in HIT_NAMES]
 g['nodes'][0].setdefault('extras',{}).update({'rig_version':5,'surface_skinning':'Blended Hips/Spine/Chest, Shoulder/UpperArm/Forearm, and Thigh/Shin (up to 3 bones)','animation_hit_reactions':HIT_NAMES,'particle_fx':'Godot4 scripted BoneAttachment3D muzzle and impact particles'})
 g['asset']['generator']='WWII Infantry original character v5: anatomically contoured blended uniform + nonfatal hit animations'
 write_glb(g,raw,dst)
 return {'skins':len(g['skins']),'bones':len(g['skins'][0]['joints']),'animations':[a['name'] for a in g['animations']],'refined':geometry,'size_bytes':os.stat(dst).st_size}

if __name__=='__main__':
 s=sys.argv[1];out=sys.argv[2];r=main(s,out);print(json.dumps(r,indent=2))
 with open(os.path.splitext(out)[0]+'_manifest.json','w') as f:json.dump(r,f,indent=2)
