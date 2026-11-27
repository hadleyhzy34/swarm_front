#!/usr/bin/env python3
"""Add original unmarked historical-inspired detailing to the existing single-skin GLB.

All added pieces use exactly one weight on an existing joint, no skeleton changes.
Coordinates are original world-space bind pose in metres (+Y up, -Z forward).
"""
import math
from collections import defaultdict
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

BONE_NAMES=['Root','Hips','Spine','Chest','Neck','Head','UpperArm_L','Forearm_L','Hand_L',
            'UpperArm_R','Forearm_R','Hand_R','Thigh_L','Shin_L','Foot_L','Thigh_R','Shin_R','Foot_R','Weapon']
MAT={k:i for i,k in enumerate(['feldgrau','trousers','helmet','canvas','leather','boot','steel','skin','walnut','silver','dark','eyes'])}
PARTS=[]

def add_piece(name,mesh,mat,bone,group='Uniform'):
    assert mat in MAT and bone in BONE_NAMES and group in ('Uniform','Equipment','Rifle')
    m=mesh.copy()
    m.remove_unreferenced_vertices()
    assert len(m.vertices)>0 and len(m.faces)>0
    PARTS.append((name,group,mat,BONE_NAMES.index(bone),m))

def sph(name,ctr,rad,mat,bone,group='Uniform',sub=1):
    m=trimesh.creation.icosphere(subdivisions=sub,radius=1.)
    m.vertices=np.asarray(m.vertices)*np.asarray(rad)+np.asarray(ctr)
    add_piece(name,m,mat,bone,group)

def box(name,ctr,extents,mat,bone,group='Uniform',rpy=None):
    m=trimesh.creation.box(extents=extents)
    if rpy is not None:m.vertices=np.asarray(m.vertices)@R.from_euler('xyz',rpy,degrees=True).as_matrix().T
    m.apply_translation(ctr)
    add_piece(name,m,mat,bone,group)

def cyl(name,a,b,r,mat,bone,group='Uniform',sections=10):
    a=np.asarray(a,float);b=np.asarray(b,float)
    vec=b-a; h=np.linalg.norm(vec)
    if h<1.e-6:return
    m=trimesh.creation.cylinder(radius=r,height=h,sections=sections)
    align=R.align_vectors([vec/h],[[0,0,1]])[0]
    m.vertices=np.asarray(m.vertices)@align.as_matrix().T+(a+b)*.5
    add_piece(name,m,mat,bone,group)

def strip(name,pts,rad,mat,bone,group='Uniform',sections=8):
    for i,(a,b) in enumerate(zip(pts[:-1],pts[1:])):
        cyl(name+f'_{i}',a,b,rad,mat,bone,group,sections)
    for i,p in enumerate(pts[1:-1]):
        sph(name+f'_joint{i}',p,[rad,rad,rad],mat,bone,group,0)


def setup():
    PARTS.clear()
    # 1) Cloth geometry: epaulettes, folded seam piping, tunic placket buttons.
    for s,side in [(-1,'L'),(1,'R')]:
        box('Shoulder_Tab_'+side,(s*.214,1.536,-.028),(.104,.013,.18),'feldgrau','Chest',rpy=[0,0,(-7 if s>0 else 7)])
        strip('Shoulder_Tab_Edge_'+side,[(s*.171,1.545,-.100),(s*.216,1.545,-.113),(s*.258,1.525,-.094)],.0024,'canvas','Chest')
        sph('Shoulder_Epaulette_Stud_'+side,(s*.157,1.546,-.081),(.008,.004,.008),'silver','Chest')
        # Shoulder sleeve seams are soft subdued raised welting rather than rank markings.
        strip('Sleeve_Cap_Seam_'+side,[(s*.268,1.503,-.093),(s*.312,1.482,-.109),(s*.350,1.441,-.091)],.0022,'canvas','UpperArm_'+side)
        # Bent elbows currently reveal a rigid gap. Soft round joint-fold masks it.
        sph('Sleeve_Elbow_Cloth_Gusset_'+side,(s*.410,1.225,-.004),(.070,.077,.077),'feldgrau','Forearm_'+side,sub=2)
        for j,d in enumerate([-.030,0,.031]):
            strip('Elbow_Fabric_Fold_'+side+str(j),[
                (s*.392+d,1.229,-.075),(s*.417+d*.5,1.205,-.074),(s*.441+d,1.194,-.060)
            ],.00175,'canvas','Forearm_'+side)
        # Knee overlay is same trouser textile, not a modern tactical knee pad.
        sph('Knee_Wool_Gusset_'+side,(s*.146,.540,.010),(.086,.071,.082),'trousers','Shin_'+side,sub=2)
        strip('Knee_Upper_Fold_'+side,[(s*.089,.567,-.060),(s*.146,.573,-.080),(s*.204,.567,-.053)],.0024,'canvas','Shin_'+side)
        strip('Knee_Lower_Fold_'+side,[(s*.098,.509,-.064),(s*.147,.497,-.077),(s*.198,.509,-.061)],.0018,'canvas','Shin_'+side)
        # Distinct seam at top of boots, plus stitched welt around cap toe.
        for y in [.315,.331]:
            strip(f'Boot_Shaft_Stitch_{side}_{y}',[
                (s*.152-.050,y,-.057),(s*.152,y+.008,-.083),(s*.152+.050,y,-.057)
            ],.00165,'dark','Shin_'+side)
        for z in [-.168,-.135,-.100]:
            strip(f'Boot_Toe_Leather_Grain_{side}_{z}',[
                (s*.152-.043,.041,z),(s*.152,.035,z-.006),(s*.152+.043,.041,z)
            ],.0015,'leather','Foot_'+side)
    # Small front tunic placket / central seam and faceted dark metallic buttons.
    strip('Tunic_Centre_Placket',[(0,1.52,-.111),(0,1.45,-.152),(0,1.38,-.165),(0,1.23,-.160)],.0019,'dark','Chest')
    for i,y in enumerate([1.482,1.445,1.409,1.371,1.335,1.294,1.251]):
        z=-.151 if y<=1.445 else -.120
        sph(f'Front_Tunic_Button_{i}',(.009,y,z-.010),(.006,.006,.0036),'silver','Chest',sub=1)
    for s,side in [(-1,'L'),(1,'R')]:
        strip('Collar_Cloth_Upper_Edge_'+side,[(s*.03,1.594,-.08),(s*.070,1.595,-.07),(s*.091,1.578,-.060)],.0021,'canvas','Chest')
        strip('Pocket_Flap_Bar_Tack_'+side,[(s*.099,1.429,-.176),(s*.110,1.435,-.177)],.0025,'canvas','Chest')
        # Side skirt hem and concealed belt-loop leather tab.
        strip('Skirt_Hem_Stitch_'+side,[(s*.09,1.040,-.126),(s*.18,1.043,-.129),(s*.25,1.060,-.083)],.0017,'canvas','Chest')
        box('Belt_Loop_'+side,(s*.223,1.136,-.116),(.023,.067,.007),'leather','Chest',group='Equipment')
        sph('Belt_Loop_Stud_'+side,(s*.226,1.157,-.124),(.0044,.0044,.002),'silver','Chest','Equipment',sub=1)

    # 2) Helmet shell mechanical fasteners and leather chinstrap hardware.
    for s,side in [(-1,'L'),(1,'R')]:
        sph('Helmet_Rear_Rivet_'+side,(s*.119,1.829,.086),(.005,.005,.004),'steel','Head',sub=1)
        sph('Helmet_Vent_Washer_'+side,(s*.140,1.820,.023),(.009,.009,.003),'dark','Head',sub=1)
        sph('Chinstrap_Buckle_'+side,(s*.119,1.662,-.013),(.012,.009,.006),'steel','Head',sub=1)
        cyl('Chinstrap_Buckle_Pin_'+side,(s*.121,1.660,-.020),(s*.121,1.660,-.005),.002,'silver','Head')
    # 3) Small period field-equipment detailing, entirely unmarked.
    box('Field_Dressing_Pouch',( .281,1.030,-.045),(.122,.103,.053),'canvas','Hips',group='Equipment',rpy=[0,6,8])
    box('Field_Dressing_Pouch_Flap',( .280,1.073,-.077),(.124,.027,.018),'canvas','Hips',group='Equipment',rpy=[0,5,8])
    for x in (.247,.313):
        strip('Field_Dressing_Strap_'+str(x),[(x,1.082,-.085),(x,1.035,-.089),(x,1.005,-.076)],.007,'leather','Hips','Equipment')
        sph('Field_Dressing_Snap_'+str(x),(x,1.052,-.096),(.004,.004,.003),'silver','Hips','Equipment',sub=1)
    # Additional canister closures, flat metal fixtures and carrying clips.
    for y in [1.02,1.168]:
        box('Gas_Canister_Strap_'+str(y),(.308,y,.204),(.071,.023,.012),'dark','Hips','Equipment',rpy=[0,0,-4])
        sph('Gas_Canister_Clip_'+str(y),(.309,y,.213),(.009,.006,.004),'steel','Hips','Equipment')
    cyl('Canteen_Cup_Latch',(-.159,1.007,.192),(-.164,1.038,.192),.006,'silver','Hips','Equipment')
    # Cartridge pouch pull tabs and closure studs (two independent belt groups).
    for s,side in [(-1,'L'),(1,'R')]:
        for i in range(3):
            x=s*(.077+.056*i);y=1.137+(0.007 if i==2 else 0)
            box(f'Ammo_Pull_Tab_{side}_{i}',(x,y-.001,-.207),(.016,.036,.007),'leather','Chest','Equipment')
            sph(f'Ammo_Pull_Stud_{side}_{i}',(x,y-.021,-.215),(.004,.004,.002),'silver','Chest','Equipment',sub=1)
    # 4) Rifle receiver screws, small sling swivel loops; ALL rigidly skinned to Weapon.
    # These lie in the rifle's slung bind-world coordinate frame.
    origin=np.array([-.215,1.00,.255]); u=np.array([.356,.933,0]);u=u/np.linalg.norm(u)
    w=np.array([u[1],-u[0],0]);w=w/np.linalg.norm(w)
    def rp(q,wid=0.,z=0.):return origin+u*q+w*wid+np.array([0,0,z])
    for i,q in enumerate([.46,.69,.76]):
        sph('Receiver_Stock_Rivet_'+str(i),rp(q,.020,.047),(.0045,.0045,.002),'silver','Weapon','Rifle')
    for i,q in enumerate([.16,.90]):
        cyl('Sling_Swivel_Pin_'+str(i),rp(q,-.041,-.048),rp(q,-.041,.048),.004,'steel','Weapon','Rifle',sections=12)
        strip('Sling_Swivel_Eyelet_'+str(i),[rp(q,-.052,-.040),rp(q,-.065,0),rp(q,-.052,.040)],.0026,'dark','Weapon','Rifle')
    # A tiny proof of barrel band detail with metal rods (not a functioning weapon).
    cyl('Rifle_Stock_Band_Lock',rp(.812,.035,.020),rp(.822,.035,.020),.004,'silver','Weapon','Rifle')


def _append(g,raw,arr,component,kind,with_bounds=False):
    arr=np.ascontiguousarray(arr)
    while len(raw)%4:raw.append(0)
    off=len(raw);raw.extend(arr.tobytes());bi=len(g['bufferViews'])
    target=34963 if kind=='SCALAR' and component==5125 else 34962
    g['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':arr.nbytes,'target':target})
    a={'bufferView':bi,'componentType':component,'count':len(arr),'type':kind}
    if with_bounds:
        a['min']=arr.min(axis=0).tolist();a['max']=arr.max(axis=0).tolist()
    g['accessors'].append(a)
    return len(g['accessors'])-1


def apply_details(g,raw):
    setup()
    groups=defaultdict(list)
    for name,group,mat,bone,mesh in PARTS:
        groups[(group,mat)].append((name,bone,mesh))
    meshes=defaultdict(list)
    for (group,mat),blocks in groups.items():
        verts=[];normals=[];uvs=[];js=[];ws=[];faces=[];offs=0
        for name,bone,m in blocks:
            v=np.asarray(m.vertices,np.float32)
            f=np.asarray(m.faces,np.uint32)
            norm=np.asarray(m.vertex_normals,np.float32)
            uv=np.column_stack([v[:,0]*4.2+v[:,2]*1.6,v[:,1]*4.2+v[:,2]*1.3]).astype('<f4')
            j=np.zeros((len(v),4),np.uint16);j[:,0]=bone
            weight=np.zeros((len(v),4),np.float32);weight[:,0]=1.
            verts.append(v);normals.append(norm);uvs.append(uv);js.append(j);ws.append(weight)
            faces.append(f+offs);offs+=len(v)
        v=np.concatenate(verts);n=np.concatenate(normals);uv=np.concatenate(uvs)
        j=np.concatenate(js);w=np.concatenate(ws);f=np.concatenate(faces)
        attr={'POSITION':_append(g,raw,v.astype('<f4'),5126,'VEC3',True),
              'NORMAL':_append(g,raw,n.astype('<f4'),5126,'VEC3'),
              'TEXCOORD_0':_append(g,raw,uv.astype('<f4'),5126,'VEC2'),
              'JOINTS_0':_append(g,raw,j.astype('<u2'),5123,'VEC4'),
              'WEIGHTS_0':_append(g,raw,w.astype('<f4'),5126,'VEC4')}
        prim={'attributes':attr,'indices':_append(g,raw,f.reshape(-1).astype('<u4'),5125,'SCALAR'),
              'material':MAT[mat], 'mode':4}
        meshes[group].append(prim)
    extra_meta=[]
    for group,prim in meshes.items():
        if group=='Rifle':
            m=next(m for m in g['meshes'] if m['name']=='Kar98k_Slung')
            m['primitives'].extend(prim)
        else:
            mid=len(g['meshes'])
            g['meshes'].append({'name': 'Uniform_Refined_Stitching_v4' if group=='Uniform' else 'Field_Equipment_Refinements_v4',
                                'primitives':prim,
                                'extras': {'detail_layer':'v4','source':'original parametric geometry'}})
            ni=len(g['nodes'])
            g['nodes'].append({'name': ('Refined_Uniform_SkinnedMesh' if group=='Uniform' else 'Refined_Equipment_SkinnedMesh'),
                              'mesh':mid,'skin':0})
            g['nodes'][0].setdefault('children',[]).append(ni)
        extra_meta.append({'group':group,'primitives':len(prim)})
    return {'detail_pieces':len(PARTS),'detail_vertices':sum(len(m.vertices) for _,_,_,_,m in PARTS),
            'detail_triangles':sum(len(m.faces) for _,_,_,_,m in PARTS),
            'detail_meshes':extra_meta}
