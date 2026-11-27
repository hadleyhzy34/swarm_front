#!/usr/bin/env python3
"""Convert original WWII infantry GLB into single-skeleton Godot-ready rig.

Requirements: Python 3 + numpy. Keeps existing geometry, UVs, textures, and materials.
Outputs one 19-joint skin with a rigid 'Weapon' bone and four animation clips.
Run: python upgrade_infantry_glb.py INPUT.glb OUTPUT.glb
"""
import json, math, os, struct, sys
import numpy as np

TYPES = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
COMPONENTS = {5121: np.dtype('<u1'), 5123: np.dtype('<u2'),
              5125: np.dtype('<u4'), 5126: np.dtype('<f4')}


def load_glb(path):
    data = open(path,'rb').read()
    magic, version, total = struct.unpack_from('<4sII',data)
    assert magic == b'glTF' and version == 2 and total == len(data)
    cursor = 12
    chunks = []
    while cursor < len(data):
        length, kind = struct.unpack_from('<I4s',data,cursor)
        chunks.append((kind, data[cursor+8:cursor+8+length]))
        cursor += 8+length
    assert [x[0] for x in chunks] == [b'JSON',b'BIN\0']
    return json.loads(chunks[0][1]),bytearray(chunks[1][1])


def read_accessor(g, raw, accid):
    a = g['accessors'][accid]
    v = g['bufferViews'][a['bufferView']]
    assert 'sparse' not in a and 'byteStride' not in v
    count=a['count']; n=TYPES[a['type']]; dt=COMPONENTS[a['componentType']]
    start=v.get('byteOffset',0)+a.get('byteOffset',0)
    return np.frombuffer(raw,dtype=dt,count=count*n,offset=start).reshape(count,n)


def add_accessor(g, raw, value, *, typename, bounds=False):
    a=np.ascontiguousarray(value, dtype='<f4')
    while len(raw)%4:raw.append(0)
    offset=len(raw)
    raw.extend(a.tobytes())
    bv=len(g['bufferViews'])
    g['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':a.nbytes})
    ac={'bufferView':bv, 'componentType':5126,'count':len(a),'type':typename}
    if bounds:ac['min']=[float(a.min())];ac['max']=[float(a.max())]
    g['accessors'].append(ac)
    return len(g['accessors'])-1


def quat(axis, theta):
    axis=np.asarray(axis,dtype=np.float64)
    axis/=np.linalg.norm(axis)
    return np.asarray([*(axis*np.sin(theta/2)),np.cos(theta/2)],dtype=np.float32)


def make_animation(g, raw, name, times, tracks):
    """tracks = {(bone_name, 'rotation'|'translation'): [sample, ...]}"""
    times=np.asarray(times,dtype=np.float32)
    assert np.all(np.diff(times)>0)
    tin=add_accessor(g,raw,times,typename='SCALAR',bounds=True)
    node_by_name={node.get('name'):i for i,node in enumerate(g['nodes'])}
    anim={'name':name,'channels':[],'samplers':[]}
    for (bone, kind), values in tracks.items():
        assert bone in node_by_name
        v=np.asarray(values,dtype=np.float32)
        assert len(v)==len(times) and v.shape[1]==(4 if kind=='rotation' else 3)
        if kind=='rotation':
            v=v/np.linalg.norm(v,axis=1,keepdims=True)
        output=add_accessor(g,raw,v,typename='VEC4' if kind=='rotation' else 'VEC3')
        sampid=len(anim['samplers'])
        anim['samplers'].append({'input':tin,'output':output,'interpolation':'LINEAR'})
        anim['channels'].append({'sampler':sampid,'target':{'node':node_by_name[bone],'path':kind}})
    g['animations'].append(anim)


def world_position(g, node_index):
    parents={child:i for i,node in enumerate(g['nodes']) for child in node.get('children',[])}
    pos=np.zeros(3,dtype=np.float64)
    i=node_index
    while True:
        n=g['nodes'][i]
        assert 'rotation' not in n and 'matrix' not in n and 'scale' not in n, 'requires translation-only bind hierarchy'
        pos+=n.get('translation',[0,0,0])
        if i not in parents:break
        i=parents[i]
    return pos


def modify(input_path, output_path):
    g,raw=load_glb(input_path)
    assert len(g['skins'])==1, 'Expected a single existing skin'
    skin=g['skins'][0]
    names={n.get('name'):i for i,n in enumerate(g['nodes'])}
    assert 'Chest' in names and 'Weapon' not in names
    assert len(skin['joints'])<64
    chest=names['Chest']
    assert chest in skin['joints']
    prev_bone=skin['joints'].index(chest)
    weapon_bone_joint_index=len(skin['joints'])
    assert weapon_bone_joint_index <64

    # A single animated skeleton bone for the rifle; its bind pivot is near the rifle centre.
    weapon_node_id=len(g['nodes'])
    g['nodes'].append({'name':'Weapon','translation':[0.0,0.25,0.27],
                       'extras':{'purpose':'rigid rifle attachment; all rifle vertices weighted 100% to this bone'}})
    g['nodes'][chest].setdefault('children',[]).append(weapon_node_id)
    skin['joints'].append(weapon_node_id)

    # Rebuild the inverse bind matrix accessor, retaining original 18 matrices unchanged.
    old_ibm=read_accessor(g,raw,skin['inverseBindMatrices']).copy()
    assert old_ibm.shape==(weapon_bone_joint_index,16)
    bone_world=world_position(g,weapon_node_id)
    inverse=np.eye(4,dtype=np.float32)
    inverse[:3,3]=-bone_world
    ibm=np.vstack([old_ibm,inverse.T.reshape(1,16)])
    skin['inverseBindMatrices']=add_accessor(g,raw,ibm,typename='MAT4')
    skin['name']='WWII_Infantry_SingleSkeleton_19Bones'

    # Assign ALL vertices of the original rifle's skinned mesh 100% to joint #18.
    gun=[m for m in g['meshes'] if m['name']=='Kar98k_Slung']
    assert len(gun)==1
    altered=0
    for prim in gun[0]['primitives']:
        ids=read_accessor(g,raw,prim['attributes']['JOINTS_0'])
        weights=read_accessor(g,raw,prim['attributes']['WEIGHTS_0'])
        assert ids.shape[1]==weights.shape[1]==4
        assert np.all(ids[:,0]==prev_bone) and np.all(ids[:,1:]==0)
        assert np.allclose(weights[:,0],1) and np.all(weights[:,1:]==0)
        ids[:,0]=weapon_bone_joint_index
        altered+=len(ids)
        del ids, weights
    assert altered>0

    # Exact source clip names requested. glTF stores keys; Godot's scene importer
    # may normalize/strip the suffix on looping animation names in its AnimationPlayer.
    original_names=[a['name'] for a in g['animations']]
    assert original_names==['Idle-loop','Walk-loop'], original_names
    g['animations'][0]['name']='idle_loop'
    g['animations'][1]['name']='move_loop'

    # Fire is non-looping: pull rifle from sling, briefly shoulder it, recoil, resling.
    fire_times=[0.0,0.16,0.30,0.37,0.50,0.76,1.00]
    # Key poses for gun relative to Chest. Rifle vertices remain rigidly attached
    # to Weapon bone at all times; no secondary skeleton/weighting.
    fire_gun_rot=[0,-1.24,-1.30,-1.20,-1.30,-0.60,0]
    fire_gun_trans=[
        [0.0,0.25,0.27],
        [0.0,0.12,-0.16],
        [0.0,0.12,-0.17],
        [0.0,0.135,-0.10],
        [0.0,0.12,-0.17],
        [0.0,0.19,0.06],
        [0.0,0.25,0.27]
    ]
    def poses_bone_x(degrees):return [quat([1,0,0],math.radians(x)) for x in degrees]
    fire_tracks={
        ('Weapon','rotation'):poses_bone_x([math.degrees(x) for x in fire_gun_rot]),
        ('Weapon','translation'):fire_gun_trans,
        ('UpperArm_R','rotation'):poses_bone_x([0,65,74,68,74,30,0]),
        ('Forearm_R','rotation'):poses_bone_x([0,-45,-58,-54,-58,-20,0]),
        ('UpperArm_L','rotation'):poses_bone_x([0,54,63,59,63,24,0]),
        ('Forearm_L','rotation'):poses_bone_x([0,-32,-44,-42,-44,-17,0]),
        ('Chest','rotation'):poses_bone_x([0,-4,-5,2,-3,0,0]),
        ('Head','rotation'):poses_bone_x([0,-1.5,-3,1,-2,0,0]),
    }
    make_animation(g,raw,'fire',fire_times,fire_tracks)

    # Death is non-looping: knees react and the root falls backward, then settles.
    death_times=[0.0,0.23,0.44,0.72,1.04,1.36,1.75]
    death_tracks={
        ('Root','rotation'):poses_bone_x([0,2,14,41,68,86,89]),
        ('Root','translation'):[[0,0,0],[0,0,0],[0,0,0],[0,0.015,0],
                                [0,0.025,0],[0,0.040,0],[0,0.040,0]],
        ('Hips','rotation'):poses_bone_x([0,7,14,11,4,0,0]),
        ('Shin_L','rotation'):poses_bone_x([0,13,39,30,11,4,4]),
        ('Shin_R','rotation'):poses_bone_x([0,8,28,34,12,7,7]),
        ('UpperArm_L','rotation'):poses_bone_x([0,20,-16,-45,-70,-55,-55]),
        ('UpperArm_R','rotation'):poses_bone_x([0,-28,-10,-49,-80,-70,-70]),
        ('Forearm_L','rotation'):poses_bone_x([0,-3,-22,-44,-24,-16,-16]),
        ('Forearm_R','rotation'):poses_bone_x([0,-11,-29,-31,-13,-15,-15]),
        ('Head','rotation'):poses_bone_x([0,-6,-12,-17,-12,-6,-6]),
    }
    make_animation(g,raw,'death',death_times,death_tracks)

    # Full per-bone rotation channels avoid stale poses when AnimationPlayer
    # switches from move/fire/death to an animation that originally omitted a bone.
    # Weapon translation is keyed to the bind pose except in the firing clip.
    for anim in g['animations']:
        existing={(c['target']['node'],c['target']['path']) for c in anim['channels']}
        time_acc=anim['samplers'][0]['input']
        count=len(read_accessor(g,raw,time_acc).copy())
        def ensure(node, path, default):
            if (node,path) in existing:return
            values=np.tile(np.asarray(default,dtype=np.float32),(count,1))
            output=add_accessor(g,raw,values,typename='VEC4' if path=='rotation' else 'VEC3')
            sid=len(anim['samplers'])
            anim['samplers'].append({'input':time_acc,'output':output,'interpolation':'LINEAR'})
            anim['channels'].append({'sampler':sid,'target':{'node':node,'path':path}})
            existing.add((node,path))
        for joint_node in skin['joints']:
            ensure(joint_node,'rotation',[0,0,0,1])
        ensure(weapon_node_id,'translation',g['nodes'][weapon_node_id]['translation'])
        ensure(names['Root'],'translation',[0,0,0])

    g['nodes'][0].setdefault('extras',{}).update({
        'rig_version':2,
        'max_supported_bones':64,
        'actual_bones':len(skin['joints']),
        'max_weights_per_vertex':4,
        'weapon_bone':'Weapon',
        'weapon_skin_joint_index':weapon_bone_joint_index,
        'animations':['idle_loop','move_loop','fire','death'],
    })
    g['asset']['generator']='WWII Infantry Rig Upgrade 2.0'

    # GLB pack: retain the original embedded PNGs and vertex attributes.
    while len(raw)%4:raw.append(0)
    g['buffers'][0]['byteLength']=len(raw)
    jb=json.dumps(g,separators=(',',':'),ensure_ascii=False).encode('utf8')
    jb+=b' '*((-len(jb))%4)
    total=12+8+len(jb)+8+len(raw)
    with open(output_path,'wb') as f:
        f.write(struct.pack('<4sII',b'glTF',2,total))
        f.write(struct.pack('<I4s',len(jb),b'JSON'))
        f.write(jb)
        f.write(struct.pack('<I4s',len(raw),b'BIN\0'))
        f.write(raw)
    print(f'Output: {output_path} ({os.path.getsize(output_path):,} bytes)')
    print(f'Rig: one skin, {len(skin["joints"])} bones (<=64); rigid Weapon joint #{weapon_bone_joint_index}, {altered} rifle vertices')
    print('Clips:', ', '.join(a['name'] for a in g['animations']))

if __name__=='__main__':
    base=sys.argv[1] if len(sys.argv)>1 else '/mnt/data/wwii_german_infantry_1943.glb'
    output=sys.argv[2] if len(sys.argv)>2 else '/mnt/data/wwii_german_infantry_rig_v2.glb'
    modify(base,output)
