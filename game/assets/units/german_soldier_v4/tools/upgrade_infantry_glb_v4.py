#!/usr/bin/env python3
"""WWII infantry GLB rig v4: corrected contra-lateral gait, forward run and one-knee cover pose.

Usage: python upgrade_infantry_glb_v3.py <rig_v2.glb> <rig_v3.glb>
Uses numpy and scipy, leaves original meshes, UVs, skin, and textures intact.
Single 19-bone skeleton; rifle remains 100% weighted to Weapon bone.
Procedural prototype animations: all source keys in local glTF transforms.
"""
import json, os, struct, sys, math
import numpy as np
from scipy.spatial.transform import Rotation as R
from upgrade_infantry_glb import load_glb, read_accessor, add_accessor
from detail_geometry_v4 import apply_details

V3_NAMES = ['idle_loop','move_loop','run_loop', 'fire', 'fire_ready',
            'aim_idle_loop', 'stow_weapon', 'lie_down', 'prone_idle_loop',
            'fire_prone', 'rise_from_prone', 'hunker_down', 'hunkered_idle_loop',
            'fire_hunkered', 'rise_from_hunkered', 'death', 'death_armed']
ORIG_RIFLE_BUTT=np.array([-.215,1.00,.255],dtype=float)
ORIG_RIFLE_AXIS=np.array([.356,.933,0.],dtype=float)
ORIG_RIFLE_AXIS/=np.linalg.norm(ORIG_RIFLE_AXIS)
REST_B_LOCAL=np.array([-.215, -.37, .255])
REST_GUN_LOCAL=(REST_B_LOCAL, ORIG_RIFLE_AXIS)
SIDE_GUN_LOCAL=(np.array([.485,-.28,.35]), np.array([.22,.955,-.20]))
SIDE_MID_LOCAL=(np.array([.53,-.14,-.05]),np.array([.17,.65,-.74]))
SIDE_FRONT_LOCAL=(np.array([.435,.02,-.15]),np.array([-.08,.18,-.98]))
STAND_AIM_LOCAL=(np.array([.285,.06,.17]),np.array([-.30,-.025,-.953]))
BONE_NAMES=['Root','Hips','Spine','Chest','Neck','Head','UpperArm_L','Forearm_L','Hand_L',
            'UpperArm_R','Forearm_R','Hand_R','Thigh_L','Shin_L','Foot_L','Thigh_R','Shin_R','Foot_R','Weapon']
I=np.eye(3)

def ease(x):
    x=float(np.clip(x,0.,1.));return x*x*(3.-2.*x)

def lerp(a,b,t):return (1.-t)*np.asarray(a)+t*np.asarray(b)

def rot_x(d):return R.from_euler('x',d,degrees=True)

def rot_y(d):return R.from_euler('y',d,degrees=True)

def rot_z(d):return R.from_euler('z',d,degrees=True)

def between(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    z=float(np.dot(a,b));c=np.cross(a,b)
    if z < -0.999999:
        q=np.cross(a,[1,0,0]);
        if np.linalg.norm(q)<1.e-5:q=np.cross(a,[0,1,0])
        return R.from_rotvec(q/np.linalg.norm(q)*np.pi)
    v=np.r_[c, 1.+z];v/=np.linalg.norm(v)
    return R.from_quat(v)

def normalize(u):return np.asarray(u,float)/(np.linalg.norm(u)+1.e-12)

def arc(a,b,t):
    a,b=normalize(a),normalize(b)
    return between(a,b).as_rotvec(),normalize(a) if t==0 else between(a,b).apply(a) if t==1 else R.from_rotvec(between(a,b).as_rotvec()*float(t)).apply(a)

def segment_gun(u, keys):
    if u<=keys[0][0]:return (np.array(keys[0][1]),normalize(keys[0][2]))
    if u>=keys[-1][0]:return (np.array(keys[-1][1]),normalize(keys[-1][2]))
    for (a,pa,ua),(b,pb,ub) in zip(keys[:-1],keys[1:]):
        if a<=u<=b:
            f=ease((u-a)/(b-a))
            return lerp(pa,pb,f),R.from_rotvec(between(ua,ub).as_rotvec()*f).apply(normalize(ua))
    raise RuntimeError('invalid gun path')

DRAW_KEYS=[
 (0.00,*REST_GUN_LOCAL),
 (0.14, np.array([-.07,-.32,.34]),np.array([.35,.93,.04])),
 (0.37,*SIDE_GUN_LOCAL),
 (0.61,*SIDE_MID_LOCAL),
 (0.81,*SIDE_FRONT_LOCAL),
 (1.00,*STAND_AIM_LOCAL)
]

def basic_pose():return {'rotation':{n:R.identity() for n in BONE_NAMES},'translation':{'Root':np.zeros(3)}}

def posture_pose(kind, ratio=1.):
    r=ease(ratio)
    p=basic_pose(); x=p['rotation'];t=p['translation']
    if kind=='prone':
        t['Root']=np.array([0.,-.663*r,0.])
        angles={'Hips':-83,'Spine':4,'Chest':7,'Neck':12,'Head':58,
                'Thigh_L':-6,'Shin_L':10,'Foot_L':72,
                'Thigh_R':-9,'Shin_R':6,'Foot_R':77}
    elif kind=='hunkered':
        # Half kneel / combat cover: LEFT foot is planted ahead, RIGHT knee
        # rests near ground behind the hips.  Forward is local -Z.
        # Angles are local joint Euler X offsets (deg), not absolute world pitch.
        # The right shin trails back to avoid the old "both knees together" squat.
        t['Root']=np.array([0.,-.438*r,.018*r])
        angles={'Hips':-4,'Spine':-8,'Chest':-6,'Neck':7,'Head':8,
                'Thigh_L':94,'Shin_L':-90,'Foot_L':0,
                'Thigh_R':-25,'Shin_R':-65,'Foot_R':84}
    else: return p
    for bn,angle in angles.items():x[bn]=rot_x(angle*r)
    # Open the planted leg slightly and trail the kneeling leg behind.
    if kind=='hunkered':
        x['Hips']=rot_z(-10*r)*x['Hips']
        x['Spine']=rot_z(9*r)*x['Spine']
        x['Thigh_L']=rot_y(-8*r)*x['Thigh_L'];x['Thigh_R']=rot_y(6*r)*x['Thigh_R']
    return p

class Rig:
    def __init__(self,g):
        self.nodes=g['nodes'];self.skin=g['skins'][0]
        self.names={n.get('name'):i for i,n in enumerate(self.nodes)}
        self.parents={c:i for i,n in enumerate(self.nodes) for c in n.get('children',[])}
        assert len(self.skin['joints'])==19 and len(g['skins'])==1
        assert list(self.names[n] for n in BONE_NAMES)==self.skin['joints']
        self.base_t={n:np.array(self.nodes[self.names[n]].get('translation',[0,0,0]),float) for n in BONE_NAMES}
        self.base_r={n:R.from_quat(self.nodes[self.names[n]].get('rotation',[0,0,0,1])) for n in BONE_NAMES}
        self.ik_error=0.
    def fk(self,pose):
        world={}; byindex={}
        for bn in BONE_NAMES:
            ni=self.names[bn]
            pn=self.parents.get(ni)
            loc=self.base_t[bn]+pose['translation'].get(bn,np.zeros(3)) if bn!='Weapon' else pose['translation'].get(bn,self.base_t[bn])
            # Weapon translation is an absolute local override, other bones are offsets from rest.
            rr=pose['rotation'].get(bn,R.identity())
            if pn in byindex:
                PP,PR=byindex[pn]; result=(PP+PR.apply(loc),PR*rr)
            else:result=(loc,rr)
            world[bn]=result;byindex[ni]=result
        return world
    def gun_world(self,pose,gun_local):
        chestP,chestR=self.fk(pose)['Chest']
        B,U=gun_local
        return chestP+chestR.apply(B),normalize(chestR.apply(U))
    def gun_local_from_world(self,pose,B,U):
        cp,cr=self.fk(pose)['Chest']
        return cr.inv().apply(np.asarray(B)-cp), normalize(cr.inv().apply(U))
    def gun_drive(self,pose,gun_local,recoil=0.,muzzle_up=0.,hand_alpha_r=1.,hand_alpha_l=1.,grip_r=.495):
        B,U=self.gun_world(pose,gun_local)
        # Recoil goes backwards along the barrel; muzzle pitch is modest and quickly settles.
        if muzzle_up:
            world_up=np.array([0,1.,0]); proj=world_up-np.dot(world_up,U)*U
            if np.linalg.norm(proj)>1.e-4:U=normalize(U*math.cos(math.radians(muzzle_up))+normalize(proj)*math.sin(math.radians(muzzle_up)))
        B=B-U*recoil
        self.gun_drive_world(pose,B,U,hand_alpha_r,hand_alpha_l,grip_r)
    def gun_drive_world(self,pose,B,U,ar=1.,al=1.,grip_r=.495):
        # Transform source rifle stock/receiver with one rigid Weapon bone.
        Wbind=np.array([0.,1.62,.27]);
        gunR=between(ORIG_RIFLE_AXIS,U)
        gunT=B-gunR.apply(ORIG_RIFLE_BUTT)+gunR.apply(Wbind)
        cp,cr=self.fk(pose)['Chest']
        pose['rotation']['Weapon']=cr.inv()*gunR
        pose['translation']['Weapon']=cr.inv().apply(gunT-cp)
        self.aim_arm(pose,'R',B,U,ar,grip_r)
        self.aim_arm(pose,'L',B,U,al,.55)
    def aim_arm(self,pose,side,B,U,alpha,grip):
        if alpha<1.e-5:return
        # A contact point near the action and a support point on the forward woodwork.
        # Wrist targets are behind finger contact by ~0.05 m to account for mitten/hand length.
        if side=='R':
            target=B+U*grip+np.array([.030,-.053,.040])
            pole=np.array([.65,-.68,.18])
        else:
            target=B+U*grip+np.array([-.022,-.072,.11])
            pole=np.array([-.78,-.64,.16])
        up='UpperArm_'+side;fore='Forearm_'+side;hand='Hand_'+side
        state=self.fk(pose)
        S,PR=state[up]
        E_rest=self.base_t[fore];H_rest=self.base_t[hand]
        L1=float(np.linalg.norm(E_rest));L2=float(np.linalg.norm(H_rest))
        dh=target-S;dist=np.linalg.norm(dh)
        if dist<.0001:return
        if dist>L1+L2-.006:
            clamped=S+dh/dist*(L1+L2-.006)
            self.ik_error=max(self.ik_error,float(np.linalg.norm(target-clamped)))
            target=clamped;dh=target-S;dist=np.linalg.norm(dh)
        d=dh/dist
        cosv=np.clip((L1**2+dist**2-L2**2)/(2.*L1*dist),-1,1)
        pv=pole-np.dot(pole,d)*d
        if np.linalg.norm(pv)<.00001:pv=np.cross(d,[0,1,0])
        pv=normalize(pv)
        E=S+L1*(cosv*d+math.sqrt(max(0.,1.-cosv*cosv))*pv)
        # Rotate upper sleeve rest vector toward the desired elbow, then forearm toward wrist.
        upper_world=between(PR.apply(E_rest), E-S)*PR
        upper_local=PR.inv()*upper_world
        lower_world=between(upper_world.apply(H_rest),target-E)*upper_world
        lower_local=upper_world.inv()*lower_world
        # Scale animation towards an IK contact pose, to avoid snapping arms on pickup.
        pose['rotation'][up]=R.from_rotvec(upper_local.as_rotvec()*ease(alpha))
        pose['rotation'][fore]=R.from_rotvec(lower_local.as_rotvec()*ease(alpha))
        # Keep palms roughly facing the fore-end / action without rotating the whole wrist 180.
        pose['rotation'][hand]=rot_x(-15*ease(alpha))


def start_rifle_local(prone_pose, rig, kind):
    if kind=='prone':
        chestP,_=rig.fk(prone_pose)['Chest']
        # Low horizontal shot, stock alongside the right shoulder; muzzle points ahead.
        B=np.array([.22,max(.29,chestP[1]+.012),chestP[2]-.07])
        U=normalize([-.23,.035,-.973])
        return rig.gun_local_from_world(prone_pose,B,U)
    return STAND_AIM_LOCAL


def sample_pose(rig,kind,u):
    """Return a complete pose for a clip's normalized timeline u in [0,1]."""
    u=float(np.clip(u,0.,1.))
    if kind=='idle_loop':
        p=basic_pose(); ph=2*np.pi*u
        p['rotation']['Chest']=rot_x(.7*math.sin(ph))
        p['rotation']['Spine']=rot_x(.35*math.sin(ph))
        p['rotation']['Head']=rot_y(.4*math.sin(ph))
        p['rotation']['UpperArm_L']=rot_x(.65*math.sin(ph+.4))
        p['rotation']['UpperArm_R']=rot_x(-.65*math.sin(ph+.4))
        return p
    if kind in ('move_loop','run_loop'):
        # In-place locomotion facing local -Z.  Legs swing out of phase, and
        # shoulders/arms are CONTRALATERAL to their corresponding thighs.
        p=basic_pose(); ph=2*np.pi*u; running=kind=='run_loop'
        thigh_swing=43 if running else 29
        arm_swing=34 if running else 19
        # Two small vertical pulses per stride, without baked horizontal root motion.
        p['translation']['Root']=np.array([0.,(.020 if running else .006)*(1-math.cos(2*ph)),0.])
        p['rotation']['Hips']=rot_y((5.5 if running else 2.5)*math.sin(2*ph))
        # Negative local X is forward lean for a model whose forward is -Z.
        p['rotation']['Spine']=rot_x(-12.0 if running else -2.5)
        p['rotation']['Chest']=rot_y(-(4.5 if running else 2.5)*math.sin(ph))*rot_x(-2.0 if running else 0)
        p['rotation']['Head']=rot_x(5.0 if running else 1.0)
        for s,side in [(-1,'L'),(1,'R')]:
            # Left foot forward when sin(phi)>0. The right foot is trailing.
            v=-s*math.sin(ph)
            thigh_angle=thigh_swing*v
            # Human knee hinges fold backward.  Stronger flex on the recovering
            # rear leg; slight flex for the lifting forward foot.
            if running:
                knee_angle=-(12+24*max(v,0)+58*max(-v,0))
            else:
                knee_angle=-(4+9*max(v,0)+29*max(-v,0))
            p['rotation']['Thigh_'+side]=rot_x(thigh_angle)
            p['rotation']['Shin_'+side]=rot_x(knee_angle)
            # Boots stay approximately level during the grounded phase.
            foot_pitch=np.clip(-thigh_angle-knee_angle,-42,42)
            p['rotation']['Foot_'+side]=rot_x(foot_pitch)
            # EXACT opposite phase relative to same-side leg swing.
            arm_angle=-arm_swing*v
            p['rotation']['UpperArm_'+side]=rot_x(arm_angle)
            p['rotation']['Forearm_'+side]=rot_x(-52 if running else -10)
            p['rotation']['Hand_'+side]=rot_x(9 if running else 2)
        return p
    if kind in ('aim_idle_loop','fire_ready','fire'):
        p=basic_pose()
        if kind=='fire':
            # 1.8 s total: fetch around right shoulder, shoulder up, deliberate shot,
            # then remain shouldered so a second fire doesn't resling the rifle.
            draw=ease(min(u/.59,1.))
            loc=segment_gun(draw,DRAW_KEYS)
            recoil=(.048*math.exp(-((u-.745)/.028)**2))
            muzzle=5.0*math.exp(-((u-.745)/.047)**2)
            ar=ease((u-.055)/.23)
            al=ease((draw-.89)/.11)
            # Eyes align over the receiver near firing.
            p['rotation']['Head']=rot_x(-1.8*ease((u-.49)/.10))
            p['rotation']['Chest']=rot_x(-1.1*ease((u-.49)/.10))
        elif kind=='fire_ready':
            loc=STAND_AIM_LOCAL;recoil=.05*math.exp(-((u-.38)/.07)**2)
            muzzle=5*math.exp(-((u-.38)/.095)**2)
            ar=al=1.
            p['rotation']['Head']=rot_x(-1.8)
            p['rotation']['Chest']=rot_x(-1.1)
        else:
            loc=STAND_AIM_LOCAL;recoil=0.;muzzle=0.; ar=al=1.
            breath=math.sin(2*np.pi*u)
            p['rotation']['Chest']=rot_x(-1.1+.25*breath)
            p['rotation']['Head']=rot_x(-1.8-.2*breath)
        rig.gun_drive(p,loc,recoil,muzzle,ar,al,grip_r=.23+.265*ease((draw-.34)/.66) if kind=='fire' else .495)
        return p
    if kind=='stow_weapon':
        p=basic_pose(); draw=1.-ease(u)
        p['rotation']['Chest']=rot_x(-1.1*draw)
        p['rotation']['Head']=rot_x(-1.8*draw)
        loc=segment_gun(draw,DRAW_KEYS)
        rig.gun_drive(p,loc,hand_alpha_r=ease(min(draw/.45,1)),hand_alpha_l=ease((draw-.89)/.11),grip_r=.23+.265*ease((draw-.34)/.66))
        return p
    if kind in ('lie_down','rise_from_prone','prone_idle_loop','fire_prone'):
        end=posture_pose('prone',1.)
        target=start_rifle_local(end,rig,'prone')
        if kind in ('lie_down','rise_from_prone'):
            t=u if kind=='lie_down' else 1.-u
            # Lift the rifle clear of the torso BEFORE pitching down to the ground.
            # Once shouldered, keep its direction horizontal in WORLD space while
            # the chest rotates around the hips; this prevents the barrel going
            # through the ground midway through the prone transition.
            draw=ease(min(t/.52,1.))
            pitch=ease((t-.50)/.50)
            pose=posture_pose('prone',pitch)
            if t<=.52:
                gunloc=segment_gun(draw,DRAW_KEYS)
                rig.gun_drive(pose,gunloc,
                              hand_alpha_r=ease((draw-.075)/.30),
                              hand_alpha_l=ease((draw-.89)/.11),
                              grip_r=.23+.265*ease((draw-.34)/.66))
            else:
                standB,standU=rig.gun_world(posture_pose('prone',0.),STAND_AIM_LOCAL)
                endB,endU=rig.gun_world(end,target)
                B=lerp(standB,endB,pitch)
                U=R.from_rotvec(between(standU,endU).as_rotvec()*pitch).apply(standU)
                rig.gun_drive_world(pose,B,U)
            return pose
        else:
            pose=posture_pose('prone',1.)
            phase=2*np.pi*u
            if kind=='prone_idle_loop':
                pose['rotation']['Spine']=rot_x(4+.2*math.sin(phase))
                recoil=0.;muzzle=0.
            else:
                recoil=.043*math.exp(-((u-.36)/.085)**2)
                muzzle=3.8*math.exp(-((u-.36)/.09)**2)
                pose['rotation']['Head']=rot_x(58-1.0*math.exp(-((u-.36)/.09)**2))
            rig.gun_drive(pose,target,recoil,muzzle)
            return pose
    if kind in ('hunker_down','rise_from_hunkered','hunkered_idle_loop','fire_hunkered'):
        end=posture_pose('hunkered',1.)
        # Keep muzzle approximately level in world space despite forward torso
        # pitch while kneeling; a chest-local upright rifle would fire at ground.
        base_b,_=rig.gun_world(end,STAND_AIM_LOCAL)
        target=rig.gun_local_from_world(end,base_b,normalize([-.30,.025,-.954]))
        if kind in ('hunker_down','rise_from_hunkered'):
            t=ease(u if kind=='hunker_down' else 1.-u)
            pose=posture_pose('hunkered',t)
            rifle_keys=DRAW_KEYS[:-1]+[(1.,*target)]
            loc=segment_gun(t,rifle_keys)
            rig.gun_drive(pose,loc,hand_alpha_r=ease((t-.08)/.34),hand_alpha_l=ease((t-.89)/.11),grip_r=.23+.265*ease((t-.34)/.66))
            return pose
        pose=posture_pose('hunkered',1.)
        if kind=='hunkered_idle_loop':
            pose['rotation']['Chest']=rot_x(-6+.25*math.sin(2*np.pi*u))
            recoil=0.;muzzle=0.
        else:
            recoil=.046*math.exp(-((u-.37)/.085)**2)
            muzzle=4.5*math.exp(-((u-.37)/.09)**2)
            pose['rotation']['Head']=rot_x(8-1.5*math.exp(-((u-.37)/.10)**2))
        rig.gun_drive(pose,target,recoil,muzzle)
        return pose
    if kind in ('death','death_armed'):
        p=basic_pose();f=ease(u)
        p['rotation']['Root']=rot_x(88*f)
        p['translation']['Root']=np.array([0.,.04*f,0.])
        p['rotation']['Hips']=rot_x(8*math.sin(np.pi*f))
        for s,side in ((-1,'L'),(1,'R')):
            p['rotation']['Shin_'+side]=rot_x((8 if s<0 else 15)*f)
            p['rotation']['UpperArm_'+side]=rot_x(-60*f)
            p['rotation']['Forearm_'+side]=rot_x(-15*f)
        p['rotation']['Head']=rot_x(-10*math.sin(np.pi*f))
        if kind=='death_armed':
            # Remain carrying the rifle rather than abruptly returning it to back.
            loc=(lerp(STAND_AIM_LOCAL[0],[.12,-.2,.28],f),normalize(lerp(STAND_AIM_LOCAL[1],[.27,.9,.05],f)))
            rig.gun_drive(p,loc,hand_alpha_r=1.-.8*f,hand_alpha_l=1.-.9*f)
        return p
    raise KeyError(kind)

DURATIONS={
 'idle_loop':3.2,'move_loop':1.2,'run_loop':.78,
 'fire':1.82,'fire_ready':.45,'aim_idle_loop':2.4,'stow_weapon':1.05,
 'lie_down':2.05,'prone_idle_loop':2.1,'fire_prone':.62,'rise_from_prone':1.85,
 'hunker_down':.95,'hunkered_idle_loop':2.0,'fire_hunkered':.58,
 'rise_from_hunkered':.9,'death':1.75,'death_armed':1.75,
}
FPS={'fire':36,'fire_ready':32,'stow_weapon':32, 'lie_down':32,'rise_from_prone':32,
     'hunker_down':32,'rise_from_hunkered':32,'fire_prone':32,'fire_hunkered':32}

def add_animation(g,raw,rig,name):
    duration=DURATIONS[name]; fps=FPS.get(name,20)
    count=int(round(duration*fps))+1
    u=np.linspace(0,1,count);times=np.linspace(0,duration,count,dtype=np.float32)
    tin=add_accessor(g,raw,times,typename='SCALAR',bounds=True)
    # Bake all 19 bone rotations so switching clips never inherits previous state.
    sampled=[sample_pose(rig,name,s) for s in u]
    anim={'name':name,'channels':[],'samplers':[],
          'extras':{'cycle':name.endswith('_loop'),'duration_seconds':duration}}
    for bn in BONE_NAMES:
        vals=np.array([s['rotation'][bn].as_quat() for s in sampled],dtype=np.float32)
        for k in range(1,len(vals)):
            if np.dot(vals[k],vals[k-1])<0:vals[k]*=-1
        n=add_accessor(g,raw,vals,typename='VEC4')
        si=len(anim['samplers'])
        anim['samplers'].append({'input':tin,'output':n,'interpolation':'LINEAR'})
        anim['channels'].append({'sampler':si,'target':{'node':rig.names[bn],'path':'rotation'}})
    for bn in ['Root','Weapon']:
        default=rig.base_t[bn] if bn=='Weapon' else np.zeros(3)
        vals=np.asarray([s['translation'].get(bn,default) for s in sampled],np.float32)
        ai=add_accessor(g,raw,vals,typename='VEC3')
        si=len(anim['samplers'])
        anim['samplers'].append({'input':tin,'output':ai,'interpolation':'LINEAR'})
        anim['channels'].append({'sampler':si,'target':{'node':rig.names[bn],'path':'translation'}})
    g['animations'].append(anim)
    return {'name':name,'duration_s':duration,'samples':count,'tracks':len(anim['channels'])}

def write_glb(g,raw,path):
    while len(raw)%4:raw.append(0)
    g['buffers'][0]['byteLength']=len(raw)
    data=json.dumps(g,separators=(',',':'),ensure_ascii=False).encode('utf8')
    data+=b' ' * (-len(data)%4)
    total=12+8+len(data)+8+len(raw)
    with open(path,'wb') as f:
        f.write(struct.pack('<4sII',b'glTF',2,total))
        f.write(struct.pack('<I4s',len(data),b'JSON'));f.write(data)
        f.write(struct.pack('<I4s',len(raw),b'BIN\0'));f.write(raw)

def modify(input_path,output_path):
    g,raw=load_glb(input_path)
    rig=Rig(g)
    assert [a['name'] for a in g['animations']]==['idle_loop','move_loop','fire','death']
    g['animations']=[]
    detail_info=apply_details(g,raw)
    info=[add_animation(g,raw,rig,kind) for kind in V3_NAMES]
    g['nodes'][0].setdefault('extras',{}).update({
        'rig_version':4,'actual_bones':len(rig.skin['joints']),
        'weapon_bone':'Weapon','weapon_vertex_influences':1,'detail_pieces_added':detail_info['detail_pieces'],
        'weapons_rigid_single_bone':True,'max_weights_per_vertex':4,
        'animations':V3_NAMES,'animation_notes':'procedural prototype; contra-lateral walking/running, forward -Z run lean, left planted/right knee kneeling cover, rigid rifle arcs'
    })
    g['asset']['generator']='WWII Infantry Rig Upgrade 4.0 — corrected locomotion and asymmetric kneel'
    write_glb(g,raw,output_path)
    summary={'file':os.path.basename(output_path),'size_bytes':os.path.getsize(output_path),
             'bones':len(rig.skin['joints']),'skins':len(g['skins']),
             'weapon_hand_reach_error_max_m':round(rig.ik_error,4),'clips':info,'new_details':detail_info}
    return summary

if __name__=='__main__':
    source=sys.argv[1] if len(sys.argv)>1 else '/mnt/data/wwii_german_infantry_rig_v2.glb'
    target=sys.argv[2] if len(sys.argv)>2 else '/mnt/data/wwii_german_infantry_rig_v4.glb'
    summary=modify(source,target)
    print(json.dumps(summary,indent=2))
    with open(os.path.splitext(target)[0]+'_manifest.json','w') as f:json.dump(summary,f,indent=2)
