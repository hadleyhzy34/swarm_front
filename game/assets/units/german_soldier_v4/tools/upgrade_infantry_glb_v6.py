#!/usr/bin/env python3
"""WWII infantry v6: correct run elbows, improve weapon contact, and add rifle-ready run.

Uses v5 GLB as input, preserves textures/geometry, 19-bone single skin and rigid rifle.
Regenerates all animation tracks for deterministic transition poses.
"""
import json, os, sys, math
import numpy as np
from scipy.spatial.transform import Rotation as R
import upgrade_infantry_glb_v4 as a
import upgrade_infantry_glb_v5 as b
from upgrade_infantry_glb import load_glb

ORIG_SAMPLE=a.sample_pose
U0=a.ORIG_RIFLE_AXIS
W0=np.array([U0[1],-U0[0],0.])
D0=np.array([0.,0.,1.])

def weapon_frame(U):
    rot=a.between(U0,U)
    return rot,rot.apply(W0),rot.apply(D0)

def grip_geometry(B,U,side,grip=.495):
    """Weapon-local contact centers and anatomical wrist offsets, measured in metres.

    Stock distance (0=butt, 1.105=muzzle). Right palm closes just below action.
    Left fingers land under the rear fore-end while wrist stays within left arm reach.
    Contact is based on actual rotated wood/receiver width, not world-axis guesses.
    """
    gunR,W,D=weapon_frame(U)
    if side=='R':
        wrist=B+U*(.455+grip-.495)+W*.085+D*.052
        contact=B+U*(.555+grip-.495)+W*.048-D*.025
    else:
        wrist=B+U*.602-W*.062-D*.085
        contact=B+U*.732-W*.027-D*.021
    return wrist,contact


def aim_arm_anchored(self,pose,side,B,U,alpha,grip):
    if alpha<1.e-5:return
    wrist,contact=grip_geometry(np.asarray(B),np.asarray(U),side,grip)
    up='UpperArm_'+side;fore='Forearm_'+side;hand='Hand_'+side
    state=self.fk(pose)
    S,PR=state[up]
    E_rest=self.base_t[fore]
    H_rest=self.base_t[hand]
    L1=float(np.linalg.norm(E_rest));L2=float(np.linalg.norm(H_rest))
    dh=wrist-S;dist=float(np.linalg.norm(dh))
    if dist>L1+L2-.003:
        cap=S+dh/dist*(L1+L2-.003)
        self.ik_error=max(self.ik_error,float(np.linalg.norm(wrist-cap)))
        wrist=cap;dh=wrist-S;dist=float(np.linalg.norm(dh))
    direction=dh/dist
    pole=np.array([-.75 if side=='L' else .75,-.52,.04])
    pole-=np.dot(pole,direction)*direction
    pole=a.normalize(pole)
    cosv=np.clip((L1*L1+dist*dist-L2*L2)/(2*L1*dist),-1,1)
    E=S+L1*(cosv*direction+math.sqrt(max(0.,1-cosv*cosv))*pole)
    upper_world=a.between(PR.apply(E_rest),E-S)*PR
    lower_world=a.between(upper_world.apply(H_rest),wrist-E)*upper_world
    f=a.ease(alpha)
    pose['rotation'][up]=R.from_rotvec((PR.inv()*upper_world).as_rotvec()*f)
    pose['rotation'][fore]=R.from_rotvec((upper_world.inv()*lower_world).as_rotvec()*f)
    # Unlike v5's fixed -15 degree wrist pitch, orient the skinned palm and
    # fingers so they reach the wood from the correct side of the stock.
    final=self.fk(pose)
    foreR=final[fore][1]
    finger_axis=a.normalize(contact-wrist)
    hand_world=a.between([0.,-1.,0.],finger_axis)
    local=foreR.inv()*hand_world
    pose['rotation'][hand]=R.from_rotvec(local.as_rotvec()*f)

# Move the shouldered butt behind the right shoulder; cross the barrel slightly
# toward the left support hand so it can reach the actual wooden fore-end.
a.STAND_AIM_LOCAL=(np.array([.235,.065,.235]),a.normalize([-.33,-.025,-.943]))
a.DRAW_KEYS[-1]=(1.0,*a.STAND_AIM_LOCAL)
b.STAND_AIM_LOCAL=a.STAND_AIM_LOCAL
# Low prone butt placement: just aft of shoulder, instead of the earlier position
# that forced the left wrist to overextend by 7.5 cm.
def prone_rifle_target(p,rig,kind):
    if kind!='prone':return a.STAND_AIM_LOCAL
    cp,_=rig.fk(p)['Chest']
    B=np.array([.22,max(.29,cp[1]+.012),cp[2]+.04])
    U=a.normalize([-.23,.035,-.973])
    return rig.gun_local_from_world(p,B,U)
a.start_rifle_local=prone_rifle_target
b.start_rifle_local=prone_rifle_target
# All weapon animation action generator paths call Rig.aim_arm; override in one place.
a.Rig.aim_arm=aim_arm_anchored


def swing_pose(rig,u,running,armed=False):
    p=a.basic_pose(); ph=2*math.pi*u
    s=math.sin(ph); c=math.cos(ph)
    p['translation']['Root']=np.array([0.,(.017 if running else .007)*(1-math.cos(2*ph)),0.])
    p['rotation']['Hips']=a.rot_y((6 if running else 3)*math.sin(2*ph))*a.rot_x(-3 if running else -1.0)
    # An obvious forward-driving run, with face/chin leading the chest.
    p['rotation']['Spine']=a.rot_x(-16.0 if running else -3.2)
    p['rotation']['Chest']=a.rot_y((-5.0 if running else -2.2)*s)*a.rot_x(-4 if running else -.5)
    p['rotation']['Neck']=a.rot_x(3 if running else 1)
    p['rotation']['Head']=a.rot_x(6 if running else 2)*a.rot_y(1.3*s)
    for side,legSign in [('L',1),('R',-1)]:
        gait=legSign*s
        thigh_angle=(49 if running else 30)*gait
        if running:
            knee_angle=-(15+18*max(gait,0)+61*max(-gait,0))
        else:knee_angle=-(5+8*max(gait,0)+30*max(-gait,0))
        p['rotation']['Thigh_'+side]=a.rot_x(thigh_angle)
        p['rotation']['Shin_'+side]=a.rot_x(knee_angle)
        p['rotation']['Foot_'+side]=a.rot_x(float(np.clip(-thigh_angle-knee_angle,-45,42)))
        if not armed:
            # Contralateral shoulder motion. Positive elbow flex sends forearms
            # FORWARD (-Z); v5's negative elbow angles sent fists backwards.
            backdrive= -gait
            upper=(52 if running else 22)*backdrive
            p['rotation']['UpperArm_'+side]=a.rot_x(upper)*a.rot_z((-7 if side=='L' else 7) if running else 0)
            p['rotation']['Forearm_'+side]=a.rot_x((64 if running else 26)+6*backdrive)
            p['rotation']['Hand_'+side]=a.rot_x(5 if running else 0)
    if armed:
        # Stable low-ready carry; rifle remains rigid and palm/stock contacts are
        # recalculated each sample as the chest turns and torso bobs.
        loc=(np.array([.225,-.055,.195]),a.normalize([-.31,-.11,-.945]))
        rig.gun_drive(p,loc)
    return p


def pose_v6(rig,kind,u):
    if kind=='raise_weapon':return ORIG_SAMPLE(rig,'fire',.59*u)
    if kind=='run_loop':return swing_pose(rig,u,True,False)
    if kind=='move_loop':return swing_pose(rig,u,False,False)
    if kind=='run_rifle_ready_loop':return swing_pose(rig,u,True,True)
    return ORIG_SAMPLE(rig,kind,u)

def _grip_nodes(g,rig):
    weapon=rig.names['Weapon']; g['nodes'][weapon].setdefault('children',[])
    bind=np.array([0,1.62,.27])
    src=a.ORIG_RIFLE_BUTT
    socket_defs={
       'RightGripContact': (.555,.048,-.025),
       'LeftSupportContact':(.732,-.027,-.021),
       'RifleMuzzle':(1.105,0,-.003),
    }
    for name,(s,w,d) in socket_defs.items():
        # Child of Weapon; no new skin joint added. Markers are editable in Godot
        # with BoneAttachment3D if dynamic two-hand IK is desired later.
        rest=(src+U0*s+W0*w+D0*d)-bind
        nid=len(g['nodes']);g['nodes'].append({'name':name,'translation':rest.astype(float).tolist(),
             'extras':{'socket':True,'follow':'Weapon','rifle_s_m':s}})
        g['nodes'][weapon]['children'].append(nid)

def main(src,dst):
    g,raw=load_glb(src)
    assert len(g['skins'])==1 and len(g['skins'][0]['joints'])==19
    rig=a.Rig(g)
    expected=a.V3_NAMES+b.HIT_NAMES
    assert [an['name'] for an in g['animations']]==expected
    g['animations']=[]
    original=a.sample_pose; a.sample_pose=pose_v6
    a.DURATIONS['run_rifle_ready_loop']=.80
    a.DURATIONS['raise_weapon']=1.10
    a.FPS['raise_weapon']=36
    clips=[]
    try:
        for kind in a.V3_NAMES: clips.append(a.add_animation(g,raw,rig,kind))
        for kind in b.HIT_NAMES:clips.append(b.add_hit_clip(g,raw,rig,kind))
        clips.append(a.add_animation(g,raw,rig,'run_rifle_ready_loop'))
        clips.append(a.add_animation(g,raw,rig,'raise_weapon'))
    finally:a.sample_pose=original
    _grip_nodes(g,rig)
    g['nodes'][0].setdefault('extras',{}).update({
      'rig_version':6,'facing':'-Z','one_skin':True,'bones':19,'weapon_single_bone':True,
      'grip_method':'rifle-local contact markers + 2-bone elbow IK + aimed hand rotations',
      'locomotion':'corrected elbow flex, contralateral swing, extra low-ready run',
      'new_clips':['run_rifle_ready_loop','raise_weapon']})
    g['asset']['generator']='WWII Infantry Rig 6 — corrected running/weapon contact'
    a.write_glb(g,raw,dst)
    return {'bones':19,'skins':1,'size_bytes':os.stat(dst).st_size,
            'max_arm_target_overreach_m':round(rig.ik_error,5),
            'animations':[x['name'] for x in g['animations']],
            'markers':['RightGripContact','LeftSupportContact','RifleMuzzle']}

if __name__=='__main__':
    src=sys.argv[1];dst=sys.argv[2]
    result=main(src,dst)
    print(json.dumps(result,indent=2))
    with open(os.path.splitext(dst)[0]+'_manifest.json','w') as f:json.dump(result,f,indent=2)
