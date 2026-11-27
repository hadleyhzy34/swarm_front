#!/usr/bin/env python3
"""Procedural WWII-era infantry character for Godot 4 (glTF 2.0 / GLB).
Uses only numpy, Pillow, trimesh and the Python standard library to build:
  * separate skinned material meshes, 18-bone skeleton and two animation clips;
  * historically inspired M40 helmet, tunic, trousers, jackboots, field gear;
  * slung prop Kar98k, stitched pockets, straps, rifle hardware;
  * embedded generated PBR base-colour and bump-normal textures.
Everything is an original procedural mesh with no downloaded assets.
"""
import os, io, json, math, struct, zipfile
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from PIL import Image
import trimesh

OUT_DIR='/mnt/data'
TAU=2*math.pi
rng=np.random.default_rng(1943)

# gLTF coordinates: +Y up, -Z forwards
COL={
  'feldgrau':(91,98,82), 'trousers':(94,97,95), 'helmet':(79,88,76),
  'canvas':(111,111,82), 'leather':(60,47,39), 'boot':(43,39,35),
  'steel':(68,72,69), 'skin':(192,148,121), 'walnut':(102,65,42),
  'silver':(158,153,135),'dark':(41,42,39), 'eyes':(171,168,149)
}
MATERIALS={
  'feldgrau':(0.96,0.0,'fabric'), 'trousers':(0.96,0.0,'fabric'),
  'helmet':(0.81,0.38,'steel'), 'canvas':(0.99,0.0,'canvas'),
  'leather':(0.76,0.0,'leather'), 'boot':(0.66,0.02,'leather'),
  'steel':(0.45,0.65,'steel'),'skin':(0.98,0.0,'skin'),
  'walnut':(0.57,0.0,'wood'), 'silver':(0.43,0.72,'steel'),
  'dark':(0.81,0.02,'leather'), 'eyes':(0.44,0.0,'skin')
}

JOINTS={
 'Root':0,'Hips':1,'Spine':2,'Chest':3,'Neck':4,'Head':5,
 'UpperArm_L':6,'Forearm_L':7,'Hand_L':8,
 'UpperArm_R':9,'Forearm_R':10,'Hand_R':11,
 'Thigh_L':12,'Shin_L':13,'Foot_L':14,
 'Thigh_R':15,'Shin_R':16,'Foot_R':17
}
PARENTS=[None,0,1,2,3,4,3,6,7,3,9,10,1,12,13,1,15,16]
LOCAL_JOINT_TRANSLATIONS=[
 (0,0,0),(0,.99,0),(0,.20,0),(0,.18,0),(0,.20,0),(0,.08,0),
 (-.285,.115,0),(-.125,-.272,0),(-.034,-.24,0),
 (+.285,.115,0),(+.125,-.272,0),(+.034,-.24,0),
 (-.136,-.048,0),(-.010,-.403,.012),(0,-.413,-.055),
 (+.136,-.048,0),(+.010,-.403,.012),(0,-.413,-.055)
]

# Store piece geometry in world-space bind pose; exporter links each to one skin joint.
@dataclass
class Piece:
    name:str
    group:str
    mat:str
    bone:int
    v:np.ndarray
    f:np.ndarray
    uv:np.ndarray

pieces=[]

def add(name, v, f, mat='feldgrau', bone='Chest', group='Soldier', uv=None):
    v=np.asarray(v,np.float32)
    f=np.asarray(f,np.int32)
    if len(v)<3 or len(f)<1:return
    if uv is None:
        # Planar world-space projection, seamless tiling across unrelated parts.
        # UVs can exceed 1; GLTF uses REPEAT wrapping.
        uv=np.column_stack((v[:,0]*4.2 + v[:,2]*1.6, v[:,1]*4.2 + v[:,2]*1.3))
    pieces.append(Piece(name,group,mat,JOINTS[bone],v,f,np.asarray(uv,np.float32)))

def sph(name, ctr, radii, mat='feldgrau', bone='Chest', group='Soldier', sub=2, rot=None):
    m=trimesh.creation.icosphere(subdivisions=sub,radius=1.0)
    vv=np.asarray(m.vertices)*np.asarray(radii)
    if rot is not None: vv=vv@np.asarray(rot).T
    vv+=ctr
    uv=np.column_stack((np.arctan2(m.vertices[:,2],m.vertices[:,0])/TAU+.5,
                        np.arcsin(np.clip(m.vertices[:,1],-1,1))/math.pi+.5))*2.0
    add(name,vv,m.faces,mat,bone,group,uv)

def box(name, center, dims, mat='feldgrau', bone='Chest', group='Soldier', rot=None):
    m=trimesh.creation.box(extents=dims)
    v=np.asarray(m.vertices)
    if rot is not None:v=v@np.asarray(rot).T
    v=v+np.asarray(center)
    add(name,v,m.faces,mat,bone,group)

def loft(name, path, radii, mat='feldgrau', bone='Chest', group='Soldier', sectors=18,
         shift=None, angle=0, cap=True, wrinkles=0., uv_scale=1., taper=None):
    """Varying elliptical cylindrical section around a 3-D centerline."""
    path=np.asarray(path,float)
    radii=np.asarray(radii,float)
    P=len(path)
    V=[];UV=[]
    for j,(p,(ra,rb)) in enumerate(zip(path,radii)):
        tangent=path[min(j+1,P-1)]-path[max(0,j-1)]
        tangent=tangent/(np.linalg.norm(tangent)+1e-15)
        anchor=np.array([0.,0.,1.]) if abs(tangent[2])<.78 else np.array([0.,1.,0.])
        u=np.cross(anchor,tangent); u=u/(np.linalg.norm(u)+1e-15)
        w=np.cross(tangent,u); w=w/(np.linalg.norm(w)+1e-15)
        # For the upright human silhouette, u is oriented to the x-axis.
        if np.dot(u,[1,0,0])<0: u=-u;w=-w
        for k in range(sectors):
            th=TAU*k/sectors+angle
            wobble=1+wrinkles*(.48*np.sin(7*th+1.3*j)+.26*np.sin(11*th-1.8*j))
            pos=p+(u*math.cos(th)*ra+w*math.sin(th)*rb)*wobble
            V.append(pos)
            UV.append((k/sectors*uv_scale*2., j/max(1,P-1)*uv_scale*2.))
    F=[]
    for j in range(P-1):
        for k in range(sectors):
            a=j*sectors+k;b=j*sectors+(k+1)%sectors
            c=(j+1)*sectors+k; d=(j+1)*sectors+(k+1)%sectors
            # Auto-detect outward winding from radial sample at lower ring.
            ra=(V[a]+V[b])*.5-path[j]
            f1=[a,b,c]
            normal=np.cross(np.array(V[b])-V[a],np.array(V[c])-V[a])
            if np.dot(normal,ra)<0:f1=[a,c,b];f2=[b,c,d]
            else:f2=[b,d,c]
            F.extend([f1,f2])
    if cap:
        for idx, sign in ((0,-1),(P-1,1)):
            base=len(V);V.append(path[idx]);UV.append((.5,.5))
            for k in range(sectors):
                a=idx*sectors+k;b=idx*sectors+(k+1)%sectors
                tangent=path[min(idx+1,P-1)]-path[max(idx-1,0)]
                normal=np.cross(np.array(V[a])-path[idx],np.array(V[b])-path[idx])
                if np.dot(normal,tangent)*sign<0:F.append([base,b,a])
                else:F.append([base,a,b])
    add(name,V,F,mat,bone,group,UV)

def vertical(name,rings,mat='feldgrau',bone='Chest',group='Soldier',sectors=44,wrinkles=0):
    # rings = [(y,rx,rz,xcent,zcent), ...]
    P=[(r[3] if len(r)>3 else 0.,r[0],r[4] if len(r)>4 else 0.) for r in rings]
    R=[(r[1],r[2]) for r in rings]
    loft(name,P,R,mat,bone,group,sectors=sectors,wrinkles=wrinkles)

def cyl(name,p0,p1,r,mat='feldgrau',bone='Chest',group='Soldier',r1=None,sectors=12):
    loft(name,[p0,p1],[(r,r),(r if r1 is None else r1,)*2],mat,bone,group,sectors)

def line(name,pts,r=.004,mat='steel',bone='Chest',group='Soldier',sectors=8):
    if len(pts)<2:return
    loft(name,pts,[(r,r)]*len(pts),mat,bone,group,sectors)

def rounded_rect(name,center,w,h,depth,corner,mat='feldgrau',bone='Chest',group='Soldier',segs=4):
    """Extruded, chamfered rectangle on the XY-facing forward plane."""
    cx,cy,cz=center;Pts=[]
    for ox,oy,st in [(w/2-corner,h/2-corner,0),(-w/2+corner,h/2-corner,90),(-w/2+corner,-h/2+corner,180),(w/2-corner,-h/2+corner,270)]:
        # clockwise from top right to bottom right? Explicit polygon via angle.
        pass
    # CCW outline, using corner circle centers:
    for x,y,start in [(w/2-corner,h/2-corner,0),(-w/2+corner,h/2-corner,90),
                      (-w/2+corner,-h/2+corner,180),(w/2-corner,-h/2+corner,270)]:
        for i in range(segs+1):
            a=math.radians(start+90*i/segs)
            Pts.append((x+corner*math.cos(a),y+corner*math.sin(a)))
    # CCW: starts at upper-right > moves top-left as first arc increases.
    n=len(Pts);verts=[]
    for z in (cz-depth/2,cz+depth/2):
        verts.extend([(cx+x,cy+y,z) for x,y in Pts])
    verts.extend([(cx,cy,cz-depth/2),(cx,cy,cz+depth/2)])
    faces=[]
    for k in range(n):
        kn=(k+1)%n
        faces.extend([[2*n,kn,k],[2*n+1,n+k,n+kn],[k,kn,n+kn],[k,n+kn,n+k]])
    add(name,verts,faces,mat,bone,group)

def strap(name,points,width=.024,thickness=.005,mat='leather',bone='Chest',group='Gear',normal=(0,0,-1)):
    """Ribbon following 3-D polyline with visible material on both sides."""
    pts=np.asarray(points,float); nrm=np.asarray(normal,float)
    side=[]
    for j in range(len(pts)):
        t=pts[min(len(pts)-1,j+1)]-pts[max(0,j-1)];t=t/(np.linalg.norm(t)+1e-9)
        w=np.cross(t,nrm)
        if np.linalg.norm(w)<1e-4: w=np.cross(t,[0,1,0])
        side.append(w/(np.linalg.norm(w)+1e-8)*width/2)
    V=[];UV=[]
    for i,(p,s) in enumerate(zip(pts,side)):
        for off in (nrm*thickness/2,-nrm*thickness/2):
            for signed in [-1,1]:V.append(p+signed*s+off);UV.append((float(signed>0),i*.48))
    F=[]
    for i in range(len(pts)-1):
        j=4*i;k=4*(i+1)
        F.extend([[j,k,j+1],[j+1,k,k+1],
                  [j+2,j+3,k+2],[j+3,k+3,k+2],
                  [j,k+2,k],[j,k+3,k+2],
                  [j+1,k+1,j+3],[j+3,k+1,k+3]])
    add(name,V,F,mat,bone,group,UV)

# ------------------------------------------------------------
# 1. Main human figure + soft clothing volumes
# ------------------------------------------------------------
vertical('M40_Feldbluse_Body',[
 (0.987,.219,.127,0,.018),(1.022,.230,.140,0,.017),
 (1.075,.231,.136,0,.012),(1.115,.229,.137,0,.01),
 (1.19,.214,.124,0,.006),(1.27,.226,.135,0,.003),
 (1.36,.266,.148,0,0),(1.442,.287,.148,0,0),
 (1.493,.268,.133,0,.005),(1.53,.183,.105,0,.005),
 (1.57,.092,.082,0,.007)],'feldgrau','Chest',wrinkles=.018)
# Hem border and front center placket
vertical('Hem_Cuff',[(.994,.221,.129,0,.018),(1.014,.226,.133,0,.016)],'feldgrau','Chest',wrinkles=.012)
rounded_rect('Tunic_Center_Placket', (0,1.303,-.143),.033,.413,.006,.007,'feldgrau','Chest')
for y in [1.105,1.195,1.275,1.358,1.435,1.510]:
    sph('Peened_Tunic_Button',(0,y,-.161),(.012,.012,.0048),'silver','Chest',sub=2)
    sph('Button_Hole_Shadow',(.002,y,-.166),(.003,.002,.001),'dark','Chest',sub=1)

# Waist/hip pants visible under tunic
vertical('Field_Trouser_Waist',[(.905,.199,.125,0,.008),(.999,.211,.135,0,.005)],'trousers','Hips',wrinkles=.024)

# Two articulated arms (forearm and upper sleeve are separate overlapping segments)
for s,label,ub,fb,hb in [(-1,'L','UpperArm_L','Forearm_L','Hand_L'),(1,'R','UpperArm_R','Forearm_R','Hand_R')]:
    a=np.array([s*.275,1.478,.006]); e=np.array([s*.394,1.210,-.017]); w=np.array([s*.436,.972,-.053])
    path=[a,a*.77+e*.23,a*.47+e*.53,a*.20+e*.80,e]
    loft(label+'_Upper_Sleeve',path,[(.086,.092),(.091,.095),(.082,.086),(.073,.078),(.070,.074)],'feldgrau',ub,wrinkles=.012,sectors=30)
    # elbow transition overlapping under sleeve
    loft(label+'_Lower_Sleeve',[e,e*.7+w*.3,e*.33+w*.67,w],
         [(.072,.074),(.071,.072),(.062,.064),(.049,.051)],'feldgrau',fb,wrinkles=.015,sectors=28)
    # cuff thicker rim at wrist and sleeve folded line
    line(label+'_Wrist_Seam',[w+[-.033,0,0],w+[0,.007,-.049],w+[.033,0,0]],.0032,'dark',fb)
    sph(label+'_Cuff',(s*.436,.977,-.053),(.051,.028,.050),'feldgrau',fb,sub=2)
    # skin wrist and palm shaped rather than mitten: four fingers and thumb
    loft(label+'_Palm',[(s*.436,.957,-.054),(s*.440,.906,-.051),(s*.442,.874,-.054)],
         [(.037,.036),(.041,.027),(.038,.025)],'skin',hb,sectors=18)
    for finger,delta in enumerate([-.024,-.008,.008,.023]):
        xp=s*.442+delta
        top=(xp,.876,-.063)
        end=(xp+s*(.004 if finger==0 else .002),.820+(abs(finger-1.3)*.009),-.062)
        cyl(label+'_Finger_%d'%finger,top,end,.010,'skin',hb,sectors=9,r1=.0078)
        sph(label+'_Fingertip_%d'%finger,end,(.009,.011,.010),'skin',hb,sub=1)
    # thumb bends forwards, crossing side palm
    pts=[(s*.440+s*.038,.924,-.063),(s*.440+s*.054,.885,-.085),(s*.440+s*.044,.864,-.096)]
    line(label+'_Thumb',pts,.013,'skin',hb,group='Soldier',sectors=10)

# Legs & strapped jackboots
for s,label,tb,sb,ft in [(-1,'L','Thigh_L','Shin_L','Foot_L'),(1,'R','Thigh_R','Shin_R','Foot_R')]:
    hip=(s*.136,.967,.006);knee=(s*.147,.569,-.003);ankle=(s*.153,.167,-.002)
    p=[hip,(s*.147,.835,-.008),(s*.152,.70,-.010),knee]
    loft(label+'_Thigh_Pants',p,[(.105,.111),(.104,.109),(.092,.097),(.080,.084)],'trousers',tb,wrinkles=.018,sectors=36)
    loft(label+'_Lower_Pants',[knee,(s*.151,.498,.007),(s*.152,.393,.011), (s*.152,.324,.011)],
         [(.084,.090),(.079,.081),(.078,.079),(.069,.073)],'trousers',sb,wrinkles=.021,sectors=32)
    # Jackboot shaft reaches upper calf, black scuffed leather
    loft(label+'_Jackboot_Shaft',[(s*.152,.083,-.003),(s*.150,.185,.000),(s*.152,.315,.010),(s*.152,.397,.011)],
         [(.069,.075),(.069,.076),(.072,.080),(.081,.086)],'boot',sb,sectors=36)
    # rolled boot top narrow band
    loft(label+'_Boot_Top_Rim',[(s*.152,.391,.012),(s*.152,.408,.012)],[(.083,.086),(.082,.086)],'dark',sb,sectors=36)
    # Smooth anatomically oriented jackboot toe-box, heel and continuous low sole
    sph(label+'_Boot_Upper',(s*.151,.092,-.073),(.079,.065,.151),'boot',ft,sub=3)
    sph(label+'_Boot_Sole',(s*.151,.039,-.072),(.083,.022,.154),'dark',ft,sub=3)
    sph(label+'_Leather_Heel',(s*.151,.053,.058),(.071,.043,.055),'boot',ft,sub=2)
    # Curved vamp stitching follows natural cap-toe boundary
    line(label+'_Boot_Vamp_Stitch',[(s*.151-.063,.113,-.127),
        (s*.151,.128,-.134),(s*.151+.063,.113,-.127)],.0016,'dark',ft)
    # stitched back seam and stacked leather folds at ankle
    line(label+'_Boot_Back_Seam',[(s*.151,.35,.096),(s*.151,.22,.081),(s*.151,.13,.071)],.0025,'dark',sb)
    for yy in [.18,.21,.24]:
        line(label+'_Boot_Wrinkle',[ (s*.155-.055, yy,.064),(s*.155, yy+.006,.080),(s*.155+.053,yy,.066)],.002,'leather',sb)

# Skin neck/head, and sculptural facial forms
vertical('Visible_Neck',[(1.553,.056,.054,0,0),(1.665,.053,.052,0,-.004)],'skin','Neck',sectors=26)
vertical('Sculpted_Head',[
 (1.604,.036,.049,0,-.002),(1.622,.060,.066,0,-.009),
 (1.653,.076,.083,0,-.007),(1.692,.090,.090,0,-.003),
 (1.725,.097,.092,0,-.002),(1.763,.103,.094,0,.004),
 (1.809,.092,.095,0,.010),(1.841,.060,.064,0,.013),(1.858,.001,.002,0,.015)
 ],'skin','Head',sectors=38)
# Eyes: largely hidden in shadow of helmet but visible in front view
for s in [-1,1]:
    sph('Ear_'+str(s),(s*.104,1.696,.006),(.022,.038,.013),'skin','Head',sub=2)
    sph('Ear_Cavity_'+str(s),(s*.119,1.701,-.001),(.003,.014,.008),'leather','Head',sub=2)
    sph('Eyebrow_Ridge_'+str(s),(s*.044,1.735,-.087),(.033,.006,.007),'skin','Head',sub=2)
    sph('White_of_Eye_'+str(s),(s*.044,1.715,-.093),(.017,.006,.0035),'eyes','Head',sub=2)
    sph('Dark_Iris_'+str(s),(s*.044,1.716,-.096),(.0048,.0058,.0021),'leather','Head',sub=2)
    sph('Pupil_'+str(s),(s*.044,1.716,-.098),(.0023,.0038,.0012),'dark','Head',sub=1)
    # upper eyelids / brows cast subtle expressive shadow
    line('Upper_Eyelid_'+str(s),[(s*.029,1.724,-.094),(s*.043,1.726,-.096),(s*.061,1.724,-.094)],.0028,'skin','Head')
    line('Brow_'+str(s),[(s*.026,1.746,-.089),(s*.046,1.748,-.091),(s*.067,1.746,-.086)],.0028,'leather','Head')
    # cheek volume is already integrated in the sculpted facial loft
# nose front wedge and two nostrils
loft('Nose_Bridge',[(0,1.749,-.087),(0,1.709,-.099),(0,1.687,-.113)],
     [(.009,.010),(.012,.011),(.016,.013)],'skin','Head',sectors=12)
sph('Nose_Tip',(0,1.687,-.116),(.017,.009,.009),'skin','Head',sub=2)
for x in [-.011,.011]: sph('Nostril',(x,1.678,-.122),(.006,.003,.002),'leather','Head',sub=1)
sph('Chin',(0,1.632,-.074),(.026,.011,.009),'skin','Head',sub=2)
sph('Upper_Lip',(0,1.656,-.087),(.025,.0035,.004),'skin','Head',sub=2)
line('Lip_Crease',[(-.026,1.654,-.093),(0,1.651,-.092),(.027,1.654,-.091)],.0019,'leather','Head')

# Visible but subtle tailoring seams / folds on the tunic and trousers.
for sg in (-1,1):
    line('Tunic_Shoulder_Seam_'+str(sg),[(sg*.105,1.520,-.106),(sg*.195,1.510,-.100),(sg*.282,1.477,-.001)],
         .002,'canvas','Chest',sectors=7)
    line('Tunic_Side_Dart_'+str(sg),[(sg*.248,1.398,-.088),(sg*.224,1.275,-.085),(sg*.222,1.205,-.084)],
         .0018,'canvas','Chest',sectors=7)
    x=sg*.152
    line('Trouser_Front_Press_Crease_'+str(sg),[(x,.91,-.102),(x,.78,-.108),(x,.68,-.101),(x,.59,-.087)],
         .0014,'trousers','Thigh_L' if sg<0 else 'Thigh_R',sectors=6)
    line('Trouser_Shin_Press_Crease_'+str(sg),[(x,.555,-.080),(x,.468,-.076),(x,.403,-.069)],
         .0012,'trousers','Shin_L' if sg<0 else 'Shin_R',sectors=6)
    line('Wool_Knee_Drape_'+str(sg),[(x-.065,.579,-.051),(x,.586,-.086),(x+.062,.577,-.055)],
         .0021,'trousers','Thigh_L' if sg<0 else 'Thigh_R',sectors=7)

# ------------------------------------------------------------
# 2. German M40 helmet and chinstrap; no political insignia
# ------------------------------------------------------------
vertical('M40_Steel_Helmet_Shell',[
 (1.764,.150,.171,0,.012),(1.778,.154,.172,0,.008),
 (1.792,.143,.162,0,.006),(1.816,.137,.143,0,.008),
 (1.844,.127,.134,0,.012),(1.874,.113,.113,0,.016),
 (1.903,.086,.089,0,.016),(1.926,.048,.052,0,.015),
 (1.940,.003,.003,0,.015)
 ],'helmet','Head',sectors=68)
# Anatomically accurate asymmetric rear and side flare: characteristic M40 neck skirt.
# The front remains raised while the rim drops around ears and back of the skull.
V=[];F=[];n=72
for j in range(3):
    for i in range(n):
        th=TAU*i/n
        back=max(0.,math.sin(th)); side=abs(math.cos(th))
        y=[1.788,1.764,1.759-.041*back-.019*side][j]
        rx=[.143,.157,.163][j]
        rz=[.161,.177,.184][j]
        V.append((rx*math.cos(th),y,.01+rz*math.sin(th)))
for j in range(2):
    for i in range(n):
        a=j*n+i;b=j*n+(i+1)%n;c=(j+1)*n+i;d=(j+1)*n+(i+1)%n
        F.extend([[a,c,b],[b,c,d]])
add('M40_Flared_Stahlhelm_Skirt',V,F,'helmet','Head')
line('M40_Helmet_Edge_Roll',[(.163*math.cos(th),1.759-.041*max(0.,math.sin(th))-.019*abs(math.cos(th)),
                                .01+.184*math.sin(th)) for th in np.linspace(0,TAU,81)],
    .0038,'steel','Head',sectors=6)
# Wide softly curved visor (an individual folded piece, not a modern combat helmet brim)
loft('M40_Front_Peak',[(0,1.776,-.146),(0,1.762,-.175),(0,1.760,-.186)],
     [(.126,.008),(.103,.006),(.067,.003)],'helmet','Head',sectors=32)
# Helmet rivet holes on each side, subdued metal rather than insignia
for s in [-1,1]:
    sph('Helmet_Vent_'+str(s),(s*.138,1.817,.023),(.006,.007,.004),'steel','Head',sub=2)
    sph('Chinstrap_Lug_'+str(s),(s*.133,1.767,-.009),(.009,.012,.006),'steel','Head',sub=2)
    pts=[(s*.130,1.765,-.005),(s*.123,1.696,-.005),(s*.089,1.615,-.035),(s*.030,1.594,-.073)]
    strap('Helmet_Leather_Chinstrap_'+str(s),pts,.013,.002,'leather','Head',group='Gear',normal=(0,0,1))

# ------------------------------------------------------------
# 3. Collar, pocket details, field belt, straps and pouches
# ------------------------------------------------------------
vertical('Standup_Collar',[(1.538,.090,.081,0,.002),(1.588,.081,.072,0,.003)],'feldgrau','Chest',sectors=28)
for s in [-1,1]:
    rounded_rect('Collar_Tab_'+str(s),(s*.057,1.561,-.081),.047,.022,.003,.004,'dark','Chest')
    line('Collar_Piping_'+str(s),[(s*.039,1.569,-.085),(s*.057,1.570,-.088),(s*.074,1.569,-.084)],.0017,'silver','Chest')

# Front four pocket panels, box pleats, flap points, light stitches and buttons
for row,y,w,h,z in [('breast',1.370,.112,.118,-.154),('skirt',1.077,.123,.118,-.148)]:
    for s in [-1,1]:
        xc=s*(.150 if row=='breast' else .144)
        rounded_rect('%s_Patch_Pocket_%s'%(row,s),(xc,y,z),w,h,.014,.013,'feldgrau','Chest')
        rounded_rect('%s_Pocket_Flap_%s'%(row,s),(xc,y+h*.38,z-.013),w,.034,.012,.008,'feldgrau','Chest')
        # box-pleat raised vertical central strip
        rounded_rect('%s_Center_Pleat_%s'%(row,s),(xc,y-.009,z-.014),.016,.074,.003,.003,'feldgrau','Chest')
        sph('%s_Flap_Button_%s'%(row,s),(xc,y+h*.37,z-.026),(.007,.007,.003),'silver','Chest',sub=2)
        # tiny line of stitches on lower pocket seam
        for i in range(7):
            sy=y-h*.34+i*(h*.65/6.)
            line('%s_Seam_%s_%s'%(row,s,i),[(xc-s*w*.39,sy,z-.012),(xc-s*w*.365,sy,z-.014)],.00085,'canvas','Chest',sectors=5)

# Leather belt wraps waist, with front buckle and keeper
vertical('Leather_Equipment_Belt',[(1.115,.242,.145,0,.008),(1.162,.242,.145,0,.006)],'leather','Chest',sectors=52)
rounded_rect('Field_Belt_Buckle',(0,1.137,-.155),.065,.047,.011,.007,'silver','Chest')
rounded_rect('Buckle_Inset',(0,1.137,-.162),.042,.028,.002,.005,'leather','Chest')
box('Buckle_Center_Bar',(.008,1.137,-.172),(.005,.031,.004),'silver','Chest')

# Y-straps up front chest, shoulder, and down back
for s in [-1,1]:
    strap('Front_Y_Suspenders_'+str(s),[
        (s*.195,1.15,-.137),(s*.198,1.23,-.142),(s*.204,1.35,-.151),(s*.221,1.45,-.116),
        (s*.205,1.55,-.047),(s*.204,1.55,.041),(s*.200,1.44,.111),(s*.188,1.27,.128),
        (s*.18,1.14,.126)
    ],.028,.004,'leather','Chest')
    for yy in [1.25,1.40]:
        sph('Harness_Rivet_%s_%s'%(s,yy),(s*.203,yy,-.148),(.005,.005,.003),'steel','Chest',sub=1)

# Triple cartridge pouches each side: leather three-section Mauser ammunition pouches
for s in [-1,1]:
    for i in range(3):
        x=s*(.077+.056*i)
        y=1.137+(0.007 if i==2 else 0)
        rounded_rect('Ammo_Pouch_Base_%s_%s'%(s,i),(x,y,-.171),.054,.083,.030,.008,'leather','Chest',group='Gear')
        rounded_rect('Ammo_Pouch_Lid_%s_%s'%(s,i),(x,y+.026,-.190),.057,.038,.012,.006,'leather','Chest',group='Gear')
        line('Pouch_Leather_Seam_%s_%s'%(s,i),[(x-.017,y+.005,-.198),(x+.017,y+.005,-.198)],.0023,'boot','Chest',group='Gear')
        sph('Pouch_Brass_Stud_%s_%s'%(s,i),(x,y+.014,-.201),(.0048,.0048,.0024),'silver','Chest',group='Gear',sub=1)

# Belt gear: bread bag on left hip/rear, gas mask canister on right/back, canteen and entrenching tool
rounded_rect('Bread_Bag_Canvas',(-.268,.996,.124),.224,.190,.073,.030,'canvas','Hips',group='Gear')
rounded_rect('Bread_Bag_Flap',(-.260,1.063,.086),.206,.077,.014,.017,'canvas','Hips',group='Gear')
for x in [-.323,-.199]:
    strap('Bread_Bag_Buckle_Loop_'+str(x),[(x,1.093,.074),(x,1.031,.067),(x,1.002,.079)],.014,.003,'leather','Hips')
    sph('Bread_Bag_Buckle_'+str(x),(x,1.045,.058),(.011,.010,.004),'steel','Hips',sub=2)
# Metal gas mask canister over right rear hip - ribbed cylinder on its side
canp0=(.288,.928,.142);canp1=(.318,1.214,.148)
cyl('Gas_Mask_Canister',canp0,canp1,.060,'helmet','Hips',group='Gear',sectors=32)
for t in np.linspace(.1,.92,9):
    p=np.asarray(canp0)*(1-t)+np.asarray(canp1)*t
    cyl('Gas_Mask_Canister_Rib',p-np.array([0,.004,0]),p+np.array([0,.004,0]),.062,'steel','Hips',group='Gear',sectors=22)
cyl('Gas_Canister_Lid',( .318,1.212,.148),(.318,1.236,.148),.065,'steel','Hips',group='Gear')
strap('Canister_Carrier_Strap',[(.318,1.224,.151),(.284,1.31,.148),(.250,1.41,.128),(.207,1.52,.065)],.016,.003,'canvas','Chest')
# Canteen, wool cover, dark cup, leather hold straps
sph('Felt_Canteen',(-.165,.880,.185),(.069,.112,.048),'canvas','Hips',group='Gear',sub=3)
cyl('Canteen_Cup',(-.165,.968,.184),(-.165,1.007,.184),.044,'steel','Hips',group='Gear',sectors=22)
strap('Canteen_Holder',[(-.162,1.01,.227),(-.164,.94,.239),(-.163,.865,.235),(-.165,.804,.217)],.014,.003,'leather','Hips')
# Entrenching tool diagonal wooden shaft and metal folded shovel blade
line('Entrenching_Shovel_Wood_Handle',[(-.325,.91,.207),(-.344,1.05,.193),(-.368,1.191,.174)],.017,'walnut','Hips',group='Gear',sectors=13)
rounded_rect('Entrenching_Shovel_Blade',(-.325,.862,.207),.105,.133,.015,.014,'steel','Hips',group='Gear')
strap('Shovel_Carrying_Leather', [(-.388,1.02,.184),(-.347,1.015,.18),(-.315,1.03,.18)],.016,.003,'leather','Hips')

# ------------------------------------------------------------
# 4. Kar98k inspired rifle (slung diagonally on the back)
#    Prop and not a mechanically functioning gun.
# ------------------------------------------------------------
ORIGIN=np.array([-.215,1.00,.255])
U=np.array([.356,.933,.000]);U/=np.linalg.norm(U)
W=np.array([U[1],-U[0],0]);W/=np.linalg.norm(W)  # rifle stock broad side across figure x-y plane
D=np.array([0.,0.,1.])

def rp(s,w=0,z=0): return ORIGIN+U*s+W*w+D*z

def rg_line(name, coords, r, mat, sectors=10):
    line(name,[rp(*p) for p in coords],r,mat,'Chest',group='Rifle',sectors=sectors)

def rifle_stock(name,ss,ww,dd,mat):
    loft(name,[rp(s) for s in ss],[(a,b) for a,b in zip(ww,dd)],mat,'Chest','Rifle',sectors=20)

rifle_stock('Kar98k_Walnut_Buttstock',
    [0.,.035,.12,.26,.41,.54,.68,.765],
    [.057,.061,.064,.050,.043,.042,.033,.027],
    [.037,.040,.037,.031,.026,.023,.021,.018], 'walnut')
rifle_stock('Kar98k_Walnut_Handguard',
    [.72,.80,.89,.98], [.028,.023,.023,.019], [.020,.019,.019,.018],'walnut')
rifle_stock('Kar98k_Blued_Receiver',
    [.59,.65,.72,.75], [.025,.028,.027,.021], [.022,.024,.022,.018], 'steel')
rg_line('Kar98k_Black_Barrel',[(.73,0,-.003),(.97,0,-.003),(1.105,0,-.003)],.012,'steel',sectors=17)
rg_line('Kar98k_Muzzle_FrontBand',[(1.073,0,-.003),(1.09,0,-.003)],.015,'dark',sectors=14)
rg_line('Kar98k_FrontSight',[(1.078,0,-.005),(1.085,.025,-.005)],.006,'dark')
rg_line('Kar98k_RearSight',[(.762,0,-.008),(.767,.027,-.008)],.007,'dark')
rg_line('Kar98k_Bolt_Handle',[(.688,.027,.018),(.685,.052,.040),(.685,.066,.048)],.005,'steel')
sph('Kar98k_Bolt_Knob',rp(.685,.068,.052),(.013,.013,.013),'dark','Chest','Rifle',sub=2)
rg_line('Kar98k_Trigger_Guard',[(.55,-.015,-.018),(.53,-.045,-.019),(.615,-.044,-.022),(.63,-.02,-.020)],.005,'steel')
rg_line('Kar98k_Trigger',[(.575,-.017,-.019),(.558,-.035,-.020)],.003,'steel')
rg_line('Kar98k_Buttplate',[(.004,-.054,0),(-.006,0,0),(.004,.055,0)],.009,'steel')
rg_line('Kar98k_Barrel_Band_Front',[(.943,-.023,-.006),(.947,.023,-.006)],.009,'steel')
rg_line('Kar98k_Barrel_Band_Rear',[(.806,-.023,-.006),(.81,.023,-.006)],.009,'steel')
# Back sling leather loop arches away from rifle then returns
strap('Kar98k_Leather_Sling',[
  rp(.11,-.042,.016),rp(.28,-.066,.097),rp(.51,-.062,.133),
  rp(.75,-.05,.093),rp(.86,-.033,.024)
],.020,.003,'leather','Chest','Rifle',normal=(0,0,1))

# Helpful engine markers: sockets are empty nodes in GLB, added below.

# ------------------------------------------------------------
# Texture generation: woven feldgrau / scuffed leather / worn enamel / grain.
# ------------------------------------------------------------
def make_texture(mat,n=512):
    base=np.asarray(COL[mat],float)
    rough,metal,k=MATERIALS[mat]
    yy,xx=np.mgrid[:n,:n];r=np.random.default_rng(sum(ord(c) for c in mat)*3871)
    noise=r.normal(0,1,(n,n))
    small=(noise+np.roll(noise,1,axis=0)+np.roll(noise,1,axis=1))/3
    if k=='fabric':
        # diffuse cloth cross-hatching and yarn relief
        pat=(.8*np.sin(xx*math.pi/2)+.6*np.sin(yy*math.pi/2+xx*.22)+.32*np.sin((xx+yy)*math.pi/3))
        height=small*.20+pat*.30
        strength=3.25
    elif k=='canvas':
        pat=1.1*np.sin(xx*math.pi/3)+.95*np.cos(yy*math.pi/3)
        height=small*.25+pat*.38;strength=4.4
    elif k=='leather':
        pat=np.sin(xx*.33+np.sin(yy*.43))*.20+np.cos(yy*.52+np.sin(xx*.45))*.25
        height=small*.60+pat*.25;strength=4.0
    elif k=='steel':
        coarse=np.zeros((n,n),float)
        for j in range(8):coarse+=np.roll(np.roll(noise,(j*j*7)%n,0),(j*19)%n,1)
        coarse/=8
        pat=np.sin(xx*.08)*.22
        height=coarse*.70+pat*.15+small*.35;strength=2.5
    elif k=='wood':
        pat=np.sin(yy*.20+2.2*np.sin(xx*.032)+.8*np.sin(yy*.07))
        height=pat*.44+small*.30;strength=4.0
    else:
        height=small*.65;strength=1.2
    color=base[None,None,:]*(1+height[:,:,None]*.027)
    if k=='wood':
        color+=np.sin(yy*.20+np.sin(xx*.048)*2)[:,:,None]*np.array([6.,4.,2.])
    if k=='steel':
        color+=np.sin(xx*.032+yy*.14)[:,:,None]*2.3
    color=np.uint8(np.clip(color,0,255))
    rgba=np.dstack((color,np.full((n,n),255,dtype=np.uint8)))
    # Height-to-normal bump; intentionally subtle for real-time rendering.
    dx=np.roll(height,1,1)-np.roll(height,-1,1)
    dy=np.roll(height,1,0)-np.roll(height,-1,0)
    norm=np.dstack((dx*strength,dy*strength,np.ones_like(dx)*16))
    norm/=np.linalg.norm(norm,axis=2,keepdims=True)
    bump=np.uint8(np.clip((norm*.5+.5)*255,0,255))
    bump=np.dstack((bump,np.full((n,n),255,np.uint8)))
    b1=io.BytesIO();Image.fromarray(rgba,'RGBA').save(b1,format='PNG',optimize=True)
    b2=io.BytesIO();Image.fromarray(bump,'RGBA').save(b2,format='PNG',optimize=True)
    return b1.getvalue(),b2.getvalue()

# ------------------------------------------------------------
# glTF 2.0 writer: one skin, grouped meshes, JOINTS_0 / WEIGHTS_0,
# inverse bind matrices, indexed mesh primitives, and bone animation.
# ------------------------------------------------------------
class Writer:
    def __init__(self):
        self.binary=bytearray()
        self.obj={'asset':{'version':'2.0','generator':'Procedural Soldier Builder 1.0'},
                  'scene':0,'scenes':[{'name':'WWII_Infantryman','nodes':[0]}],
                  'nodes':[],'meshes':[],'buffers':[],'bufferViews':[],
                  'accessors':[],'materials':[],'textures':[],'images':[],
                  'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}],
                  'skins':[],'animations':[]}
    def chunk(self,payload,target=None):
        while len(self.binary)%4:self.binary.append(0)
        start=len(self.binary);self.binary+=payload
        view={'buffer':0,'byteOffset':start,'byteLength':len(payload)}
        if target is not None:view['target']=target
        self.obj['bufferViews'].append(view)
        return len(self.obj['bufferViews'])-1
    def accessor(self,v,dtype,shape,target=None,normalized=False,calc_bounds=False):
        ar=np.ascontiguousarray(v,dtype=dtype)
        view=self.chunk(ar.tobytes(),target)
        typeid={1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4',16:'MAT4'}[shape]
        component={np.dtype('float32'):5126,np.dtype('uint16'):5123,np.dtype('uint32'):5125,np.dtype('uint8'):5121}[np.dtype(dtype)]
        obj={'bufferView':view,'componentType':component,'count':len(ar),'type':typeid}
        if normalized:obj['normalized']=True
        if calc_bounds:
            obj['min']=np.asarray(ar).min(axis=0).tolist()
            obj['max']=np.asarray(ar).max(axis=0).tolist()
        self.obj['accessors'].append(obj)
        return len(self.obj['accessors'])-1
    def png(self,buf,name):
        view=self.chunk(buf)
        self.obj['images'].append({'name':name,'mimeType':'image/png','bufferView':view})
        self.obj['textures'].append({'sampler':0,'source':len(self.obj['images'])-1})
        return len(self.obj['textures'])-1
    def dump(self,path):
        # mesh and binary lengths are 4-byte aligned
        while len(self.binary)%4:self.binary.append(0)
        self.obj['buffers']=[{'byteLength':len(self.binary)}]
        js=json.dumps(self.obj,separators=(',',':'),ensure_ascii=False).encode('utf-8')
        js+=b' '*((-len(js))%4)
        total=12+8+len(js)+8+len(self.binary)
        with open(path,'wb') as fp:
            fp.write(struct.pack('<4sII',b'glTF',2,total))
            fp.write(struct.pack('<I4s',len(js),b'JSON'));fp.write(js)
            fp.write(struct.pack('<I4s',len(self.binary),b'BIN\x00'));fp.write(self.binary)

w=Writer()
material_ids={}
for mname,(rough,metal,typ) in MATERIALS.items():
    col,norm=make_texture(mname)
    t1=w.png(col,mname+'_albedo')
    t2=w.png(norm,mname+'_detail_normal')
    mi=len(w.obj['materials'])
    material_ids[mname]=mi
    w.obj['materials'].append({
        'name':mname,'pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],
          'baseColorTexture':{'index':t1}, 'metallicFactor':metal,'roughnessFactor':rough},
        'normalTexture':{'index':t2,'scale':0.37},
        'doubleSided':True,
        'extras':{'texture_kind':typ}
    })

# Indexed mesh vertices: merge pieces by material and group (for runtime visibility control)
# Normals use each individual piece surface and are re-smoothed only within it.
def normals(v,indices):
    out=np.zeros_like(v,dtype=np.float64)
    tri=v[indices]
    fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for k in range(3): np.add.at(out,indices[:,k],fn)
    lens=np.linalg.norm(out,axis=1,keepdims=True)
    out=np.divide(out,np.maximum(lens,1e-12))
    return out.astype(np.float32)

bygrp=defaultdict(list)
for p in pieces:bygrp[(p.group,p.mat)].append(p)
meshprim=defaultdict(list)
summary=[]
for (g,mat),pack in bygrp.items():
    v=[];n=[];uv=[];f=[];j=[];weight=[];offs=0
    for p in pack:
        v.append(p.v);n.append(normals(p.v,p.f));uv.append(p.uv)
        f.append(p.f+offs)
        joints=np.zeros((len(p.v),4),np.uint16);joints[:,0]=p.bone;j.append(joints)
        weights=np.zeros((len(p.v),4),np.float32);weights[:,0]=1;weight.append(weights)
        offs+=len(p.v)
    v=np.concatenate(v);n=np.concatenate(n);uv=np.concatenate(uv)
    f=np.concatenate(f).astype(np.uint32);j=np.concatenate(j);weight=np.concatenate(weight)
    primitive={
        'attributes':{
          'POSITION':w.accessor(v,np.float32,3,34962,calc_bounds=True),
          'NORMAL':w.accessor(n,np.float32,3,34962),
          'TEXCOORD_0':w.accessor(uv,np.float32,2,34962),
          'JOINTS_0':w.accessor(j,np.uint16,4,34962),
          'WEIGHTS_0':w.accessor(weight,np.float32,4,34962),
        },
        'indices':w.accessor(f.reshape(-1),np.uint32,1,34963),
        'material':material_ids[mat], 'mode':4
    }
    meshprim[g].append(primitive)
    summary.append((g,mat,len(v),len(f)))

# Node layout: 0 parent scene root; 1 armature; 2-19 joints; 20+ mesh & optional sockets
nodes=w.obj['nodes'];nodes.append({'name':'WWII_German_Infantry_1943','children':[1]})
nodes.append({'name':'Armature','children':[2]})
for i,(name,parent) in enumerate(zip(JOINTS.keys(),PARENTS)):
    node={'name':name,'translation':list(LOCAL_JOINT_TRANSLATIONS[i])}
    if parent is not None:nodes[2+parent].setdefault('children',[]).append(2+i)
    nodes.append(node)
# bind pose world translations
world=[]
for i,local in enumerate(LOCAL_JOINT_TRANSLATIONS):
    wpos=np.asarray(local)
    if PARENTS[i] is not None:wpos+=world[PARENTS[i]]
    world.append(wpos)
inv=np.zeros((len(JOINTS),4,4),dtype=np.float32)
for i,p in enumerate(world):
    inv[i]=np.eye(4,dtype=np.float32);inv[i,0:3,3]=-p
# glTF column major mat4
invacc=w.accessor(inv.transpose((0,2,1)).reshape(-1,16),np.float32,16)
w.obj['skins'].append({'name':'Soldier_Armature','inverseBindMatrices':invacc,
                         'joints':list(range(2,2+len(JOINTS))),'skeleton':2})
for group in ('Soldier','Gear','Rifle'):
    prims=meshprim.get(group)
    if not prims:continue
    mid=len(w.obj['meshes'])
    w.obj['meshes'].append({'name':{'Soldier':'Character_Surface',
                        'Gear':'Field_Equipment','Rifle':'Kar98k_Slung'}[group],
                        'primitives':prims})
    nid=len(nodes)
    nodes.append({'name':{'Soldier':'Soldier_SkinnedMesh',
                          'Gear':'Gear_SkinnedMesh',
                          'Rifle':'Kar98k_Slung_Mesh'}[group],'mesh':mid,'skin':0})
    nodes[0]['children'].append(nid)
# Add empty attachment nodes to hand, head, backpack for user game logic
for name,parent,loc in [
  ('WeaponSocket_R',JOINTS['Hand_R'],(0,-.08,-.013)),
  ('WeaponSocket_L',JOINTS['Hand_L'],(0,-.08,-.013)),
  ('HeadSocket',JOINTS['Head'],(0,.18,0)),
  ('BackpackSocket',JOINTS['Chest'],(0,-.1,.17))]:
    idx=len(nodes);nodes.append({'name':name,'translation':list(loc)})
    nodes[2+parent].setdefault('children',[]).append(idx)

# Animations: glTF quaternions x,y,z,w. 10 samples for smooth loops, animation authored on local bones.
def Q(axis,angle):
    aa=np.asarray(axis,dtype=float);aa/=np.linalg.norm(aa)
    return np.array([*(aa*math.sin(angle*.5)),math.cos(angle*.5)],np.float32)

def animation(name,times,fn):
    t=np.asarray(times,np.float32);tin=w.accessor(t,np.float32,1,calc_bounds=True)
    channels=[];samplers=[]
    for bone in fn[0].keys():
        vv=np.asarray([poses[bone] for poses in fn],np.float32)
        oi=w.accessor(vv,np.float32,4)
        samp=len(samplers)
        samplers.append({'input':tin,'output':oi,'interpolation':'LINEAR'})
        channels.append({'sampler':samp,'target':{'node':2+JOINTS[bone], 'path':'rotation'}})
    w.obj['animations'].append({'name':name,'channels':channels,'samplers':samplers})

idle_t=np.linspace(0,3.2,17)
idle=[]
for t in idle_t:
    ph=TAU*t/3.2
    idle.append({
     'Spine':Q([1,0,0],.007*math.sin(ph)),
     'Chest':Q([1,0,0],.012*math.sin(ph)),
     'Head':Q([0,1,0],.008*math.sin(ph)),
     'UpperArm_L':Q([1,0,0],.013*math.sin(ph+.4)),
     'UpperArm_R':Q([1,0,0],-.013*math.sin(ph+.4)),
    })
animation('Idle-loop',idle_t,idle)

walk_t=np.linspace(0,1.2,17)
walk=[]
for t in walk_t:
    ph=TAU*t/1.2
    kneeL=max(0.,-math.sin(ph))*0.35
    kneeR=max(0.,math.sin(ph))*0.35
    walk.append({
      'Hips':Q([0,1,0],.035*math.sin(2*ph)),
      'Spine':Q([1,0,0],.036+0.010*math.sin(2*ph)),
      'Chest':Q([0,1,0],-.045*math.sin(ph)),
      'Head':Q([0,1,0],.018*math.sin(ph)),
      'Thigh_L':Q([1,0,0],.38*math.sin(ph)),
      'Shin_L':Q([1,0,0],kneeL),
      'Foot_L':Q([1,0,0],-.18*math.sin(ph)-kneeL*.3),
      'Thigh_R':Q([1,0,0],-.38*math.sin(ph)),
      'Shin_R':Q([1,0,0],kneeR),
      'Foot_R':Q([1,0,0],.18*math.sin(ph)-kneeR*.3),
      'UpperArm_L':Q([1,0,0],-.28*math.sin(ph)),
      'Forearm_L':Q([1,0,0],-.055),
      'UpperArm_R':Q([1,0,0],.28*math.sin(ph)),
      'Forearm_R':Q([1,0,0],-.055)
    })
animation('Walk-loop',walk_t,walk)

w.obj['nodes'][0]['extras']={
 'asset':'WWII German Infantry 1943 (historically inspired game character)',
 'unit':'metres','forward':'-Z','up':'+Y',
 'details':'Late-war field uniform / M40 helmet / webbing / Kar98k; no political insignia',
 'intended_engine':'Godot 4',
 'components':'Soldier, Gear, Rifle',
 'license':'Procedurally generated original asset, available for reuse and modification'
}
path=os.path.join(OUT_DIR,'wwii_german_infantry_1943.glb')
w.dump(path)
print('EXPORTED',path,os.path.getsize(path),'bytes')
print('GEOMETRY',sum(len(p.v) for p in pieces),'vertices',sum(len(p.f) for p in pieces),'triangles',len(pieces),'components')
print('SKIN',len(JOINTS),'bones ANIMATIONS', [a['name'] for a in w.obj['animations']])
print('PRIMITIVES',len(summary),'MESHES',len(w.obj['meshes']))

# Export JSON diagnostics for optional inspection
with open(os.path.join(OUT_DIR,'wwii_german_infantry_manifest.json'),'w') as f:
    json.dump({'name':'WWII German Infantryman 1943','vertices':sum(len(p.v) for p in pieces),
        'triangles':sum(len(p.f) for p in pieces),'bones':list(JOINTS),
        'animations':[a['name'] for a in w.obj['animations']],
        'mesh_parts':summary,'file':os.path.basename(path),
        'texture_size':512,'texture_materials':list(MATERIALS)},f,indent=2)

# Optional offscreen preview using VTK EGL; texture-free, colored based on material
if os.environ.get('SOLDIER_PREVIEW','1')!='0':
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    renderer=vtk.vtkRenderer()
    renderer.SetBackground(.78,.80,.82)
    renderer.SetBackground2(.95,.96,.98)
    renderer.GradientBackgroundOn()
    for p in pieces:
        points=vtk.vtkPoints();points.SetData(numpy_to_vtk(p.v.astype(np.float32)))
        cells=vtk.vtkCellArray()
        f=np.ascontiguousarray(np.column_stack((np.full(len(p.f),3),p.f)).reshape(-1),dtype=np.int64)
        cells.SetCells(len(p.f),numpy_to_vtkIdTypeArray(f,deep=True))
        poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells)
        # Match interpolated vertex normals in the exported GLB, not flat-lit polygons.
        poly.GetPointData().SetNormals(numpy_to_vtk(normals(p.v,p.f),deep=True))
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly)
        actor=vtk.vtkActor();actor.SetMapper(mapper)
        color=np.array(COL[p.mat])/255.
        actor.GetProperty().SetColor(*color.tolist())
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetSpecular(.17 if p.mat in ['helmet','steel','silver'] else .06)
        actor.GetProperty().SetSpecularPower(23)
        actor.GetProperty().SetBackfaceCulling(False)
        renderer.AddActor(actor)
    renderer.SetUseDepthPeeling(False)
    renwin=vtk.vtkRenderWindow();renwin.SetOffScreenRendering(1)
    renwin.SetSize(960,1280);renwin.SetMultiSamples(4)
    renwin.AddRenderer(renderer)
    renderer.AutomaticLightCreationOn()
    cam=renderer.GetActiveCamera()
    cam.SetFocalPoint(0,1.06,0)
    for name,position in [
      ('front',(1.15,1.58,-4.8)),
      ('three_quarter',(3.25,1.63,-4.0)),
      ('back',(1.4,1.58,4.8))]:
        cam.SetPosition(*position);cam.SetViewUp(0,1,0);cam.SetClippingRange(.1,20)
        cam.ParallelProjectionOn();cam.SetParallelScale(1.14)
        renwin.Render()
        filt=vtk.vtkWindowToImageFilter();filt.SetInput(renwin);filt.SetInputBufferTypeToRGB();filt.ReadFrontBufferOff();filt.Update()
        writer=vtk.vtkPNGWriter();writer.SetInputConnection(filt.GetOutputPort())
        out=os.path.join(OUT_DIR,'wwii_german_infantry_'+name+'.png')
        writer.SetFileName(out);writer.Write()
        print('PREVIEW',out)
