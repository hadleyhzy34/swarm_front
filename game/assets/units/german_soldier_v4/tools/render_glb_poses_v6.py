#!/usr/bin/env python3
"""Offline GLB skinned animation pose screenshot previews, no Godot required."""
import sys, os, math
import numpy as np
import vtk
from PIL import Image,ImageOps,ImageDraw,ImageFont
from upgrade_infantry_glb import load_glb,read_accessor
from upgrade_infantry_glb_v4 import Rig, BONE_NAMES
from upgrade_infantry_glb_v6 import pose_v6 as sample_pose
from upgrade_infantry_glb_v5 import hit_pose, HIT_NAMES
from scipy.spatial.transform import Rotation as R

input_glb=sys.argv[1]
output=sys.argv[2]
names=sys.argv[3:] or ['idle_loop:0','move_loop:.25','run_loop:.25','hunkered_idle_loop:0']
g,raw=load_glb(input_glb);rig=Rig(g)
# Simple 3D preview colors, approximates underlying PBR base tint; not a game screenshot.
def color(m):
    colors={'feldgrau':(91,98,82),'trousers':(94,97,95),'helmet':(79,88,76),
            'canvas':(111,111,82),'leather':(60,47,39),'boot':(43,39,35),
            'steel':(68,72,69),'skin':(192,148,121),'walnut':(102,65,42),
            'silver':(158,153,135),'dark':(41,42,39),'eyes':(171,168,149)}
    return tuple(v/255 for v in colors.get(m.get('name'),(150,150,150)))

# pre-read data (positions, joints, weights are in bind world coordinates)
geo=[]
for mn,mesh in enumerate(g['meshes']):
    for p in mesh['primitives']:
        at=p['attributes'];v=read_accessor(g,raw,at['POSITION']).copy()
        n=read_accessor(g,raw,at['NORMAL']).copy()
        j=read_accessor(g,raw,at['JOINTS_0']).copy()
        w=read_accessor(g,raw,at['WEIGHTS_0']).copy()
        f=read_accessor(g,raw,p['indices']).reshape(-1,3).copy()
        geo.append((v,n,j,w,f,color(g['materials'][p['material']])))
ibm=read_accessor(g,raw,g['skins'][0]['inverseBindMatrices']).copy().reshape(-1,4,4).transpose(0,2,1)

def render(name,u,az):
    p=(hit_pose(rig,name,u) if name in HIT_NAMES else sample_pose(rig,name,u));world=rig.fk(p)
    actors=[]
    rend=vtk.vtkRenderer();rend.SetBackground(0.91,0.92,0.91)
    for v,n,j,w,f,c in geo:
        vv=np.zeros_like(v,dtype=np.float32)
        for k in range(4):
            indices=j[:,k]
            for i in np.unique(indices):
                mask=indices==i
                if np.all(w[mask,k]==0):continue
                bone=BONE_NAMES[int(i)]
                pos,rot=world[bone]
                transformed=rot.apply(v[mask]+ibm[i,:3,3])+pos
                vv[mask]+=transformed.astype(np.float32)*w[mask,k,None]
        pts=vtk.vtkPoints()
        pts.SetDataTypeToFloat()
        for x in vv:pts.InsertNextPoint(float(x[0]),float(x[1]),float(x[2]))
        pol=vtk.vtkCellArray()
        for tri in f:
            pol.InsertNextCell(3)
            for i in tri:pol.InsertCellPoint(int(i))
        pd=vtk.vtkPolyData();pd.SetPoints(pts);pd.SetPolys(pol)
        norms=vtk.vtkPolyDataNormals();norms.SetInputData(pd);norms.SetFeatureAngle(75);norms.ConsistencyOn();norms.AutoOrientNormalsOff();norms.Update()
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(norms.GetOutputPort())
        act=vtk.vtkActor();act.SetMapper(mapper)
        act.GetProperty().SetColor(*c);act.GetProperty().SetAmbient(.34);act.GetProperty().SetDiffuse(.7);act.GetProperty().SetSpecular(.08)
        act.GetProperty().SetBackfaceCulling(False)
        rend.AddActor(act)
    # Grid floor subtle
    plane=vtk.vtkPlaneSource();plane.SetOrigin(-2,-.015,-2);plane.SetPoint1(2,-.015,-2);plane.SetPoint2(-2,-.015,2)
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(plane.GetOutputPort())
    floor=vtk.vtkActor();floor.SetMapper(mapper);floor.GetProperty().SetColor(.72,.77,.73);floor.GetProperty().SetOpacity(.4)
    rend.AddActor(floor)
    camera=rend.GetActiveCamera()
    if az=='front':camera.SetPosition(0.0,1.48,-3.8)
    elif az=='side': camera.SetPosition(3.8,1.55,-.1)
    elif az=='rear':camera.SetPosition(0,1.6,3.7)
    else:camera.SetPosition(2.7,1.7,-3.2)
    camera.SetFocalPoint(0,1.02,0);camera.SetViewUp(0,1,0);camera.SetViewAngle(36.)
    renwin=vtk.vtkRenderWindow();renwin.SetOffScreenRendering(1);renwin.SetSize(480,600);renwin.AddRenderer(rend)
    renwin.Render()
    window=vtk.vtkWindowToImageFilter();window.SetInput(renwin);window.Update()
    from vtk.util.numpy_support import vtk_to_numpy
    arr=vtk_to_numpy(window.GetOutput().GetPointData().GetScalars()).reshape(600,480,-1)
    im=Image.fromarray(arr[::-1,:,:3].copy(),'RGB')
    del renwin
    return im

items=[]
for spec in names:
    kind,rat,az=(spec.split(':')+['front'])[:3]
    u=float(rat)
    im=render(kind,u,az)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,480,42),fill=(30,36,34))
    d.text((14,12),f'{kind} · {az} · t={u:.2f}',fill=(248,247,242))
    items.append(im)
numcol=min(4,len(items));rows=int(math.ceil(len(items)/numcol));canvas=Image.new('RGB',(numcol*480,rows*600),(255,255,255))
for i,im in enumerate(items):canvas.paste(im,((i%numcol)*480,(i//numcol)*600))
canvas.save(output,quality=87)
print('Rendered',output)
