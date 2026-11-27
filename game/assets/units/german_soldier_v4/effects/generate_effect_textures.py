"""Original royalty-free procedural RGBA particle sprites for Godot v5."""
from PIL import Image
from scipy.ndimage import gaussian_filter
import numpy as np
from pathlib import Path
out=Path(__file__).parent
rng=np.random.default_rng(83417)
n=256
y,x=np.mgrid[:n,:n].astype(float);x=(x+0.5-n/2)/(n*.5);y=(y+0.5-n/2)/(n*.5)
r=np.sqrt(x*x+y*y)
base=np.zeros((n,n),float)
for i in range(18):
 cx,cy=rng.uniform(-.36,.36,2)
 sx,sy=rng.uniform(.17,.43,2)
 a=rng.uniform(.2,1.5)
 base+=a*np.exp(-.5*((x-cx)**2/sx**2+(y-cy)**2/sy**2))
base/=max(1e-6,base.max());noise=gaussian_filter(rng.random((n,n)),2)
noise=(noise-noise.min())/(noise.max()-noise.min());
alpha=np.power(np.clip(base*.78+.18*noise-.08,0,1),1.6)*np.clip((1.03-r)*5,0,1)
img=np.zeros((n,n,4),np.uint8)
img[...,0]=213;img[...,1]=214;img[...,2]=209;img[...,3]=np.uint8(np.clip(alpha*.87,0,1)*255)
Image.fromarray(img,'RGBA').save(out/'muzzle_smoke.png')
# A focused burst with rough, irregular edge, colored by the particle material.
alpha2=np.power(np.clip(1-r/0.8,0,1),.72)*np.clip(base*.6+noise*.4,0,1)
img[...,0]=255;img[...,1]=255;img[...,2]=250;img[...,3]=np.uint8(np.clip(alpha2*.93,0,1)*255)
Image.fromarray(img,'RGBA').save(out/'impact_dust.png')
print('Created 2 rgba particle textures')
