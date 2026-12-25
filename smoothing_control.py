"""Is the new reconstruction's gain just smoother maps? Blur both sides equally and compare; pooled over four windows, paired block bootstrap (256 px)."""
import numpy as np, tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter as gf
W=['w058a','w058b','w060a','w060b']; B=256; rng=np.random.default_rng(0)
def a(h): return ((np.cumsum(h[0])-h[0]/2)*h[1]).sum()/(h[0].sum()*h[1].sum())
lab={n:(np.load(f'render/{n}-inklabels.npy')>127,np.load(f'render/{n}-mask.npy')>0) for n in W}
def hist(m,n):
    L,M=lab[n]; q=np.clip(np.rint(m*4),0,1023).astype(int)
    return np.array([[np.bincount(q[s][M[s]&c[s]],minlength=1024) for c in(~L,L)] for i in range(0,M.shape[0],B) for j in range(0,M.shape[1],B) for s in [np.s_[i:i+B,j:j+B]] if M[s].any()])
rd=lambda n,v,m:tifffile.imread(f'maps/{n}-{v}-{m}.tif').astype(np.float32)
D={}
for m in('rv3','tta','rv4'):
    for s in(0,4,8,12,16,24):
        H={v:{n:hist(gf(rd(n,v,m),s) if s else rd(n,v,m),n) for n in W} for v in('old','vctomo')}
        for n in W: D.setdefault(n,rng.integers(0,len(H['old'][n]),(1000,len(H['old'][n]))))
        p={v:[a(H[v][n].sum(0)) for n in W] for v in H}
        d=[np.mean([a(H['vctomo'][n][D[n][t]].sum(0))-a(H['old'][n][D[n][t]].sum(0)) for n in W]) for t in range(1000)]
        print(f'{m} blur {s:2d}: old {np.mean(p["old"]):.4f} new {np.mean(p["vctomo"]):.4f} gain {np.mean(p["vctomo"])-np.mean(p["old"]):+.4f} [{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}] windows up {sum(y>x for x,y in zip(p["old"],p["vctomo"]))}/4')
S=768; cols=[('Reader v3, old scan','old-rv3'),('Reader v3, new recon','vctomo-rv3'),('Reader v4, old scan','old-rv4'),('Reader v4, new recon','vctomo-rv4')]
im=Image.new('L',(5*388+8,4*388+34),50); d=ImageDraw.Draw(im)
for r,n in enumerate(W):
    L,M=lab[n]; I=np.pad(M.astype(int).cumsum(0).cumsum(1),((1,0),(1,0))); t=I[S:,S:]-I[:-S,S:]-I[S:,:-S]+I[:-S,:-S]; y,x=np.unravel_index(t.argmax(),t.shape); w=np.s_[y:y+S,x:x+S]
    P=[]
    for _,k in cols:
        m=tifffile.imread(f'maps/{n}-{k}.tif').astype(float); lo,hi=np.percentile(m[M],[50,99.5]); P.append(np.clip((m[w]-lo)/(hi-lo),0,1)*255)
    P.append(L[w]*255.)
    for c,q in enumerate(P): im.paste(Image.fromarray(np.uint8(q)).resize((380,380)),(8+c*388,34+r*388))
for c,t in enumerate([k[0] for k in cols]+['human labels']): d.text((12+c*388,12),t,fill=255)
im.save('figure.png')
