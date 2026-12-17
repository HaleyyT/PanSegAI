from pathlib import Path
import hashlib
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion,distance_transform_edt

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def hd95(a,b,spacing):
    if not a.any() and not b.any():return 0.0
    if not a.any() or not b.any():return None
    u=a|b;ss=[]
    for ax in range(3):
        v=np.flatnonzero(u.any(axis=tuple(i for i in range(3) if i!=ax)))
        ss.append(slice(max(0,int(v[0])-1),min(a.shape[ax],int(v[-1])+2)))
    a=a[tuple(ss)];b=b[tuple(ss)];sa=a^binary_erosion(a);sb=b^binary_erosion(b)
    return float(np.percentile(np.concatenate([distance_transform_edt(~sb,sampling=spacing)[sa],distance_transform_edt(~sa,sampling=spacing)[sb]]),95))

def score(pp,rp):
    p=nib.load(pp);r=nib.load(rp)
    require(p.shape==r.shape and len(r.shape)==3,'shape mismatch: '+str(pp))
    require(np.allclose(p.affine,r.affine,atol=1e-4,rtol=0),'affine mismatch: '+str(pp)+'; requires explicit frozen geometry policy review, no automatic resampling')
    pa=np.asanyarray(p.dataobj);ra=np.asanyarray(r.dataobj)
    require(np.isfinite(pa).all() and np.isfinite(ra).all(),'nonfinite image')
    require(set(np.unique(pa)).issubset({0,1}) and set(np.unique(ra)).issubset({0,1}),'nonbinary image')
    a=pa>0;b=ra>0;tp=int((a&b).sum());fp=int((a&~b).sum());fn=int((~a&b).sum());den=2*tp+fp+fn
    spacing=np.linalg.norm(r.affine[:3,:3],axis=0);dirs=r.affine[:3,:3]/spacing
    require(np.max(np.abs(dirs.T@dirs-np.eye(3)))<1e-4,'nonorthogonal affine needs physical-surface evaluator')
    require(r.header.get_xyzt_units()[0] in ('mm','unknown'),'unsupported spatial units')
    ml=abs(np.linalg.det(r.affine[:3,:3]))/1000
    return {'dice':2*tp/den if den else 1.0,'iou':tp/(tp+fp+fn) if tp+fp+fn else 1.0,'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,'hd95_mm':hd95(a,b,tuple(spacing)),'false_positive_ml':fp*ml,'false_negative_ml':fn*ml,'prediction_empty':not bool(a.any()),'prediction_sha256':sha(pp),'reference_sha256':sha(rp),'spatial_units_header':r.header.get_xyzt_units()[0]}

def summarise(rows):
    out={'n':len(rows),'empty_predictions':sum(r['prediction_empty'] for r in rows)}
    for key in ['dice','iou','recall','precision','hd95_mm','false_positive_ml','false_negative_ml']:
        vals=[r[key] for r in rows if r[key] is not None]
        out[key]={'mean':float(np.mean(vals)) if vals else None,'median':float(np.median(vals)) if vals else None,'defined_n':len(vals),'undefined_n':len(rows)-len(vals),'min':float(np.min(vals)) if vals else None,'max':float(np.max(vals)) if vals else None,'q05_q25_q75_q95':np.quantile(vals,[.05,.25,.75,.95]).tolist() if vals else None}
    return out
