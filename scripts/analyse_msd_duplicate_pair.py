"""Read-only characterisation and QC evidence for a linked MSD duplicate group."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from pansegai.evaluation.generalisation import dice_per_case
from audit_msd_task07 import label_morphology, sha256, spacing_from_affine, volume_cm3

def main():
 root=Path("data/raw/Task07_Pancreas"); out=Path("reports/data_audit/msd_task07"); ids=("pancreas_290","pancreas_291")
 ims=[nib.load(root/"imagesTr"/f"{i}.nii.gz") for i in ids]; ms=[nib.load(root/"labelsTr"/f"{i}.nii.gz") for i in ids]
 a,b=[np.asanyarray(x.dataobj) for x in ims]; ma,mb=[np.asanyarray(x.dataobj) for x in ms]; spacing=spacing_from_affine(ims[0].affine)
 result={"classification":"D. unresolved source ambiguity after reasonable local/source-documentation investigation","cases":ids,"image_file_sha256":[sha256(root/"imagesTr"/f"{i}.nii.gz") for i in ids],"image_file_byte_identity":sha256(root/"imagesTr"/f"{ids[0]}.nii.gz")==sha256(root/"imagesTr"/f"{ids[1]}.nii.gz"),"image_array_identity":bool(np.array_equal(a,b)),"shape_identity":ims[0].shape==ims[1].shape,"dtype_identity":str(ims[0].get_data_dtype())==str(ims[1].get_data_dtype()),"affine_identity":bool(np.array_equal(ims[0].affine,ims[1].affine)),"spacing_mm":spacing,"orientation":[list(aff2axcodes(x.affine)) for x in ims],"mask_sha256":[sha256(root/"labelsTr"/f"{i}.nii.gz") for i in ids],"mask_differing_voxels":int(np.count_nonzero(ma!=mb)),"masks":{}}
 for label,name in ((1,"pancreas_label_1"),(2,"tumour_label_2"),(None,"combined_foreground_1_plus_2")):
  x,y=((ma==label),(mb==label)) if label else ((ma>0),(mb>0)); result["masks"][name]={"voxels":[int(x.sum()),int(y.sum())],"volumes_cm3":[volume_cm3(int(x.sum()),spacing),volume_cm3(int(y.sum()),spacing)],"dice":dice_per_case(x,y),"morphology":[label_morphology(ma,label) if label else label_morphology(ma>0,True),label_morphology(mb,label) if label else label_morphology(mb>0,True)]}
 z=np.where((ma>0)|(mb>0))[2]; zs=[int(z[len(z)//2])] if len(z) else [a.shape[2]//2]
 fig,ax=plt.subplots(1,4,figsize=(18,5)); k=zs[0]; lo,hi=np.percentile(a,[1,99]); ax[0].imshow(np.rot90(a[:,:,k]),cmap='gray',vmin=lo,vmax=hi); ax[0].set_title(f'Identical CT, z={k}');
 for axes,mask,title,color in ((ax[1],ma,'mask 290','lime'),(ax[2],mb,'mask 291','magenta')): axes.imshow(np.rot90(a[:,:,k]),cmap='gray',vmin=lo,vmax=hi); axes.contour(np.rot90(mask[:,:,k]==1),[.5],colors=color); axes.contour(np.rot90(mask[:,:,k]==2),[.5],colors='yellow'); axes.set_title(title)
 ax[3].imshow(np.rot90(a[:,:,k]),cmap='gray',vmin=lo,vmax=hi); ax[3].contour(np.rot90(ma[:,:,k]>0),[.5],colors='lime'); ax[3].contour(np.rot90(mb[:,:,k]>0),[.5],colors='magenta'); ax[3].set_title('combined: 290 green / 291 magenta'); [x.axis('off') for x in ax]; fig.savefig(out/'figures/duplicate_pair_290_291.png',dpi=160); plt.close(fig)
 (out/'duplicate_pair_290_291.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
