import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
def binary_metrics(pred,gt,spacing=None):
    a=np.asarray(pred,bool); b=np.asarray(gt,bool)
    den=a.sum()+b.sum(); inter=(a&b).sum()
    dice=1. if den==0 else 2*inter/den
    union=(a|b).sum(); iou=1. if union==0 else inter/union
    out={"dice":float(dice),"iou":float(iou)}
    if not a.any() or not b.any():
        out.update(assd=np.nan,hd95=np.nan,surface_dice_1mm=np.nan); return out
    sa=a ^ binary_erosion(a); sb=b ^ binary_erosion(b)
    dtb=distance_transform_edt(~sb,sampling=spacing)
    dta=distance_transform_edt(~sa,sampling=spacing)
    da=dtb[sa]; db=dta[sb]; ds=np.r_[da,db]
    out["assd"]=float((da.sum()+db.sum())/(len(da)+len(db)))
    out["hd95"]=float(np.percentile(ds,95))
    out["surface_dice_1mm"]=float(((da<=1).sum()+(db<=1).sum())/len(ds))
    return out
