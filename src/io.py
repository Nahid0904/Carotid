from pathlib import Path
import numpy as np
from PIL import Image
import tifffile, nibabel as nib

def read_image(path):
    p=Path(path)
    if ".nii" in p.name.lower():
        obj=nib.load(str(p))
        return np.asarray(obj.get_fdata(dtype=np.float32)), obj.header.get_zooms()[:3], obj.affine
    if p.suffix.lower() in (".tif",".tiff"):
        return tifffile.imread(str(p)).astype(np.float32), None, None
    return np.asarray(Image.open(p).convert("L"),dtype=np.float32),None,None

def read_array(path):
    p=Path(path)
    if p.suffix.lower()==".npy": return np.load(p)
    if p.suffix.lower()==".csv": return np.loadtxt(p,delimiter=",")
    if p.suffix.lower()==".txt": return np.loadtxt(p)
    if p.suffix.lower() in (".tif",".tiff"): return tifffile.imread(str(p))
    if ".nii" in p.name.lower(): return np.asarray(nib.load(str(p)).get_fdata())
    return np.asarray(Image.open(p))
