from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from .io import read_image,read_array
from .preprocess import normalize_image,contour_to_mask,wall_from_boundaries,is_open_x_polyline,wall_from_open_contours

def _to_2d_grayscale(x):
    x=np.squeeze(x)
    if x.ndim==3 and x.shape[-1] in (3,4):
        x=0.299*x[...,0]+0.587*x[...,1]+0.114*x[...,2]
    elif x.ndim==3 and x.shape[0] in (3,4):
        x=0.299*x[0]+0.587*x[1]+0.114*x[2]
    if x.ndim!=2: raise ValueError(f"CUBS expects 2D image, got {x.shape}")
    return x

def _parse_spacing_mm(val):
    s=str(val).strip()
    try:
        return float(s)
    except ValueError:
        p=Path(s)
        if p.is_file():
            return float(p.read_text(encoding="utf-8").strip().split()[0])
        raise ValueError(f"Invalid pixel_spacing_mm value or file path: {s}")

def load_cubs(row):
    x,_,_=_to_2d_grayscale(read_image(row.image)[0]),None,None
    x=normalize_image(x)
    if hasattr(row,"wall_mask") and pd.notna(row.wall_mask) and str(row.wall_mask).strip():
        y=read_array(row.wall_mask)>0
    else:
        li_pts=read_array(row.li_contour)
        ma_pts=read_array(row.ma_contour)
        if is_open_x_polyline(li_pts) and is_open_x_polyline(ma_pts):
            y=wall_from_open_contours(li_pts,ma_pts,x.shape)
        else:
            li=contour_to_mask(li_pts,x.shape)
            ma=contour_to_mask(ma_pts,x.shape)
            y=wall_from_boundaries(li,ma)
    if y.shape!=x.shape: raise ValueError("CUBS image/mask shape mismatch.")
    spacing = None
    if hasattr(row,"pixel_spacing_mm") and pd.notna(row.pixel_spacing_mm) and str(row.pixel_spacing_mm).strip():
        px=_parse_spacing_mm(row.pixel_spacing_mm)
        spacing = (px, px)
    return x[None],y.astype(np.int64)[None],spacing

def load_ar_plaqsegm1(row):
    x=_to_2d_grayscale(read_image(row.image)[0])
    x=normalize_image(x)
    m=np.squeeze(read_array(row.wall_mask))
    if m.ndim==3:
        m=m[...,:3].max(axis=-1)
    y=(m>0).astype(np.int64)
    if y.shape!=x.shape: raise ValueError(f"Ar-PlaqSegm1 image/mask shape mismatch: {x.shape} vs {y.shape}")
    return x[None],y[None],None

def load_segthy(row):
    x,spacing,_=read_image(row.image); y,_,_=read_image(row.label)
    x=np.squeeze(x); y=np.squeeze(y)
    if x.ndim!=3 or y.ndim!=3: raise ValueError("SegThy expects 3D NIfTI volumes.")
    if x.shape!=y.shape: raise ValueError(f"Grid mismatch {x.shape} vs {y.shape}; resample explicitly.")
    x=normalize_image(x)
    if hasattr(row,"label_id") and pd.notna(row.label_id) and str(row.label_id).strip():
        raw_ids=str(row.label_id).replace(";",",").split(",")
        label_ids=[int(float(v.strip())) for v in raw_ids if v.strip()]
    else:
        label_ids=[1]
    y=np.isin(np.rint(y).astype(np.int64),label_ids).astype(np.int64)
    if spacing is not None:
        spacing=tuple(float(v) for v in spacing)
    if all(hasattr(row,c) and pd.notna(getattr(row,c)) and str(getattr(row,c)).strip() for c in ("spacing_x_mm","spacing_y_mm","spacing_z_mm")):
        spacing=(float(row.spacing_x_mm),float(row.spacing_y_mm),float(row.spacing_z_mm))
    return x[None],y[None],spacing

class CarotidDataset(Dataset):
    def __init__(self,manifest,task,split):
        self.df=pd.read_csv(manifest)
        self.df=self.df[self.df.split.astype(str)==split].reset_index(drop=True)
        self.task=task
        if self.df.empty: raise ValueError(f"No cases in {split} split.")
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]
        if self.task=="cubs": x,y,sp=load_cubs(row)
        elif self.task=="ar_plaqsegm1": x,y,sp=load_ar_plaqsegm1(row)
        else: x,y,sp=load_segthy(row)
        if sp is None:
            sp = (1.0, 1.0) if self.task in ("cubs", "ar_plaqsegm1") else (1.0, 1.0, 1.0)
        return torch.from_numpy(x),torch.from_numpy(y).long(),str(row.case_id),sp
