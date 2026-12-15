import numpy as np
from scipy.ndimage import gaussian_filter

def normalize_image(x):
    x=np.asarray(x,np.float32); good=np.isfinite(x)
    if not good.any(): raise ValueError("No finite image voxels.")
    lo,hi=np.percentile(x[good],[1,99])
    if hi<=lo: return np.zeros_like(x)
    y=np.clip((x-lo)/(hi-lo),0,1); y[~good]=0
    return y.astype(np.float32)

def contour_to_mask(points,shape):
    from skimage.draw import polygon
    pts=np.asarray(points)
    if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3:
        raise ValueError("Expected N x 2 contour points in (x,y) order.")
    rr,cc=polygon(pts[:,1],pts[:,0],shape=shape)
    out=np.zeros(shape,bool); out[rr,cc]=True
    return out

def is_open_x_polyline(points):
    pts=np.asarray(points)
    if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<2: return False
    dx=np.diff(pts[:,0])
    return bool(np.all(dx>=0) or np.all(dx<=0))

def wall_from_open_contours(li_points,ma_points,shape):
    from skimage.draw import polygon
    li=np.asarray(li_points,dtype=np.float64)
    ma=np.asarray(ma_points,dtype=np.float64)
    if li.ndim!=2 or li.shape[1]!=2 or len(li)<2:
        raise ValueError("Expected N x 2 LI contour points in (x,y) order.")
    if ma.ndim!=2 or ma.shape[1]!=2 or len(ma)<2:
        raise ValueError("Expected N x 2 MA contour points in (x,y) order.")
    if li[-1,0]<li[0,0]: li=li[::-1]
    if ma[-1,0]<ma[0,0]: ma=ma[::-1]
    poly=np.vstack([li,ma[::-1]])
    rr,cc=polygon(poly[:,1],poly[:,0],shape=shape)
    out=np.zeros(shape,bool); out[rr,cc]=True
    return out

def wall_from_boundaries(li,ma):
    li=np.asarray(li,bool); ma=np.asarray(ma,bool)
    if li.shape!=ma.shape: raise ValueError("LI/MA shapes differ.")
    if np.mean(li & ~ma)>0.02: raise ValueError("LI not nested inside MA; check contour convention.")
    return ma & ~li

def estimate_noise(x):
    r=x-gaussian_filter(x,sigma=1)
    return float(1.4826*np.median(np.abs(r-np.median(r))))
