import numpy as np
from scipy.ndimage import gaussian_filter,binary_erosion,binary_dilation

def tv_probability_refine(prob,weight=0.12,steps=8):
    # Simple probability smoothing comparator, NOT the paper's CMF algorithm.
    p=np.asarray(prob,np.float32).copy()
    for _ in range(steps):
        for c in range(p.shape[0]): p[c]=(1-weight)*p[c]+weight*gaussian_filter(p[c],sigma=.6)
        p=np.clip(p,1e-7,None); p/=p.sum(axis=0,keepdims=True)
    return p

def entropy(prob):
    p=np.clip(prob,1e-8,1)
    return -(p*np.log(p)).sum(axis=0)/np.log(prob.shape[0])

def boundary_band(mask,radius=2):
    m=mask.astype(bool); edge=m ^ binary_erosion(m)
    return binary_dilation(edge,iterations=max(1,int(radius)))

def dynamic_cgbpe(image,prob):
    # All operating parameters are estimated per image/volume, not fixed per dataset.
    image=np.asarray(image,np.float32)
    pred=prob.argmax(axis=0); band=boundary_band(pred>0,2)
    ent=entropy(prob)
    vals=ent[band] if band.any() else ent.ravel()
    ent_thr=float(np.quantile(vals,.65))
    selected=band & (ent>=ent_thr)
    residual=image-gaussian_filter(image,sigma=1.0)
    noise=float(1.4826*np.median(np.abs(residual-np.median(residual))))
    grads=np.gradient(image); grad=np.sqrt(sum(g*g for g in grads))
    conductance=float(np.clip(np.quantile(grad,.75),.025,.4))
    mean_unc=float(ent[selected].mean()) if selected.any() else float(ent.mean())
    strength=float(np.clip((noise/.12)*(.35+.65*mean_unc),.04,.85))
    n_iter=int(np.clip(round(2+18*noise*(.5+mean_unc)),2,20))
    enhanced=image.copy()
    for _ in range(n_iter):
        gs=np.gradient(enhanced); lap=np.zeros_like(enhanced)
        for ax,g in enumerate(gs): lap += np.gradient(g,axis=ax)
        current_grad=np.sqrt(sum(g*g for g in gs))
        edge_weight=np.exp(-(current_grad/(conductance+1e-8))**2)
        enhanced=np.clip(enhanced+(strength/n_iter)*edge_weight*lap,0,1)
    return enhanced,selected,{"noise_sigma":noise,"entropy_threshold":ent_thr,
        "enhancement_strength":strength,"diffusion_iterations":n_iter,
        "conductance":conductance,"selected_fraction":float(selected.mean()),
        "mean_selected_entropy":mean_unc}

def run_cgbpe(model,x,device):
    import torch
    model.eval()
    with torch.no_grad(): p=torch.softmax(model(x.to(device)),1)[0].cpu().numpy()
    image=x[0,0].cpu().numpy()
    enhanced,region,stats=dynamic_cgbpe(image,p)
    xt=torch.from_numpy(enhanced[None,None]).float().to(device)
    with torch.no_grad(): p2=torch.softmax(model(xt),1)[0].cpu().numpy()
    out=p.copy(); out[:,region]=p2[:,region]
    out/=np.maximum(out.sum(axis=0,keepdims=True),1e-8)
    return p,out,stats
