from pathlib import Path
import numpy as np, torch, pandas as pd
from tqdm import tqdm
from .datasets import CarotidDataset
from .models import UNet
from .refinement import tv_probability_refine,run_cgbpe,dynamic_cgbpe
from .metrics import binary_metrics

def _pad_collate(batch):
    xs, ys, cases, sps = zip(*batch)
    if len(xs) == 1 or len({x.shape for x in xs}) == 1:
        return torch.stack(xs, 0), torch.stack(ys, 0), list(cases), list(zip(*sps))
    ndim = xs[0].ndim - 1
    max_dims = [max(x.shape[d + 1] for x in xs) for d in range(ndim)]
    pxs, pys = [], []
    for x, y in zip(xs, ys):
        pads = []
        for d in reversed(range(ndim)):
            pads.extend([0, max_dims[d] - x.shape[d + 1]])
        pxs.append(torch.nn.functional.pad(x, pads, value=0.0))
        pys.append(torch.nn.functional.pad(y, pads, value=-100))
    return torch.stack(pxs, 0), torch.stack(pys, 0), list(cases), list(zip(*sps))

def make_model(task,device):
    return UNet(dim=2 if task=="cubs" else 3).to(device)

def train(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr=CarotidDataset(args.manifest,args.task,"train")
    va=CarotidDataset(args.manifest,args.task,"val")
    model=make_model(args.task,device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    loss_fn=torch.nn.CrossEntropyLoss(ignore_index=-100)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); best=-1
    for ep in range(args.epochs):
        model.train(); losses=[]
        loader=torch.utils.data.DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=_pad_collate)
        for x,y,_,_ in tqdm(loader,leave=False):
            x=x.to(device); y=y[:,0].long().to(device)
            opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        model.eval(); scores=[]
        with torch.no_grad():
            for x,y,_,_ in torch.utils.data.DataLoader(va,batch_size=1,shuffle=False):
                p=torch.softmax(model(x.to(device)),1)[0,1].cpu().numpy()
                scores.append(binary_metrics(p>.5,y[0,0].numpy())["dice"])
        vd=float(np.mean(scores))
        print(f"epoch {ep+1}/{args.epochs} loss={np.mean(losses):.5f} val_dice={vd:.4f}", flush=True)
        if vd>best:
            best=float(vd); torch.save({"model":model.state_dict(),"task":args.task,"epoch":ep+1,"val_dice":best},out/"best.pt")
    print("Best validation Dice",best, flush=True)

def compare(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=CarotidDataset(args.manifest,args.task,"test")
    model=make_model(args.task,device)
    ck=torch.load(args.checkpoint,map_location=device); model.load_state_dict(ck["model"]); model.eval()
    rows=[]
    for x,y,case,sp in tqdm(torch.utils.data.DataLoader(ds,batch_size=1,shuffle=False)):
        x=x.to(device); gt=y[0,0].numpy().astype(bool)
        with torch.no_grad(): p=torch.softmax(model(x),1)[0].cpu().numpy()
        base=p.argmax(0)>0
        pref=tv_probability_refine(p); tv=pref.argmax(0)>0
        _,pc,st=run_cgbpe(model,x,device); cgb=pc.argmax(0)>0
        enh,region,st2=dynamic_cgbpe(x[0,0].cpu().numpy(),pref)
        xt=torch.from_numpy(enh[None,None]).float().to(device)
        with torch.no_grad(): p2=torch.softmax(model(xt),1)[0].cpu().numpy()
        pref[:,region]=p2[:,region]; pref/=np.maximum(pref.sum(0,keepdims=True),1e-8)
        combo=pref.argmax(0)>0
        spacing=None
        if sp is not None:
            # Default DataLoader collates a tuple of spacing scalars into a list of tensors.
            # These values are in array-axis order; verify NIfTI orientation before interpreting mm.
            spacing=tuple(float(v[0]) for v in sp)
        for name,mask,stats in [("baseline",base,{}),("baseline_tv",tv,{}),
             ("baseline_dynamic_cgbpe",cgb,st),("tv_plus_dynamic_cgbpe",combo,st2)]:
            m=binary_metrics(mask,gt,spacing)
            rows.append({"case_id":case[0],"method":name,**m,**stats})
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows); df.to_csv(out/"per_case_metrics.csv",index=False)
    print(df.groupby("method").mean(numeric_only=True).to_string())
