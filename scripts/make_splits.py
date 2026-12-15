import argparse,pandas as pd
from sklearn.model_selection import GroupShuffleSplit
p=argparse.ArgumentParser()
p.add_argument("--manifest",required=True); p.add_argument("--out",required=True); p.add_argument("--seed",type=int,default=42)
a=p.parse_args(); d=pd.read_csv(a.manifest)
if "subject_id" not in d: raise ValueError("subject_id required for leakage-safe split")
if "split" in d and d.split.notna().all():
    d.to_csv(a.out,index=False); print("Preserved existing split"); raise SystemExit
g=d.subject_id.astype(str).values
s=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=a.seed)
it,ie=next(s.split(d,groups=g)); tv=d.iloc[it].copy(); te=d.iloc[ie].copy()
s2=GroupShuffleSplit(n_splits=1,test_size=.1875,random_state=a.seed)
itr,iv=next(s2.split(tv,groups=tv.subject_id.astype(str)))
tv["split"]="train"; tv.iloc[iv,tv.columns.get_loc("split")]="val"; te["split"]="test"
o=pd.concat([tv,te]).sort_index(); o.to_csv(a.out,index=False)
print(o.groupby("split").agg(cases=("case_id","count"),subjects=("subject_id","nunique")))
