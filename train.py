import argparse
from src.engine import train
p=argparse.ArgumentParser()
p.add_argument("--manifest",required=True); p.add_argument("--task",choices=["cubs","segthy"],required=True)
p.add_argument("--out",default="runs/model"); p.add_argument("--epochs",type=int,default=100)
p.add_argument("--batch-size",type=int,default=2); p.add_argument("--lr",type=float,default=1e-4)
train(p.parse_args())
