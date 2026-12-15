import argparse
from src.engine import train

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True)
p.add_argument("--task", choices=["cubs", "ar_plaqsegm1", "segthy"], required=True)
p.add_argument("--out", default="runs/model")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--max-steps-per-epoch", type=int, default=0)
p.add_argument("--max-val-cases", type=int, default=0)
train(p.parse_args())
