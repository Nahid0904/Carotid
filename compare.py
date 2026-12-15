import argparse
from src.engine import compare
p=argparse.ArgumentParser()
p.add_argument("--manifest",required=True); p.add_argument("--task",choices=["cubs","ar_plaqsegm1","segthy"],required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", default="runs/comparison")
p.add_argument("--max-cases", type=int, default=0)
compare(p.parse_args())
