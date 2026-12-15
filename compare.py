import argparse
from src.engine import compare
p=argparse.ArgumentParser()
p.add_argument("--manifest",required=True); p.add_argument("--task",choices=["cubs","segthy"],required=True)
p.add_argument("--checkpoint",required=True); p.add_argument("--out",default="runs/comparison")
compare(p.parse_args())
