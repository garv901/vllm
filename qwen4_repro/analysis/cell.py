"""One-line summary of an aiperf artifact directory. Usage: cell.py DIR"""
import json, sys
from metrics import point
p = point(sys.argv[1])
print(" ".join(f"{k}={v:.4g}" for k, v in p.items() if isinstance(v, (int, float))))
