#!/usr/bin/env python3
import argparse
from association_core import run
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
run(a.out,smoke=a.smoke)
