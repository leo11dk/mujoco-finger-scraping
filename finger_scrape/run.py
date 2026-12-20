"""Use ./launch.sh on macOS."""
import argparse
import json
import numpy as np
from model import ROOT, check_k, config
from experiment import batch, load_runs


def main():
    p=argparse.ArgumentParser(description='MuJoCo 4 · phase 2 floor scraping')
    p.add_argument('--mode',choices=['rigid','tendon'],default=None)
    p.add_argument('--k',nargs=3,type=float,metavar=('J1','J2','J3'),help='N m/rad')
    p.add_argument('--peak',type=float,help='Tendon pull in mm')
    p.add_argument('--height',type=float,help='Fixed base height above floor in mm')
    p.add_argument('--mu',type=float,help='Sliding friction coefficient')
    p.add_argument('--manual',action='store_true')
    p.add_argument('--seconds',type=float,help='Auto-close the viewer')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--batch',action='store_true',help='Recompute eight trials or one custom trial')
    group.add_argument('--charts',action='store_true',help='Regenerate charts using saved default data')
    group.add_argument('--video',action='store_true',help='Regenerate movie using saved default data')
    a=p.parse_args()
    c=config()
    if a.mode=='rigid' and (a.k is not None or a.peak is not None):
        p.error('Rigid uses position targets, without a tendon or passive joint springs.')
    if a.k is not None:
        c['k_Nm_per_rad']=check_k(a.k).tolist()
    if a.peak is not None:
        if not 0<=a.peak<=c['tendon']['max_pull_mm']:
            p.error('Pull must be in 0 to 35 mm.')
        c['demo']['peak_mm']=a.peak
    if a.mu is not None:
        if a.mu<0 or not np.isfinite(a.mu):
            p.error('Friction must be finite and nonnegative.')
        c['surface']['friction']=a.mu
    if a.height is not None:
        if not np.isfinite(a.height) or a.height<=0:
            p.error('Base height must be positive and finite.')
        c['base_height_mm']=a.height
    custom=any(v is not None for v in (a.mode,a.k,a.peak,a.mu,a.height))
    out=ROOT/'output'
    if a.charts or a.video:
        if custom:
            p.error('Render the default sweep without extra parameters.')
        saved=json.loads((out/'settings.json').read_text())
        runs=load_runs(saved,out)
        if a.video:
            from render import movie
            movie(saved,runs,out)
        else:
            from charts import charts
            charts(saved,runs,out)
    elif a.batch:
        if custom:
            batch(c,out/'custom',a.mode or 'tendon')
        else:
            batch(c,out)
    else:
        from live import view
        view(c,a.mode or 'tendon',a.manual,a.seconds)


if __name__=='__main__':
    main()
