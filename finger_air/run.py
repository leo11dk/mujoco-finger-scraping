"""Phase 1 entry point. Launch with ./launch.sh on macOS."""
import argparse
from model import ROOT, config, check_k
from experiment import batch


def main():
    p = argparse.ArgumentParser(description='CAD finger · MuJoCo 4 · Phase 1')
    p.add_argument('--mode', choices=('tendon','rigid'), default='tendon')
    p.add_argument('--k', type=float, nargs=3, metavar=('J1','J2','J3'), help='N m/rad')
    p.add_argument('--peak', type=float, help='1M pull in mm')
    p.add_argument('--manual', action='store_true', help='Start without cycling')
    p.add_argument('--seconds', type=float, help='Auto-close the interactive viewer')
    p.add_argument('--batch', action='store_true', help='Run all presets or one custom 1M trial')
    p.add_argument('--video', action='store_true', help='Regenerate default comparison, including CSV and PNG')
    a = p.parse_args()
    c = config()
    custom = a.k is not None or a.peak is not None
    if custom and (a.mode=='rigid' or a.video):
        p.error('--k and --peak apply only to a single tendon experiment.')
    if a.k is not None:
        c['k_Nm_per_rad'] = check_k(a.k).tolist()
    if a.peak is not None:
        if not 0 <= a.peak <= c['tendon']['max_pull_mm']:
            p.error('Pull is outside the allowed range.')
        c['demo']['peak_mm'] = a.peak
    if a.batch or a.video:
        out = ROOT/'output'
        if custom:
            out /= 'custom'
        runs = batch(c, out, custom=custom)
        if a.video:
            from render import render
            render(c, runs, out)
        print(out)
    else:
        from live import view
        view(c, a.mode, a.manual, a.seconds)


if __name__ == '__main__':
    main()
