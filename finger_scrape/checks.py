"""Perturb fixture height and halve the integration step for selected runs."""
import csv
from model import ROOT, STEP, config
from experiment import run, summarize, variants


def check():
    c=config()
    h0=c['base_height_mm']
    fields=['Fn_peak_N','Fn_loaded_mean_N','Ft_loaded_mean_N','slip_left_mm','first_load_s']
    out=ROOT/'output'
    out.mkdir(exist_ok=True)
    with (out/'height_check.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['base_height_mm','case',*fields])
        for height in (h0-.5,h0,h0+.5):
            c['base_height_mm']=height
            for name in ('reference','stiff_J1'):
                trial=run(c,'tendon',variants(c)[name])
                a=summarize(c,name,trial)
                writer.writerow([height,name,*[a[k] for k in fields]])
    c['base_height_mm']=h0
    with (out/'timestep_check.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['timestep_s','case',*fields])
        for name,k in {'rigid':None,**variants(c)}.items():
            for dt in (STEP,STEP/2):
                trial=run(c,'rigid' if name=='rigid' else 'tendon',k,dt)
                a=summarize(c,name,trial)
                writer.writerow([dt,name,*[a[k] for k in fields]])
            print('Validated',name,flush=True)


if __name__=='__main__':
    check()
