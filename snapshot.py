"""Replay a saved position in MuJoCo's offscreen renderer. Geometry comes from MJCF."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from PIL import Image

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'finger_scrape'))
from model import build
from experiment import variants

def photograph(name='reference',time=2.8,view=0):
    import json
    settings=json.loads((base/'finger_scrape'/'output'/'settings.json').read_text())
    m=build(settings,'rigid') if name=='rigid' else build(settings,'tendon',variants(settings)[name])
    d=mj.MjData(m)
    with np.load(base/'finger_scrape'/'output'/f'{name}.npz') as arr:
        i=np.argmin(abs(arr['time_s']-time))
        d.qpos[:]=np.radians([arr[f'J{j}_deg'][i] for j in (1,2,3)])
        print(name,time,'q', np.degrees(d.qpos).round(2), 'Fn',arr['Fn_N'][i], 'Fx',arr['Fx_N'][i],'tip',arr['tip_x_mm'][i],arr['tip_z_mm'][i])
    mj.mj_forward(m,d)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=([-.012,0,.050],[.026,0,.037],[-.008,0,.049])[view]
    cam.distance=(.31,.224,.302)[view]
    cam.elevation=(-19,-10,-9)[view]
    cam.azimuth=(115,83,82)[view]
    with mj.Renderer(m,height=824,width=1440) as ren:
        ren.update_scene(d,camera=cam)
        im=Image.fromarray(ren.render())
    return im

if __name__=='__main__':
    dest=base/'docs'/'figures'
    dest.mkdir(parents=True,exist_ok=True)
    photograph(view=2).save(dest/'profile.png')
