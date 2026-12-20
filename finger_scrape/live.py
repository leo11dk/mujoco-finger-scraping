"""Native passive viewer only. The XML and offline trials contain physical drives only."""
from queue import SimpleQueue
from time import perf_counter, sleep

import mujoco as mj
import mujoco.viewer
import numpy as np
from motion import schedule
from experiment import Contacts
from model import STEP, K_BOUNDS, build, settle, reference_length


class Control:
    def __init__(self, c, mode, manual=False):
        self.flex = mode == 'tendon'
        self.inputs = schedule(c, mode, STEP)[:-1]
        self.n = self.inputs.shape[1]
        self.preset = 0
        self.presets = []
        if self.flex:
            base = np.array(c['k_Nm_per_rad'])
            self.presets.append(base)
            for factor in (c['soft_factor'],c['stiff_factor']):
                for i in range(3):
                    k = base.copy()
                    k[i] = np.clip(k[i]*factor, *K_BOUNDS)
                    self.presets.append(k)
        self.auto = not manual
        self.start = 0.
        self.last = np.zeros(self.n)

    def update(self, m, d, keys=()):
        # The last sync can bring edits made in the native Control panel.
        if not np.allclose(d.ctrl[:len(self.last)], self.last, rtol=0, atol=1e-7):
            self.auto = False
        for key in keys:
            if key == 257:   # Return
                self.auto = not self.auto
                self.start = d.time
            elif key == ord('K') and self.flex:
                self.preset = (self.preset+1) % len(self.presets)
                d.ctrl[1:] = self.presets[self.preset]
        if self.flex:
            if not d.ctrl[1:].any():  # native reset
                d.ctrl[1:] = self.presets[0]
            d.ctrl[1:] = np.clip(d.ctrl[1:], *K_BOUNDS)
            m.jnt_stiffness[:] = d.ctrl[1:]

    def advance(self, m, d, n):
        if self.auto:
            for _ in range(n):
                frame = round((d.time-self.start)/STEP) % len(self.inputs)
                d.ctrl[:self.n] = self.inputs[frame]
                mj.mj_step(m, d)
        else:
            mj.mj_step(m, d, nstep=n)
        self.last[:] = d.ctrl[:len(self.last)]
        mj.mj_forward(m, d)


def overlay(control, m, d, c, probe):
    q = np.degrees(d.qpos)
    top = ('DEMO' if control.auto else 'MANUAL')+'   |   '+('1M TENDON' if control.flex else 'FULLY RIGID')
    tip = d.site('tip').xpos*1000
    fx,fy,fn,_,_,other,_,_=probe.get(m,d)
    info = (f'J1  {q[0]:.1f}    J2  {q[1]:.1f}    J3  {q[2]:.1f}  deg\n'
            f'Tip X / Z   {tip[0]:.1f} / {tip[2]:.1f} mm')
    info += f'\nPad Fn {fn:.3f} N    Fx {fx:+.3f} N    Other {other:.2f} N'
    helptext = 'Enter  demo / manual'
    if control.flex:
        k = m.jnt_stiffness
        actual = (reference_length(c)-d.ten_length[0])*1000
        info += (f'\nk   {k[0]:.3f} / {k[1]:.3f} / {k[2]:.3f} Nm/rad'
                 f'\nPull {d.ctrl[0]:.1f} mm    Shortening {actual:.1f} mm    {d.actuator_force[0]:.2f} N')
        helptext += '     K  spring presets'
    else:
        info += '\nTargets   '+' / '.join(f'{u:.1f}' for u in d.ctrl)+' deg'
    return [(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, top+'\n'+info, ''),
            (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, helptext, '')]


def view(c, mode, manual=False, seconds=None):
    m = build(c, mode, live=True)
    d = settle(m)
    control = Control(c, mode, manual)
    probe = Contacts(m)
    keys = SimpleQueue()
    print('Enter = demo/manual, K = stiffness presets. Right panel > Control.', flush=True)
    with mj.viewer.launch_passive(m, d, key_callback=keys.put,
                                  show_left_ui=True, show_right_ui=True) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.005,0,c['base_height_mm']*.001-.022]
            viewer.cam.distance = .406
            viewer.cam.azimuth, viewer.cam.elevation = 92,-6
        viewer.sync()
        start = last = perf_counter()
        remainder = 0.
        while viewer.is_running():
            now = perf_counter()
            if seconds and now-start>=seconds:
                break
            remainder += min(now-last,.05)
            last = now
            n = int(remainder/STEP)
            if n:
                remainder -= STEP*n
                with viewer.lock():
                    pressed = []
                    while not keys.empty():
                        pressed.append(keys.get_nowait())
                    control.update(m, d, pressed)
                    control.advance(m, d, n)
                    text = overlay(control, m, d, c, probe)
                viewer.set_texts(text)
                viewer.sync()
            sleep(max(.0001, 1/90 - (perf_counter()-now)))
        if seconds:
            print('viewer',mode,'sim time',round(d.time,2),'demo',control.auto,
                  'angles',np.round(np.degrees(d.qpos),2),'pad Fn',round(probe.get(m,d)[2],3),'warnings',d.warning.number)
