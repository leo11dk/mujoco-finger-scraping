"""Matched free-air trials with a common clock, initial gravity settling and 200 Hz logging."""
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from model import ROOT, STEP, build, check_k, export_models, reference_length, settle

HZ = 200
STRIDE = round(1 / (HZ * STEP))


def phases(c):
    return np.cumsum([c['demo'][s+'_s'] for s in ('rest', 'pull', 'hold', 'release', 'end')])


def command(t, edges, peak):
    a, b, c, d, _ = edges
    if t < a or t >= d:
        return peak * 0
    if t >= b and t < c:
        return peak
    u = (t-a)/(b-a) if t < b else (d-t)/(d-c)
    return peak*(u*u*u*(10 + u*(-15+6*u)))


def amplitude(c, mode):
    return np.array(c['rigid']['target_deg'] if mode=='rigid' else [c['demo']['peak_mm']], float)


def variants(c):
    ref = check_k(c['k_Nm_per_rad'])
    ks = {'reference':ref}
    for i in range(3):
        k = ref.copy()
        k[i] *= c['soft_factor']
        ks[f'soft_J{i+1}'] = check_k(k)
    return ks


def run_trial(c, mode, k=None):
    m = build(c, mode, k)
    d = settle(m)
    ends, peak = phases(c), amplitude(c, mode)
    if np.any(peak<0) or not np.all(peak <= m.actuator_ctrlrange[:,1]):
        raise ValueError('Demo command exceeds the actuator range.')
    if not np.isclose(ends[-1]*HZ, round(ends[-1]*HZ)):
        raise ValueError('The cycle duration must be a multiple of 5 ms.')
    n = int(round(ends[-1]*HZ))+1
    flex = mode=='tendon'
    arr = {}
    def col(name, width=1):
        keys = (name,) if width==1 else tuple(name.format(i+1) for i in range(width))
        val = np.empty((n, width))
        for j, key in enumerate(keys):
            arr[key] = val[:,j]
        return val if width>1 else val[:,0]
    time = col('time_s')
    q = col('J{}_deg', 3)
    qdot = col('J{}_deg_s', 3)
    spring = col('k{}_Nm_rad', 3)
    x, y, z = [col('tip_'+a+'_mm') for a in 'xyz']
    tau = col('drive_tau{}_Nm', 3)
    if flex:
        pull, reel, length, diff, slack, tension = [col(name) for name in
            ['pull_cmd_mm','reel_cmd_deg','tendon_length_mm','shortening_mm','slack_mm','tension_N']]
    else:
        target = col('target{}_deg', 3)
    # At sample t, log q(t), u(t) and forces evaluated at this same state.
    for step in range((n-1)*STRIDE+1):
        t = step*STEP
        d.ctrl[:] = command(t, ends, peak)
        if step % STRIDE == 0:
            mj.mj_forward(m, d)
            if d.ncon or d.warning.number.any() or abs(d.time-t)>1e-7:
                raise RuntimeError(f'Unexpected contact, warning or clock reset at {t:.4f}s')
            i = step//STRIDE
            time[i] = t
            q[i] = np.degrees(d.qpos)
            qdot[i] = np.degrees(d.qvel)
            spring[i] = m.jnt_stiffness
            x[i],y[i],z[i] = 1000*(d.site('tip').xpos-d.xanchor[0])
            tau[i] = d.qfrc_actuator
            if flex:
                pull[i] = d.ctrl[0]
                reel[i] = np.degrees(pull[i] / c['tendon']['reel_radius_mm'])
                length[i] = d.ten_length[0]*1000
                diff[i] = reference_length(c)*1000-length[i]
                slack[i] = max(0., diff[i]-pull[i])
                tension[i] = d.actuator_force[0]
            else:
                target[i] = d.ctrl
        if step < (n-1)*STRIDE:
            mj.mj_step(m, d)
    if not all(np.isfinite(a).all() for a in arr.values()):
        raise FloatingPointError('Nonfinite result')
    return arr


def angles(trial):
    return np.column_stack([trial[f'J{i}_deg'] for i in range(1,4)])


def save_csv(path, trial):
    np.savetxt(path, np.stack(list(trial.values()), axis=1), delimiter=',', fmt='%.9f',
               header=','.join(trial), comments='')


def batch(c, folder=ROOT/'output', custom=False):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'settings.json').write_text(json.dumps(c, indent=2)+'\n', encoding='utf8')
    if custom:
        runs = {'custom':run_trial(c, 'tendon')}
    else:
        export_models(c)
        runs = {'rigid':run_trial(c, 'rigid')}
        runs.update({name:run_trial(c, 'tendon', k) for name,k in variants(c).items()})
    stop = int(round(phases(c)[2]*HZ))
    with (folder/'hold.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        keys = ['time_s', 'k1_Nm_rad', 'k2_Nm_rad', 'k3_Nm_rad', 'J1_deg','J2_deg','J3_deg',
                'tip_x_mm','tip_z_mm','pull_cmd_mm','shortening_mm','tension_N',
                'target1_deg','target2_deg','target3_deg']
        writer.writerow(['case']+keys+['return_error_deg_max'])
        for name, trial in runs.items():
            save_csv(folder/(name+'.csv'), trial)
            err = np.max(np.abs(angles(trial)[-1]-angles(trial)[0]))
            writer.writerow([name]+[f'{trial[key][stop]:.6f}' if key in trial else ''
                                   for key in keys]+[f'{err:.8f}'])
            print(f'{name:10}  J1 / J2 / J3 = {angles(trial)[stop].round(2)} deg   return error {err:.2g} deg')
    return runs
