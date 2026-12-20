"""Record co-timed MuJoCo trajectories, floor reactions and contact-point velocities."""
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from model import ROOT, STEP, build, check_k, export_models, reference_length, settle
from motion import phases, schedule


def variants(c):
    base = check_k(c['k_Nm_per_rad'])
    out = {'reference':base}
    for tag in ('soft','stiff'):
        for j in range(3):
            k = base.copy()
            k[j] *= c[tag+'_factor']
            out[f'{tag}_J{j+1}'] = check_k(k)
    return out


class Contacts:
    """Force on pad, in world axes. Separate non-pad floor interactions."""
    def __init__(self,m):
        self.floor=m.geom('floor').id
        self.pad=m.geom('pad').id
        self.link=m.geom_bodyid[self.pad]
        self.wrench=np.empty(6)
        self.jac=np.empty((3,m.nv))

    def get(self,m,d):
        # Fx,Fy,Fn, center of pressure X, slip velocity X, other Fn, penetration, n
        if not d.ncon:
            return 0.,0.,0.,np.nan,0.,0.,0.,0
        force=np.zeros(3)
        weighted=np.zeros(3)
        other=depth=count=0
        for j,contact in enumerate(d.contact):
            a,b=contact.geom
            if a!=self.floor and b!=self.floor:
                continue
            mj.mj_contactForce(m,d,j,self.wrench)
            # mj_contactForce describes the force on geom[1] in row-basis coordinates.
            f=contact.frame.reshape(3,3).T @ self.wrench[:3]
            if b==self.floor:
                f=-f
            if a!=self.pad and b!=self.pad:
                other+=f[2]
                continue
            force+=f
            weighted+=f[2]*contact.pos
            depth=max(depth,-contact.dist)
            count+=1
        cop,v=np.nan,0.
        if force[2]>1e-10:
            point=weighted/force[2]
            mj.mj_jac(m,d,self.jac,None,point,self.link)
            cop,v=point[0]*1000, 1000*(self.jac[0]@d.qvel)
        return *force,cop,v,other,depth*1000,count


def run(c,mode,k=None,dt=STEP):
    m=build(c,mode,k)
    m.opt.timestep=dt
    d=settle(m)
    probe=Contacts(m)
    drive=schedule(c,mode,dt)
    if np.any(drive<0) or not np.all(drive<=m.actuator_ctrlrange[:,1]):
        raise ValueError('Command outside actuator range')
    n=len(drive)
    q=np.empty((n,3))
    tips=np.empty_like(q)
    forces=np.empty((n,8))
    tau=np.empty_like(q)
    tendon=np.empty((n,2))
    tip=m.site('tip').id
    for i,u in enumerate(drive):
        d.ctrl[:]=u
        mj.mj_forward(m,d)
        q[i]=d.qpos
        tips[i]=d.site_xpos[tip]
        forces[i]=probe.get(m,d)
        tau[i]=d.qfrc_actuator
        if mode=='tendon':
            tendon[i]=d.ten_length[0],d.actuator_force[0]
        if i<n-1:
            mj.mj_step(m,d)
    if d.warning.number.any() or abs(d.time-(n-1)*dt)>1e-7:
        raise RuntimeError('MuJoCo warning or unexpected reset')
    if not np.isfinite(q).all() or not np.isfinite(forces[:,[0,1,2,4,5,6,7]]).all():
        raise RuntimeError('Nonfinite samples')
    r={'time_s':np.arange(n)*dt}
    for j in range(3):
        r[f'J{j+1}_deg']=np.degrees(q[:,j])
        r[f'k{j+1}_Nm_rad']=np.full(n,m.jnt_stiffness[j])
        r[f'drive_tau{j+1}_Nm']=tau[:,j]
    for j,axis in enumerate('xyz'):
        r[f'tip_{axis}_mm']=1000*tips[:,j]
    for j,key in enumerate(('Fx_N','Fy_N','Fn_N','cop_x_mm','v_pad_x_mm_s','other_Fn_N','penetration_mm','pad_contacts')):
        r[key]=forces[:,j]
    r['Ft_N']=np.hypot(r['Fx_N'],r['Fy_N'])
    r['loaded']=(r['Fn_N']>=c['surface']['threshold_N']).astype(int)
    r['slip_left_mm']=np.cumsum(np.maximum(-r['v_pad_x_mm_s'],0)*r['loaded'])*dt
    if mode=='tendon':
        r['pull_cmd_mm']=drive[:,0]
        r['shortening_mm']=1000*(reference_length(c)-tendon[:,0])
        r['cmd_minus_shortening_mm']=drive[:,0]-r['shortening_mm']
        r['tension_N']=tendon[:,1]
    else:
        for j in range(3):
            r[f'target{j+1}_deg']=drive[:,j]
            r[f'error{j+1}_deg']=drive[:,j]-r[f'J{j+1}_deg']
    return r


def summarize(c,name,r):
    t=r['time_s']
    dt=t[1]-t[0]
    start,end=phases(c)[:2]
    # Left-closed advance window. Exclude dwell, reverse stroke and final rest.
    forward=(t>=start)&(t<end)
    loaded=forward & r['loaded'].astype(bool)
    ii=np.flatnonzero(loaded)
    hit=bool(len(ii))
    span=forward & (t>=t[ii[0]]) if hit else forward
    x=r['tip_x_mm']
    fn=r['Fn_N']
    result=dict(case=name)
    for j in range(1,4):
        key=f'k{j}_Nm_rad'
        result[key]=r[key][0]
    result.update(first_load_s=t[ii[0]] if hit else None,loaded_s=len(ii)*dt,
                  tip_x_first_mm=x[ii[0]] if hit else None,
                  tip_x_last_mm=x[ii[-1]] if hit else None,
                  tip_left_mm=x[ii[0]]-x[ii[-1]] if hit else 0.,
                  slip_left_mm=np.maximum(-r['v_pad_x_mm_s'][loaded],0).sum()*dt,
                  Fn_loaded_mean_N=fn[loaded].mean() if hit else None,
                  Ft_loaded_mean_N=r['Ft_N'][loaded].mean() if hit else None,
                  Fn_span_mean_N=fn[span].mean() if hit else None,
                  Fn_peak_N=fn[forward].max(),Ft_peak_N=r['Ft_N'][forward].max(),
                  normal_impulse_Ns=fn[forward].sum()*dt,
                  other_peak_N=r['other_Fn_N'].max(),
                  penetration_peak_mm=r['penetration_mm'].max(),
                  cycle_Fn_peak_N=fn.max(),cycle_Ft_peak_N=r['Ft_N'].max())
    return result


def batch(c,out=ROOT/'output',custom=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if custom is None:
        cases={'rigid':None,**variants(c)}
        export_models(c)
    else:
        cases={custom:None}
    (out/'settings.json').write_text(json.dumps(c,indent=2)+'\n')
    rows=[]
    runs={}
    for name,k in cases.items():
        mode='rigid' if name=='rigid' else 'tendon'
        r=run(c,mode,k)
        runs[name]=r
        row=summarize(c,name,r)
        rows.append(row)
        np.savez_compressed(out/(name+'.npz'),**r)
        stride=round(.005/STEP)
        np.savetxt(out/(name+'.csv'),np.column_stack([a[::stride] for a in r.values()]),
                   delimiter=',',fmt='%.8f',header=','.join(r),comments='')
        print(f"{name:10s}  tip {row['tip_left_mm']:5.2f} mm   slip {row['slip_left_mm']:5.2f} mm   "
              f"Fn {row['Fn_loaded_mean_N'] or 0:.3f} N   Ft {row['Ft_loaded_mean_N'] or 0:.3f} N   "
              f"peak {row['Fn_peak_N']:.3f} N   other {row['other_peak_N']:.3g} N",flush=True)
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:(v if isinstance(v,str) or v is None else f'{v:.8f}') for k,v in row.items()})
    return runs


def load_runs(c,folder):
    runs={}
    for name in ('rigid',*variants(c)):
        with np.load(Path(folder)/(name+'.npz')) as raw:
            runs[name]=dict(raw)
    return runs
