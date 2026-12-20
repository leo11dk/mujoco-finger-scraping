"""Open-loop inputs. The rigid fingertip follows a planned X path along the plane."""
import numpy as np


def phases(c):
    return np.cumsum([c['demo'][name+'_s'] for name in ('rest','pull','hold','release','end')])


def ease(t):
    a=np.clip(t,0.,1.)
    return a*a*a*(10+a*(-15+6*a))


def rigid_ik(c, x, angle, depth):
    """Use the support height of the rounded CAD pad to solve the planar two-link IK."""
    L1,L2,L3=c['length_mm']
    theta=np.deg2rad(angle)
    sn,cs=np.sin(theta),np.cos(theta)
    radius=c['pad']['fillet_mm']
    up,down=c['pad']['z_limits_mm']
    zcorner=np.where(cs>=0,up+radius,down-radius)
    ztip=radius*(1-sn)-zcorner*cs-depth
    xx=x-L3*cs
    yy=c['base_height_mm']-ztip-L3*sn
    cosine=(xx*xx+yy*yy-L1**2-L2**2)/(2*L1*L2)
    if np.any(abs(cosine)>1+1e-9):
        raise ValueError('Rigid path unreachable. Check base_height_mm and rigid path in config.json.')
    q2=np.arccos(np.clip(cosine,-1,1))
    q1=np.arctan2(yy,xx)-np.arctan2(L2*np.sin(q2),L1+L2*np.cos(q2))
    q3=theta-q1-q2
    return np.rad2deg(np.column_stack((q1,q2,q3)))


def schedule(c, mode, dt):
    a,b,d,e,end=phases(c)
    t=np.arange(round(end/dt)+1)*dt
    # During release the same sequence of targets is traversed backwards.
    u=np.where(t<=d,(t-a)/(b-a),(e-t)/(e-d))
    if mode=='tendon':
        return (ease(u)*c['demo']['peak_mm'])[:,None]
    r=c['rigid']
    dock=r['touch_fraction']
    drag=ease((u-dock)/(1-dock))
    def lerp(key):
        start,stop=r[key]
        return start+(stop-start)*drag
    q=rigid_ik(c,lerp('tip_x_mm'),lerp('pitch_deg'),r['depth_mm'])
    q *= ease(u/dock)[:,None]
    if np.any(q < 0.) or np.any(q>np.array(c['max_flexion_deg'])):
        raise ValueError('One of the rigid targets is outside the joint range.')
    return q
