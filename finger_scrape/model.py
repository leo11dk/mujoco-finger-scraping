"""Phase 2. CAD frames in mm, physics in SI, UI commands in degrees or mm."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
STEP = .00025
K_BOUNDS = (.04, .6)


def config():
    return json.loads((ROOT/'config.json').read_text(encoding='utf-8'))


def fmt(values):
    return ' '.join(f'{v:.13g}' for v in values)


def mm(*values):
    return fmt(v/1000 for v in values)


def add(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attributes.items()})


def check_k(k):
    k = np.asarray(k, dtype=float)
    if k.shape != (3,) or not np.all((k >= K_BOUNDS[0]) & (k <= K_BOUNDS[1])):
        raise ValueError(f'J1, J2, J3 강성은 각각 {K_BOUNDS} N·m/rad 범위로 설정하세요.')
    return k


def reference_length(c):
    t = c['tendon']
    return (t['station_x_mm'][-1] - t['reel_x_mm']) * .001


def xml_model(c, mode, k=None, live=False, meshdir='../../assets'):
    if mode not in ('rigid', 'tendon'):
        raise ValueError(mode)
    flex = mode == 'tendon'
    if not flex and k is not None:
        raise ValueError('The fully rigid model has no passive spring.')
    k = check_k(c['k_Nm_per_rad'] if k is None else k) if flex else [0]*3
    t = c['tendon']
    lengths = c['length_mm']
    h = c['base_height_mm']
    root = ET.Element('mujoco', model='Finger | '+('1M tendon' if flex else 'Fully rigid'))
    add(root, 'compiler', angle='degree', meshdir=meshdir, inertiafromgeom='false')
    add(root, 'option', timestep=STEP, integrator='implicitfast', cone='elliptic', impratio=5, tolerance=1e-11, gravity=f"0 0 {-c['gravity_m_s2']}")
    add(root, 'statistic', center=mm(5, 0, h-22), extent='.205')
    vis = add(root, 'visual')
    add(vis, 'global', offwidth=1440, offheight=1080, elevation=-7, azimuth=90, fovy=29)
    add(vis, 'quality', offsamples=4, numslices=48)
    add(vis, 'headlight', ambient='.44 .45 .49', diffuse='.37 .36 .36', specular='.21 .22 .22')
    add(vis, 'map', znear='.01', zfar='9')
    add(add(root, 'default'), 'geom', contype=0, conaffinity=0, mass=0)
    asset = add(root, 'asset')
    add(asset, 'texture', type='skybox', builtin='gradient', width=256, height=1536,
        rgb1='.074 .129 .20', rgb2='.022 .048 .09')
    colors = dict(mount='.19 .29 .40', gunmetal='.28 .39 .50', pad='.17 .34 .46',
                  link='.62 .72 .84', steel='.58 .70 .77', dark='.054 .094 .16',
                  guide='.18 .49 .56', cable='1 .36 .045', gold='.94 .59 .15',
                  J1='.055 .84 .72', J2='.18 .55 1', J3='.76 .50 1')
    for name, rgb in colors.items():
        add(asset, 'material', name=name, rgba=rgb+' 1', shininess=.38, specular=.32,
            emission=.45 if name=='cable' else .16 if name.startswith('J') else .045)
    floor = c['surface']
    contact = dict(condim=3, friction=fmt([floor['friction'],.001,.0001]),
                   solref=fmt(floor['solref']), solimp=fmt(floor['solimp']))
    loaded = set()

    def mesh(parent, name, mat, group=0):
        if name not in loaded:
            add(asset, 'mesh', name=name, file=name+'.stl', scale='.001 .001 .001')
            loaded.add(name)
        ground = name in ('pad','L1','L2','L3') or name.startswith(('cap','seat'))
        add(parent, 'geom', name=name if name!='pivot' else 'axis_'+parent.get('name'),
            type='mesh', mesh=name, material=mat, group=group,
            **(dict(contact,contype=2,conaffinity=1) if ground else {}))

    world = add(root, 'worldbody')
    add(world, 'light', pos=mm(-90, -150, h+210), dir='.42 .6 -1', castshadow='false',
        diffuse='.59 .56 .53', specular='.27 .27 .26')
    add(world, 'light', pos=mm(95, 110, h+75), dir='-.3 -1 -.6', castshadow='false',
        diffuse='.28 .38 .52', specular='.23 .24 .26')
    # An orthographic profile lets a projected point coincide with the plotted trajectory.
    add(world, 'camera', name='profile', pos=mm(5, -380, 54),
        xyaxes='1 0 0  0 0 1', projection='orthographic', fovy=.154)
    add(world, 'camera', name='detail', pos=mm(49, -330, 43),
        xyaxes='1 0 0  0 0 1', projection='orthographic', fovy=.115)
    add(world,'geom',type='plane',size='0 0 .002', name='floor', pos='0 0 0',
        rgba='0 0 0 0',contype=1,conaffinity=2, **contact)
    # The visible slab is noncolliding. Its top and ruler lie on the infinite plane.
    add(world,'geom', type='box',name='surface',size=mm(240,110,12),pos=mm(0,0,-12),
        rgba='.12 .22 .33 1',group=2)
    add(world,'geom', type='box',size=mm(240,.04,.18),pos=mm(0,-110.1,-.18),
        rgba='.46 .64 .75 1',group=2)
    for x in range(-100,131,5):
        major=x%20==0
        add(world,'geom',type='box', size=mm(.13 if major else .07,.05,1.8 if major else .75),
            pos=mm(x,-110.1,-1.8 if major else -.75),rgba='.55 .68 .76 1', group=2)
    base = add(world, 'body', name='fixed_base', pos=mm(0, 0, h))
    mesh(base, 'mount', 'mount', 2)
    mesh(base, 'clevis', 'gunmetal')
    if flex:
        mesh(base, 'motor', 'gunmetal', 2)
        mesh(base, 'reel', 'gold', 2)
        mesh(base, 'feed', 'steel')
    route = []
    a, r = t['guide_distance_mm'], t['offset_mm']

    def guide(parent, name, x):
        if flex:
            add(parent, 'site', name=name, pos=mm(x, 0, -r), size=.00012, rgba='0 0 0 0')
            route.append(name)

    guide(base, 'reel_tangent', t['reel_x_mm'])
    guide(base, 'outlet', t['outlet_x_mm'])
    guide(base, 'in1', -a)
    parent = base
    for i, length in enumerate(lengths):
        n = i+1
        j = f'J{n}'
        link = add(parent, 'body', name=f'link{n}', pos=mm(lengths[i-1] if i else 0, 0, 0))
        add(link, 'joint', name=j, type='hinge', axis='0 1 0', limited='true',
            range=fmt([0, c['max_flexion_deg'][i]]), solreflimit='.003 1',
            solimplimit='.98 .999 .001', damping=c['damping_Nms_per_rad'][i],
            stiffness=k[i], springref=c['springref_deg'][i] if flex else 0)
        mass, l, w, d = np.array([c['mass_g'][i], length, c['width_mm'], c['thickness_mm']])*.001
        inertia = mass/12 * np.array([w*w+d*d, l*l+d*d, l*l+w*w])
        add(link, 'inertial', mass=mass, pos=mm(length/2, 0, 0), diaginertia=fmt(inertia))
        mesh(link, f'L{n}', 'link')
        mesh(link, 'pivot', 'dark')
        # Thin color washers indicate J1/J2/J3. No added mass or contact.
        for side in (-1, 1):
            add(link, 'geom', type='cylinder', material=j, pos=mm(0, side*8.57, 0),
                size=mm(4.55, .065), euler='90 0 0')
            add(link, 'geom', type='cylinder', material='dark', pos=mm(0, side*8.68, 0),
                size=mm(3.28, .055), euler='90 0 0')
        if flex:
            mesh(link, f'seat{n}', 'guide' if i<2 else 'gold')
            mesh(link, f'cap{n}', 'steel')
            guide(link, f'out{n}', a)
            guide(link, f'S{n}_PASS' if i<2 else 'anchor', t['station_x_mm'][i]-sum(lengths[:i]))
            if i<2:
                guide(link, f'in{n+1}', length-a)
        if i==2:
            mesh(link, 'pad', 'pad')
            add(link, 'site', name='tip', pos=mm(length, 0, 0), size=.00015, rgba='0 0 0 0')
        parent = link
    if flex:
        path = add(add(root, 'tendon'), 'spatial', name='flexor', material='cable', width=.00048)
        for name in route:
            add(path, 'site', site=name)
    drives = add(root, 'actuator')
    if flex:
        # Negative gear makes positive tensile force shorten the tendon.
        # F = clip(K*(u_mm/1000 + L - Lstraight), 0, Fmax).
        K = t['drive_stiffness_N_m']
        add(drives, 'general', name='pull_mm', tendon='flexor', gear=-1, ctrllimited='true',
            ctrlrange=fmt([0, t['max_pull_mm']]), forcelimited='true',
            forcerange=fmt([0, t['tension_limit_N']]), gainprm=K/1000,
            biastype='affine', biasprm=fmt([-K*reference_length(c), -K, 0]))
        if live:
            # The native Control panel needs channels. These three transmit zero torque.
            for i in range(1,4):
                add(drives, 'general', name=f'k_J{i}', joint=f'J{i}', gear=0, gainprm=0,
                    ctrllimited='true', ctrlrange=fmt(K_BOUNDS))
    else:
        # Native sliders read degrees, while gains refer to joint radians.
        g = 180/math.pi
        for i in range(3):
            add(drives, 'position', name=f'J{i+1}_deg', joint=f'J{i+1}', gear=g,
                ctrllimited='true', ctrlrange=fmt([0, c['max_flexion_deg'][i]]),
                kp=c['rigid']['kp_Nm_per_rad'][i]/g**2,
                kv=c['rigid']['kd_Nms_per_rad'][i]/g**2)
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='unicode')+'\n'


def build(c, mode, k=None, live=False):
    return mj.MjModel.from_xml_string(xml_model(c, mode, k, live, str(ROOT.parent/'assets')))


def export_models(c):
    folder = ROOT/'models'
    folder.mkdir(exist_ok=True)
    for mode in ('rigid', 'tendon'):
        path = folder/(mode+'.xml')
        path.write_text(xml_model(c, mode), encoding='utf-8')
        mj.MjModel.from_xml_path(str(path))


def settle(m):
    d = mj.MjData(m)
    if m.nu == 4:
        d.ctrl[1:] = m.jnt_stiffness
    mj.mj_step(m, d, nstep=round(2/m.opt.timestep))
    if np.linalg.norm(d.qvel)>1e-5 or d.warning.number.any():
        raise RuntimeError('Failed to reach a stable gravity equilibrium.')
    d.time = 0
    mj.mj_forward(m, d)
    return d
