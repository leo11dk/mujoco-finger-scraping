"""Numerical regression and mechanical checks for the supplied default trials."""
import unittest
import csv
import numpy as np
import mujoco as mj

from model import ROOT, STEP, build, config, settle, xml_model
from motion import schedule, phases
from experiment import Contacts, load_runs, summarize, variants, run
from live import Control


class ScrapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=config()
        cls.runs=load_runs(cls.c,ROOT/'output')
        cls.summary={name:summarize(cls.c,name,r) for name,r in cls.runs.items()}

    def test_xml_and_drive_topology(self):
        for mode in ('rigid','tendon'):
            path=ROOT/'models'/(mode+'.xml')
            self.assertEqual(path.read_text(),xml_model(self.c,mode))
            m=mj.MjModel.from_xml_path(str(path))
            self.assertEqual((m.nq,m.nv),(3,3))
            self.assertEqual(m.body('fixed_base').jntnum[0],0)
            self.assertEqual((m.nu,m.ntendon),(3,0) if mode=='rigid' else (1,1))
            self.assertEqual(m.geom('floor').type[0],mj.mjtGeom.mjGEOM_PLANE)
            self.assertAlmostEqual(m.geom('pad').friction[0],self.c['surface']['friction'])
            d=mj.MjData(m)
            mj.mj_forward(m,d)
            np.testing.assert_allclose(d.xanchor[:,0]*1000,[0,45,75])
            np.testing.assert_allclose(d.site('tip').xpos*1000,[100,0,70])
            self.assertEqual(d.ncon,0)
            if mode=='rigid':
                np.testing.assert_array_equal(m.jnt_stiffness,[0,0,0])

    def test_reaction_and_friction(self):
        for r in self.runs.values():
            self.assertTrue((r['Fn_N']>=-1e-8).all())
            self.assertTrue((r['Ft_N']<=self.c['surface']['friction']*r['Fn_N']+1e-7).all())
            self.assertLessEqual(np.trapezoid(r['Fx_N']*r['v_pad_x_mm_s'],r['time_s']),1e-7)
            self.assertEqual(r['other_Fn_N'].max(),0)
            self.assertLess(r['penetration_mm'].max(),.25)
            self.assertEqual(r['Fn_N'][0],0.)
            self.assertEqual(r['Fn_N'][-1],0.)
            for j in (1,2,3):
                q=r[f'J{j}_deg']
                self.assertLess(abs(q[-1]-q[0]),.001)
                self.assertTrue((q>=-.01).all() and (q<75.).all())

    def test_contact_frame_against_joint_forces(self):
        m=build(self.c,'tendon')
        d=settle(m)
        u=schedule(self.c,'tendon',STEP)
        for v in u[:11000]:
            d.ctrl[:]=v
            mj.mj_step(m,d)
        d.ctrl[:]=u[11000]
        mj.mj_forward(m,d)
        self.assertGreater(d.ncon,0)
        f=Contacts(m).get(m,d)
        self.assertGreater(f[2],0)
        self.assertGreater(f[0],0)
        jac=np.empty((3,3))
        total=np.zeros(3)
        for j,contact in enumerate(d.contact):
            force=np.empty(6)
            mj.mj_contactForce(m,d,j,force)
            mj.mj_jac(m,d,jac,None,contact.pos,m.body('link3').id)
            sign=1 if m.geom('pad').id==contact.geom[1] else -1
            total+=jac.T @ (sign*contact.frame.reshape(3,3).T@force[:3])
        np.testing.assert_allclose(total,d.qfrc_constraint,atol=1.e-7)

    def test_isolated_stiffness_and_matched_commands(self):
        self.assertEqual(len(self.runs),8)
        for name,k in variants(self.c).items():
            r=self.runs[name]
            np.testing.assert_allclose(r['pull_cmd_mm'],self.runs['reference']['pull_cmd_mm'])
            np.testing.assert_allclose(k,[r[f'k{i}_Nm_rad'][0] for i in range(1,4)])
            self.assertTrue((r['tension_N']<=18+1e-8).all() and (r['tension_N']>=0).all())
            self.assertEqual(np.count_nonzero(k!=self.c['k_Nm_per_rad']),int(name!='reference'))
        self.assertIsNone(self.summary['stiff_J1']['Fn_loaded_mean_N'])
        self.assertLess(self.summary['soft_J3']['slip_left_mm'],self.summary['reference']['slip_left_mm'])
        self.assertGreater(self.summary['soft_J1']['slip_left_mm'],self.summary['reference']['slip_left_mm'])

    def test_forward_window(self):
        for name,r in self.runs.items():
            t=r['time_s']
            mask=(t>=.4)&(t<3)&(r['Fn_N']>=.02)
            s=self.summary[name]
            self.assertAlmostEqual(s['loaded_s'],mask.sum()*STEP)
            if mask.any():
                self.assertAlmostEqual(s['Fn_loaded_mean_N'],r['Fn_N'][mask].mean())
                self.assertAlmostEqual(s['slip_left_mm'],np.maximum(-r['v_pad_x_mm_s'][mask],0).sum()*STEP)
        self.assertTrue((self.runs['rigid']['Fx_N'][14500:]<0).any())

    def test_live_vs_saved(self):
        for mode,name in [('rigid','rigid'),('tendon','reference')]:
            m=build(self.c,mode,live=True)
            d=settle(m)
            controller=Control(self.c,mode)
            controller.update(m,d)
            n=round(2.8/STEP)
            controller.advance(m,d,n)
            d.ctrl[:controller.n]=controller.inputs[n]
            mj.mj_forward(m,d)
            saved=self.runs[name]
            np.testing.assert_allclose(np.degrees(d.qpos),[saved[f'J{i}_deg'][n] for i in (1,2,3)],atol=1e-5)
            self.assertAlmostEqual(Contacts(m).get(m,d)[2],saved['Fn_N'][n],places=4)
            if mode=='tendon':
                controller.update(m,d,[ord('K')])
                np.testing.assert_allclose(m.jnt_stiffness,[.09,.18,.18])
                d.ctrl[0]=10
                controller.update(m,d)
                self.assertFalse(controller.auto)
                controller.advance(m,d,300)
                np.testing.assert_array_equal(d.actuator_force[1:],0.)

    def test_no_floor_contact_with_zero_tendon_command(self):
        c=config()
        c['demo']['peak_mm']=0.
        r=run(c,'tendon')
        self.assertEqual(r['Fn_N'].max(),0)
        self.assertEqual(r['Ft_N'].max(),0)

    def test_summary_reproducibility(self):
        with (ROOT/'output/summary.csv').open() as f:
            for row in csv.DictReader(f):
                for key,val in self.summary[row['case']].items():
                    if key=='case':
                        continue
                    if val is None:
                        self.assertEqual(row[key],'')
                    else:
                        self.assertAlmostEqual(float(row[key]),val,places=7)


if __name__=='__main__':
    unittest.main()
