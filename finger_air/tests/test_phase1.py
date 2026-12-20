"""From the project root: ../.venv/bin/python -m unittest discover -s tests -v"""
import unittest
import numpy as np
import mujoco as mj

from model import ROOT, build, config, reference_length, settle, STEP, xml_model
from live import Control
from experiment import angles, run_trial, variants, HZ, phases


class FingerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = config()
        cls.hold = int(round(phases(cls.c)[2]*HZ))
        cls.trials = {'rigid':run_trial(cls.c,'rigid')}
        cls.trials.update({name:run_trial(cls.c,'tendon',k) for name,k in variants(cls.c).items()})

    def test_topology_and_dimensions(self):
        for mode in ('rigid','tendon'):
            path = ROOT/'models'/f'{mode}.xml'
            self.assertEqual(path.read_text(), xml_model(self.c,mode))
            m = mj.MjModel.from_xml_path(str(path))
            tendon = mode=='tendon'
            self.assertEqual((m.nq,m.nv,m.nu,m.ntendon),(3,3,1 if tendon else 3,int(tendon)))
            self.assertEqual(m.body('fixed_base').jntnum[0],0)
            self.assertTrue(np.all(m.geom_contype==0))
            np.testing.assert_allclose(m.jnt_axis,[[0,1,0]]*3)
            d = mj.MjData(m)
            mj.mj_forward(m,d)
            np.testing.assert_allclose(d.xanchor[:,0]*1000,[0,45,75],atol=1e-8)
            np.testing.assert_allclose((d.site('tip').xpos-d.xanchor[0])*1000,[100,0,0])
            if tendon:
                self.assertAlmostEqual(d.ten_length[0],reference_length(self.c))
                for site,x in [('outlet',-48),('in1',-9.5),('out1',9.5),('S1_PASS',22.5),
                               ('in2',35.5),('out2',54.5),('S2_PASS',60),('in3',65.5),
                               ('out3',84.5),('anchor',90.55)]:
                    xyz=1000*(d.site(site).xpos-d.xanchor[0])
                    np.testing.assert_allclose(xyz,[x,0,-9.5],atol=1e-8)
            else:
                np.testing.assert_array_equal(m.jnt_stiffness,[0,0,0])

    def test_unilateral_drive_and_routing(self):
        m = build(self.c,'tendon')
        d = mj.MjData(m)
        for q in ([0,0,0],[35,25,40],[65,35,60]):
            d.qpos[:] = np.radians(q)
            for u in (0,10,24,35):
                d.ctrl[0] = u
                mj.mj_forward(m,d)
                # Two sites at symmetric offsets ±a; the straight line between
                # them contracts by 2a*(1-cos(q/2)+sin(q/2)) with r=a.
                half = d.qpos/2
                contraction = .019 * (1-np.cos(half)+np.sin(half)).sum()
                self.assertAlmostEqual(reference_length(self.c)-d.ten_length[0],contraction)
                expected = np.clip(4000*(u/1000-contraction),0,18)
                self.assertAlmostEqual(d.actuator_force[0],expected)
                self.assertTrue(np.all(d.qfrc_actuator>=-1e-9))

    def test_limits_and_return_to_rest(self):
        for name,r in self.trials.items():
            q = angles(r)
            self.assertEqual(len(q),int(round(phases(self.c)[-1]*HZ))+1)
            self.assertGreaterEqual(q.min(),-1e-3)
            self.assertLess(q.max(),75)
            np.testing.assert_allclose(q[-1],q[0],atol=1e-3)
            np.testing.assert_allclose(r['tip_y_mm'],0,atol=1e-8)
            self.assertTrue(np.all(r['tip_z_mm']<=.001))
            if name=='rigid':
                np.testing.assert_allclose(q[self.hold],self.c['rigid']['target_deg'],atol=.1)
            else:
                self.assertLess(r['tension_N'].max(),18)
                self.assertGreaterEqual(r['tension_N'].min(),0.)
                self.assertEqual(r['tension_N'][0],0.)
                np.testing.assert_allclose(r['pull_cmd_mm'],self.trials['reference']['pull_cmd_mm'])

    def test_isolate_one_joint(self):
        ref = angles(self.trials['reference'])[self.hold]
        for j in range(3):
            q = angles(self.trials[f'soft_J{j+1}'])[self.hold]
            self.assertEqual(np.argmax(q),j)
            self.assertGreater(q[j],ref[j]+10)
            self.assertTrue(np.all(np.delete(q-ref,j)<0))

    def test_native_controls_match_batch(self):
        m = build(self.c,'tendon',live=True)
        d = settle(m)
        control = Control(self.c,'tendon')
        control.update(m,d)
        control.advance(m,d,round(phases(self.c)[2]/STEP))
        self.assertTrue(control.auto)
        np.testing.assert_allclose(np.degrees(d.qpos),angles(self.trials['reference'])[self.hold],atol=1.e-5)
        control.update(m,d,[257])  # Enter holds the drive input
        self.assertFalse(control.auto)
        for name in ['soft_J1','soft_J2','soft_J3','reference']:
            control.update(m,d,[ord('K')])
            control.advance(m,d,round(2/STEP))
            self.assertAlmostEqual(d.ctrl[0],self.c['demo']['peak_mm'])
            np.testing.assert_array_equal(d.actuator_force[1:],0)
            np.testing.assert_allclose(np.degrees(d.qpos),angles(self.trials[name])[self.hold],atol=.001)
        control.update(m,d,[257])
        d.ctrl[:] = [17,.11,.19,.21]
        control.update(m,d)
        self.assertFalse(control.auto)
        control.advance(m,d,round(2/STEP))
        self.assertAlmostEqual(d.ctrl[0],17.)
        np.testing.assert_allclose(m.jnt_stiffness,[.11,.19,.21])

    def test_rigid_inputs_independent(self):
        m = build(self.c,'rigid',live=True)
        d = settle(m)
        ctrl = Control(self.c,'rigid')
        d.ctrl[:] = [10,50,25]
        ctrl.update(m,d)
        self.assertFalse(ctrl.auto)
        ctrl.advance(m,d,round(.8/STEP))
        np.testing.assert_allclose(np.degrees(d.qpos),[10,50,25],atol=.1)


if __name__=='__main__':
    unittest.main()
