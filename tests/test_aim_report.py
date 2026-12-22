import unittest

from scripts.report_aim import aiming, windows, near_window


class AimReportTests(unittest.TestCase):
    def test_joint_control_requires_final_forward_and_turn(self):
        step = dict(tick=40,stage='hunt',target=[.58,.5,.12,.12],phase='close_in',
                    planned=2,strike=False,forward=True,camera=[0.,1.875])
        rows = [step,dict(step,tick=42,camera=[0.,0.]),
                dict(step,tick=44,phase='track',forward=False),
                dict(step,tick=46,phase='avoid_ledge',forward=False)]
        w, = windows(rows,54)
        self.assertEqual(w['approach_ticks'],4)
        self.assertEqual(w['joint_ticks'],2)
        self.assertEqual(w['track_ticks'],2)

    def test_pursuit_windows_split_on_safety_override_and_clip_at_end(self):
        def row(t,phase,length=2):
            return dict(tick=t,stage='hunt',target=[.5,.5,.2,.2],phase=phase,
                        planned=length,strike=phase=='strike')
        rows = [row(100,'track'),row(102,'track'),row(104,'close_in'),
                row(106,'avoid_water',8),row(114,'strike',16)]
        a,b = windows(rows,119)
        self.assertEqual((a['duration'],a['longest_turn_ticks'],a['approach_ticks']),(6,4,2))
        self.assertEqual(a['exit_phase'],'avoid_water')
        self.assertEqual((b['duration'],b['strikes'],b['exit_phase']),(5,1,'end'))

    def test_pose_wrap_and_reversal(self):
        start = dict(tick=12,stage='hunt',target=[.6,.5,.2,.2],phase='track',pitch=0.,
                     yaw=179.,planned=2,camera=[-.5,1.875],ms=50.)
        second = dict(start,tick=14,yaw=-177.25,pitch=-1.,camera=[0.,-1.])
        last = dict(second,tick=16,yaw=-179.25,phase='collect',target=None)
        result = aiming([start,second,last],18)
        self.assertEqual(result['locked_ticks'],4)
        self.assertEqual(result['turns'],2)
        self.assertEqual(result['peak_axis_deg_tick'],1.875)
        self.assertEqual(result['max_pose_error_deg'],0)
        self.assertEqual(result['immediate_reversals'],1)
        self.assertEqual(result['ms_per_100_locked_ticks'],2500.)

    def test_no_target_and_partial_command(self):
        result = aiming([],921)
        self.assertIsNone(result['ms_per_100_locked_ticks'])
        self.assertIsNone(result['peak_axis_deg_tick'])
        result = aiming([dict(stage='hunt',tick=100,planned=16,ms=10.,target=[.5,.5,.2,.2],
                              phase='strike')],105)
        self.assertEqual(result['locked_ticks'],5)
        self.assertEqual(result['turns'],0)


    def test_near_window_observes_censoring_and_tick_boundary(self):
        far = dict(tick=0,stage='hunt',target=[.5,.5,.13,.1],pitch=13,strike=False)
        near = dict(far,tick=8,pitch=14)
        rows = [far, near, dict(near,tick=10,strike=True), dict(near,tick=608,strike=True)]
        self.assertIsNone(near_window([far],8,0)['first_near'])
        self.assertIsNone(near_window(rows,100,0)['near_meat'])
        self.assertEqual(near_window(rows,608,1), dict(first_near=8, near_ticks=600,
                         near_strikes=1, delay_to_strike=2, near_meat=1))
        self.assertEqual(near_window(rows,609,1)['near_meat'],0)
