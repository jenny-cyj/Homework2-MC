"""Unit checks for the offline comparison. No weights, game or network required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.depth_compare import EYE, FOV, confusion, early, flags, geometry, height_check, safe_slope, v2
from scripts.depth_compare import collect, save
from scripts.depth_infer import BlockDepth, digest, MODELS
from scripts.depth_fov import FOCAL, line_scores
from scripts.depth_tilt import close_event, stable


class ProjectionTests(unittest.TestCase):
    def floor(self, pitch, step, fov=FOV):
        q = ((np.arange(512)+.5)/256-1)*np.tan(np.deg2rad(fov/2))
        vertical = np.sin(np.deg2rad(pitch))+np.cos(np.deg2rad(pitch))*q
        return np.repeat(((EYE+step)/vertical)[:,None],512,axis=1)

    def test_ground_at_three_camera_angles(self):
        for pitch in (0,30,60):
            for drop in (0,1,4):
                score,_ = geometry(self.floor(pitch,drop),pitch)
                self.assertAlmostEqual(score,drop)

    def test_edge_outside_path(self):
        image = self.floor(0,0)
        image[:,:200] *= 10
        self.assertAlmostEqual(geometry(image,0)[0],0)

    def test_reprojection_uses_the_measured_camera(self):
        for p in (0,45,60):
            z = self.floor(p,4,130)
            self.assertAlmostEqual(geometry(z,p,130)[0],4)

    def test_orthogonal_block_edges_recover_focal_length(self):
        for f in (119,365):
            # At 45-degree pitch the vertical vanishing point lies f pixels down.
            vp = np.array([255.5,255.5+f])
            lines = []
            for point in ([25,60],[410,170],[120,225],[480,45]):
                lines.append([*point,*(.7*np.array(point)+.3*vp)])
            score = line_scores(np.array(lines),0,45)
            self.assertEqual(FOCAL[score.argmax()],f)
        self.assertFalse(line_scores(None,0,45).any())

    def test_near_wall_and_camera_blind_spots(self):
        z = np.ones((512,512))
        self.assertEqual(geometry(z,0)[1],1.)
        self.assertIsNone(geometry(z,60)[1])
        self.assertIsNone(geometry(z,-60)[0])
        self.assertEqual(geometry(-z,0),(None,None))
        with self.assertRaises(ValueError):
            geometry(z*np.nan,0)
        with self.assertRaises(ValueError):
            geometry(z[:10],0)

    def test_decoder_width_constraint(self):
        import torch
        with torch.inference_mode():
            self.assertEqual(tuple(BlockDepth()(torch.zeros(1,3,32,38)).shape),(1,1,32,38))


class PairedReviewTests(unittest.TestCase):
    def test_replay_from_cache_requires_pose_and_matching_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'rgb').mkdir()
            frame = root/'rgb/f.png'
            Image.new('RGB',(512,512),(110,110,110)).save(frame)
            row = dict(file=frame.name,sample='interval',tick=8,x=0,y=78,z=0,pitch=0,
                       yaw=0,sky=1,light=15,life=20,action='forward_jump')
            save(root/'cases.csv',[row])
            (root/'fall_windows.csv').write_text('file\n')
            (root/'plan.json').write_text(json.dumps(dict(source={},images={frame.name:digest(frame)})))
            for model in MODELS:
                (root/model).mkdir()
                file = root/model/'f.npy'
                np.save(file,np.ones((512,512)))
                save(root/model/'timing.csv',[dict(file=frame.name,ms=1,sha256=digest(file))])
            with patch('scripts.depth_compare.SAMPLES',root),patch('scripts.depth_infer.SAMPLES',root):
                rows,_ = collect(root)
                self.assertEqual(rows['f.png']['v2_action'],'look_down')
                file.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'Prediction changed'):
                    collect(root)

    def test_only_earlier_same_bearing_movement(self):
        ref = dict(yaw='1',tick='24',action='forward')
        seq = [dict(ref,yaw='359',tick='8'),dict(ref,tick='16',action='look_down'),
               dict(ref,tick='16',yaw='4'),ref,dict(ref,tick='32')]
        self.assertEqual(early(seq,ref,24),[seq[0]])
        self.assertEqual(early(seq,ref,40),[seq[0],ref])

    def test_unknown_and_no_positives(self):
        rows = [dict(drop=l,hit=True) for l in ('0','?','0')]
        score = confusion(rows,'drop',lambda r:r['hit'])
        self.assertEqual((score['unknown'],score['fp'],score['fpr']),(1,2,1.))
        self.assertIsNone(score['fnr'])
        self.assertIsNone(score['recall'])
        self.assertIsNone(confusion([],'drop',None)['accuracy'])

    def test_v2_real_first_decision(self):
        row = dict(tick=100,x=0,y=78,z=0,pitch=0,yaw=0,sky=1,light=15,life=20,action='forward_jump')
        rgb = np.full((512,512,3),110,dtype=np.uint8)
        self.assertEqual(v2(rgb,row)['v2_action'],'look_down')
        self.assertEqual(v2(rgb,dict(row,y=64))['reason'],'pass')
        rgb[300:,:,2] = 255
        self.assertEqual(v2(rgb,row)['reason'],'water')

    def test_no_relabelling_of_v2_probe(self):
        r = dict(reason='height',probe=1,net_depth=3.,net_distance=1.5)
        self.assertEqual(flags(r,'v2'),dict(drop=0,alert=0,pause=1,wall=0,any_risk=0))
        self.assertEqual(flags(r,'net'),dict(drop=1,alert=1,pause=1,wall=0,any_risk=1))
        r.update(reason='water',probe=0,net_depth=None,net_distance=None)
        self.assertEqual(flags(r,'net'),dict(drop=0,alert=1,pause=1,wall=0,any_risk=1))

    def test_slope_is_a_subset_of_safe_fixed_samples(self):
        r = dict(sample='interval',ordinary='1',evidence='土坡')
        self.assertTrue(safe_slope(r))
        self.assertFalse(safe_slope(dict(r,sample='fall')))
        self.assertFalse(safe_slope(dict(r,ordinary='?')))

    def test_height_only_experiment_keeps_edge_and_unknown(self):
        def row(reason,score):
            return dict(sample='high',event='e',reason=reason,da2mc_depth=score,
                        depth4mc_depth=score,da2mc_drop=0,depth4mc_drop=0,
                        v2_pause=1,safe_slope=0)
        data = [row('height',0),row('edge',0),row('height',None)]
        out = height_check(data,[[r] for r in data])
        self.assertEqual([r['high'] for r in out],[3,2,2])
        self.assertEqual(out[1]['lost'],'e')

    def test_tilt_controls_must_actually_advance(self):
        seq = [dict(ticks=i*8,pitch=60,life=20,x=-i,y=72,z=0,yaw=90) for i in range(4)]
        self.assertTrue(stable(seq,'forward'))
        self.assertFalse(stable(seq,'turn_left_big'))
        seq[0]['yaw'] = 0
        self.assertFalse(stable(seq,'forward'))
        seq[0]['yaw'] = 90
        seq[3]['y'] -= 3
        self.assertFalse(stable(seq,'forward'))

    def test_tilt_controls_exclude_nearby_events_and_repeated_views(self):
        s = dict(ticks=400,x=0,z=0)
        falls = [dict(seed='1',version='hunt',event='432')]
        self.assertTrue(close_event('1','hunt',s,falls,[]))
        self.assertFalse(close_event('2','hunt',s,falls,[]))
        records = [dict(seed='1',source='hunt',tick=384,x=-4,z=0)]
        self.assertTrue(close_event('1','hunt',s,[],records))
        self.assertFalse(close_event('1','hunt',dict(s,ticks=600),[],records))
