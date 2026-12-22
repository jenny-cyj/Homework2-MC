"""Estimate camera intrinsics from block edges and compare depth projections offline."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import cv2
import numpy as np

from scripts.depth_compare import (geometry, save, confusion, DROP, WALL, flags,
                                   events, per_map, height_check, summaries, ARMS)
from scripts.depth_infer import BASE, SAMPLES, MODELS, digest, read


FOCAL = np.arange(50.,451.)


def line_scores(segments, yaw, pitch):
    """Fit the three world axes in a pinhole camera, assuming zero roll.

    A projected line should pass through the vanishing point of one axis.
    Homogeneous coordinates also cover vanishing points at infinity.
    """
    if segments is None:
        return np.zeros(len(FOCAL))
    y,p = np.deg2rad([yaw,pitch])
    a,b,c,d = segments.reshape(-1,4).T
    u,v = c-a,d-b
    x,y0 = (a+c)*.5-255.5,(b+d)*.5-255.5
    length = np.hypot(u,v)
    ok = (length>25) & (abs(x*v-y0*u)>12*length)
    x,y0,u,v,length = [z[ok,None] for z in (x,y0,u,v,length)]
    errors = []
    for vx,vy,vz in [(-np.cos(y),np.sin(y)*np.sin(p),-np.sin(y)*np.cos(p)),
                     (-np.sin(y),-np.cos(y)*np.sin(p),np.cos(y)*np.cos(p)),
                     (0,np.cos(p),np.sin(p))]:
        dx,dy = FOCAL*vx-x*vz,FOCAL*vy-y0*vz
        errors.append(np.abs(dx*v-dy*u)/(length*np.hypot(dx,dy)+1e-7))
    err = np.min(errors,axis=0)
    return np.sum(length*np.exp(-.5*(err/.012)**2),axis=0)


def calibrate(root,frames):
    scores = defaultdict(list)
    detector = cv2.createLineSegmentDetector()
    for r in frames:
        if r['sample'] not in ('interval','high','fall','tilt'):
            continue
        src = (root/'tilt_controls' if r['sample']=='tilt' else SAMPLES)/'rgb'/r['file']
        lines = detector.detect(cv2.imread(str(src),cv2.IMREAD_GRAYSCALE))[0]
        score = line_scores(lines,float(r['yaw']),float(r['pitch']))
        scores[r['sample']].append(score-score.min())
    out = []
    for sample,series in scores.items():
        total = np.sum(series,axis=0)
        if np.ptp(total)==0:
            raise ValueError('Uninformative view group: '+sample)
        focal = float(FOCAL[np.argmax(total)])
        out.append(dict(sample=sample,n=len(series),focal_px=focal,
                        degrees=round(float(2*np.rad2deg(np.arctan(256/focal))),3)))
    save(root/'camera.csv',out)
    # Use only the fixed sample to estimate the field of view.
    return round(next(r['degrees'] for r in out if r['sample']=='interval'))


def reproject(root,frames,fov):
    for r in frames:
        for m in MODELS:
            file = Path(r['file']).stem+'.npy'
            path = (root/'tilt_controls'/(m+'_'+file) if r['sample']=='tilt' else root/m/file)
            d,w = geometry(np.load(path,allow_pickle=False),float(r['pitch']),fov=fov)
            r[m+'_wide'] = d
            r[m+'_wide_distance'] = w
            r[m+'_crop'] = None
            r[m+'_crop_distance'] = None
    for m in MODELS:
        by_name = {r['file']:r for r in frames}
        for folder in (root/'crop'/m,root/'fixed/crop'/m):
            if not (folder/'results.csv').exists():
                continue
            predictions = read(folder/'results.csv')
            for pred in predictions:
                r = by_name[pred['file']]
                file = Path(r['file']).with_suffix('.npy')
                if digest(folder/file)!=pred['sha256'] or r[m+'_crop'] is not None:
                    raise ValueError('Crop hash mismatch or duplicate')
                r[m+'_crop'] = float(pred['depth'])
                r[m+'_crop_distance'] = float(pred['distance']) if pred['distance'] else None
                pred['sample'] = 'early' if r.get('early')=='1' else (
                    'slope' if r.get('safe_slope')=='1' else r['sample'])
            if folder.parent.parent==root/'fixed':
                save(folder/'results.csv',predictions)


def fixed_metrics(frames):
    fixed = [r for r in frames if r['sample']=='interval']
    result = []
    for projection in ('depth','wide','crop'):
        for model in MODELS:
            d = model+'_'+projection
            w = model+('_distance' if projection=='depth' else '_'+projection+'_distance')
            if not all(r[d] is not None for r in fixed):
                continue
            for label,key,fn in [('drop',d,lambda v:v>=DROP),('obstacle',w,lambda v:v<WALL)]:
                decision = lambda r: r[key] not in ('',None) and fn(float(r[key]))
                result.append(dict(projection=projection,model=model,task=label,
                                   **confusion(fixed,label,decision)))
    return result


def crop_reports(root,frames):
    """Rescore only observations eligible for the three primary endpoints."""
    paired = {}
    for src in frames:
        if src['sample']=='tilt':
            continue
        r = dict(src)
        needed = r['sample'] in ('interval','high') or r.get('early')=='1'
        r.pop('event')
        r.pop('early')
        r['probe'],r['safe_slope'] = int(r['probe']),int(r['safe_slope'])
        for m in MODELS:
            if needed and r[m+'_crop'] is None:
                raise ValueError('Missing crop: '+r['file'])
            r[m+'_depth'],r[m+'_distance'] = r[m+'_crop'],r[m+'_crop_distance']
        for m in ARMS:
            r.update({m+'_'+k:v for k,v in flags(r,m).items()})
        paired[r['file']] = r
    falls,groups = events(paired,read(SAMPLES/'fall_windows.csv'))
    rows = list(paired.values())
    save(root/'crop_events.csv',falls)
    save(root/'crop_maps.csv',per_map(rows,falls))
    save(root/'crop_height.csv',height_check(rows,groups))
    # The two reference frames at the window start were deliberately excluded.
    # Avoid presenting their incomplete single-frame scores.
    _,metrics,sweep = summaries(rows,groups)
    save(root/'crop_metrics.csv',metrics)
    save(root/'crop_thresholds.csv',sweep)


def summary(frames):
    result = []
    early = defaultdict(list)
    for r in frames:
        if r.get('early')=='1':
            early[r['event']].append(r)
    groups = dict(high=[r for r in frames if r['sample']=='high'],
                  tilt=[r for r in frames if r['sample']=='tilt'],
                  slope=[r for r in frames if r.get('safe_slope')=='1'],
                  safe=[r for r in frames if r['sample']=='interval' and r['ordinary']=='1'],
                  negative=[r for r in frames if r['sample']=='interval' and r['drop']=='0'])
    for mode in ('depth','wide','crop'):
        for model in MODELS:
            key = model+'_'+mode
            if not any(r[key] is not None for r in frames):
                continue
            for threshold in (2.,DROP,4.):
                def hit(r):
                    return float(r[key])>=threshold
                def stops(r):
                    return r.get('v2_pause')=='1' or hit(r)
                def gate(r):
                    return hit(r) if r['reason']=='height' else r.get('v2_pause')=='1'
                def count(predicate):
                    return sum(any(map(predicate,g)) for g in early.values())
                out = dict(projection=mode,model=model,threshold=threshold,early=count(hit),
                           with_water=count(lambda r:r['v2_alert']=='1' or hit(r)),
                           with_probe=count(stops),height_gate=count(gate),
                           high_gate=sum(map(gate,groups['high'])))
                for name,items in groups.items():
                    if any(r[key] is None for r in items):
                        out[name] = None
                    else:
                        out[name] = sum(map(hit,items))
                out['events'] = ' '.join(e for e,g in early.items() if any(map(hit,g)))
                result.append(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    root = BASE/args.run
    frames = [r for r in read(root/'frames.csv') if r['reason']]
    frames += [dict(r,sample='tilt') for r in read(root/'tilt_controls/scores.csv')]
    fov = calibrate(root,frames)
    reproject(root,frames,fov)
    crop_reports(root,frames)
    out = summary(frames)
    save(root/'projections.csv',out)
    save(root/'projected_metrics.csv',fixed_metrics(frames))
    fields = ['file','sample','pitch']+[m+'_'+k for m in MODELS
                                      for k in ('depth','wide','wide_distance','crop','crop_distance')]
    save(root/'projected_frames.csv',[{k:r[k] for k in fields} for r in frames])
    for r in out:
        if r['threshold']==DROP:
            print(*list(r.values())[:-1])
    for name in ('depth_fov','depth_review','depth_crop','depth_fixed'):
        shutil.copyfile(Path(__file__).with_name(name+'.py'),root/'sources/scripts'/(name+'.py'))


if __name__=='__main__':
    main()
