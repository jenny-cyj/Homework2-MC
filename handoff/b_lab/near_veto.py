"""Reject overlapping high-background queries with a paired ear pattern.
A veto is an uncertain non-prey decision, never a positive wolf classification.
"""
import cv2
import numpy as np

def near_nonprey(rgb,b,old):
    x,y,w,h,score=b[:5]
    if not (.32<=score and .115<=w<=.68 and .25<=h<=.84 and
            .33<=w/h<=1.25 and .40<=y<=.86 and abs(x-.5)<min(.135,w*.5)
            and abs(y-.5)<h*.5+.055 and old[6]>=.65 and sum(old[:4])<.22):
        return False
    x1,y1,x2,y2=[round(u*512) for u in (x-w/2,y-h/2,x+w/2,y+h/2)]
    if x1<0 or x2>512 or y1<0 or y2>518:return False
    view=cv2.resize(rgb[y1:y2,x1:x2],(48,80),interpolation=cv2.INTER_AREA).astype(np.int16)
    lum=view.mean(axis=2)
    white=(lum>115)&(np.ptp(view,axis=2)<32)
    if white.mean()<.24:return False
    # Two similar dark ears separated by a lighter stripe, on pale fur.
    left=lum[:,5:16].mean(axis=1)
    right=lum[:,32:43].mean(axis=1)
    center=lum[:,20:28].mean(axis=1)
    both=(np.maximum(left,right)<center*.69)&(center>128)&(np.abs(left-right)<45)
    mask=white[:,13:35].mean(axis=1)>.58
    for i in range(14,59):
        if both[i:i+5].sum()>=4 and mask[i-12:i].sum()>=6 and mask[i+5:i+20].sum()>=6:
            return True
    return False
