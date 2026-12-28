"""A narrow veto for frontal, close animals. No positive species label."""
import cv2
import numpy as np

def muzzle_veto(rgb,b,old):
    x,y,w,h,score=b[:5]
    if not (score>=.25 and .10<=w<=.66 and .21<=h<=.84 and .24<=w/h<=1.12
            and abs(x-.5)<min(.13,w*.5) and abs(y-.5)<h*.5+.055
            and sum(old[:4])<.55 and old[4]<.44):
        return False
    x0,y0,x1,y1=[round(v*512) for v in (x-w*.5,y-h*.5,x+w*.5,y+h*.5)]
    if min(x0,y0)<0 or max(x1,y1)>517:return False
    v=cv2.resize(rgb[y0:y1,x0:x1],(48,80),interpolation=cv2.INTER_AREA).astype(np.int16)
    r,g,b=v.transpose(2,0,1)
    lum=v.mean(axis=2)
    white=(lum>121)&(np.ptp(v,axis=2)<35)
    tan=(r>124)&(r>g+9)&(g>b+3)&(r-b<98)&(g>r*.6)
    if white[:55].mean()<.20 or tan.mean()<.035:return False
    # Two raised dark ears separated by light fur.
    l=lum[:,6:16].mean(1)
    c=lum[:,20:28].mean(1)
    u=lum[:,32:42].mean(1)
    ears=(np.maximum(l,u)<c*.68)&(c>120)&(np.abs(u-l)<56)
    for i in range(9,46):
        if ears[i:i+5].sum()<3 or white[i+6:i+19,9:39].mean()<.52:continue
        # A beige vertical bridge with the dark nose flanked by lighter cheeks.
        for j in range(i+21,73):
            if tan[j-10:j,17:31].mean()<.49:continue
            for k in (18,22,26,30):
                nose=lum[j:j+6,k-3:k+3]
                if (nose<82).mean()<.78:continue
                if min(tan[j:j+6,k-10:k-4].mean(),tan[j:j+6,k+4:k+10].mean())>.50:
                    return True
    return False
