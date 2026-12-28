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

def tilted_veto(rgb,box,old):
    """Estimate a small in-plane correction from the nose bridge displacement."""
    x,y,w,h,score=box[:5]
    if not (.10<=w<=.66 and .21<=h<=.84 and .24<=w/h<=1.12 and score>=.25
            and sum(old[:4])<.55 and old[4]<.44 and abs(x-.5)<min(.13,w*.5)
            and abs(y-.5)<h*.5+.055):
        return False
    x0,y0,x1,y1=[round(v*512) for v in (x-w*.5,y-h*.5,x+w*.5,y+h*.5)]
    if min(x0,y0)<0 or max(x1,y1)>517:return False
    crop=rgb[y0:y1,x0:x1]
    r,g,b=crop.astype(np.int16).transpose(2,0,1)
    tan=(r>124)&(r>g+9)&(g>b+3)&(r-b<98)&(g>r*.6)
    n,_,props,centers=cv2.connectedComponentsWithStats(tan.astype(np.uint8))
    if n<2:return False
    i=1+int(np.argmax(props[1:,4]))
    _,_,width,height,area=props[i]
    if area<.035*crop.shape[0]*crop.shape[1] or height<width*1.05:return False
    dx,dy=centers[i]-np.array([x*512-x0,y*512-y0])
    if dy<.12*h*512:return False
    angle=-float(np.degrees(np.arctan2(dx,dy)))
    if not 2<=abs(angle)<=21:return False
    # A slightly off-centre box changes the angle estimate. Check both sides.
    for scale in (1.,.75,1.35):
        mat=cv2.getRotationMatrix2D((x*512,y*512),max(-21.,min(21.,angle*scale)),1.)
        aligned=cv2.warpAffine(rgb,mat,(512,512))
        if muzzle_veto(aligned,box,old):return True
    return False

def profile_veto(rgb,box,old):
    """Close profile. Require two dark eyes, pale brow, long tan bridge and black tip."""
    x,y,w,h,q=box[:5]
    if not (.14<=w<=.64 and .20<=h<=.74 and .35<w/h<1.32 and q>=.24
            and abs(x-.5)<min(.12,w*.5) and abs(y-.5)<h*.5+.055
            and old[1]<.76 and max(old[0],old[2],old[3])<.32):
        return False
    x0,y0=max(0,int((x-.55*w)*512)),max(0,int((y-.55*h)*512))
    x1,y1=min(512,int((x+.55*w)*512)),min(512,int((y+.63*h)*512))
    a=rgb[y0:y1,x0:x1].astype(np.int16)
    r,g,b=a.transpose(2,0,1)
    tan=(r>124)&(r>g+9)&(g>b+3)&(r-b<98)&(g>r*.6)
    pale=(a.min(2)>126)&(np.ptp(a,axis=2)<36)
    black=a.max(2)<42
    def components(mask):
        props=cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
        # Reject noisy backgrounds instead of searching many arbitrary pairs.
        return [tuple(map(int,item)) for item in props if item[4]>=16 and item[4]>=item[2]*item[3]*.56]
    dark=components(black)
    if not 3<=len(dark)<=26:return False
    for u,v,s,t,area in components(tan):
        if not (20<=s<=104 and .84*s<t<2.2*s and .12*h*512<t<.61*h*512 and
                .5*s<v and abs((u+x0+s/2)/512-x)<w*.41):
            continue
        if pale[int(v-.5*s):int(v-.12*s),u:u+s].mean()<.53:continue
        eyes=[]
        tip=False
        for i,j,ww,hh,_ in dark:
            dx,dy=(i+ww*.5-u)/s,(j+hh*.5-v)/s
            if .18<ww/s<.48 and .06<hh/s<.39 and .18<dx<.82 and abs(dy-t/s)<.27:
                tip=True
            if .14<ww/s<.43 and .06<hh/s<.34 and -.19<dy<.22 and -.18<dx<1.19:
                eyes.append((dx,dy,ww))
        if not tip:continue
        for ex,ey,ew in eyes:
            for fx,fy,fw in eyes:
                if .51<fx-ex<1.02 and abs(fy-ey)<.12 and .64<ew/fw<1.57:
                    return True
    return False


def oblique_veto(rgb,box,old):
    """Use the eye line as a local reference when the long muzzle is foreshortened."""
    x,y,w,h,q=box[:5]
    if not (.14<=w<=.64 and .20<=h<=.74 and .35<w/h<1.32 and q>=.24
            and abs(x-.5)<min(.12,w*.5) and abs(y-.5)<h*.5+.055
            and old[1]<.76 and max(old[0],old[2],old[3])<.32):
        return False
    u=max(0,int((x-.72*w)*512))
    v=max(0,int((y-.56*h)*512))
    crop=rgb[v:min(512,int((y+.63*h)*512)),u:min(512,int((x+.72*w)*512))]
    r,g,b=crop.astype(np.int16).transpose(2,0,1)
    dark=np.uint8(crop.max(axis=2)<42)
    stats=cv2.connectedComponentsWithStats(dark)[2][1:]
    dots=[(i+.5*a,j+.5*bw,int(a),int(bw)) for i,j,a,bw,n in stats
          if 5<=a<=36 and 3<=bw<=38 and .56*a*bw<=n and n>=22]
    if not 3<=len(dots)<=12:return False
    tan=(r>117)&(r>g+8)&(g>b+2)&(r-b<98)&(g>r*.6)
    pale=(crop.min(2)>122)&(np.ptp(crop,axis=2)<36)
    for l,top,a,ah in dots:
        for right,bot,d,dh in dots:
            dx,dy=right-l,bot-top
            if not (17<=dx<=76 and .055*dx<abs(dy)<.43*dx and
                    .23*dx<min(a,d) and max(a,d)<.51*dx and .61<ah/dh<1.65 and
                    .16*dx<min(ah,dh) and max(ah,dh)<.58*dx):continue
            mid=(l+dx*.5,top+dy*.5)
            if abs((mid[0]+u)/512-x)>w*.40 or abs((mid[1]+v)/512-y)>h*.36:continue
            for nx,ny,nw,nh in dots:
                if not (.28*dx<nw<.68*dx and .20*dx<nh<.72*dx):continue
                tx,ty=nx-mid[0],ny-mid[1]
                span=dx*dx+dy*dy
                if not (.90<(dx*ty-dy*tx)/span<1.90 and abs(dx*tx+dy*ty)<.65*span):continue
                # A coordinate system anchored at the two eyes and the black tip.
                tri=np.float32([[l,top],[right,bot],[nx,ny]])
                m=cv2.getAffineTransform(tri,np.float32([[10,20],[42,20],[26,52]]))
                face=cv2.warpAffine(tan.astype(np.uint8),m,(52,64),flags=cv2.INTER_NEAREST)
                if min(face[26:44,12:20].mean(),face[26:44,32:40].mean())<.48:continue
                core=face[28:43,24:28].mean()
                if core>.75 or core+.10>min(face[26:44,12:20].mean(),face[26:44,32:40].mean()):continue
                brow=cv2.warpAffine(pale.astype(np.uint8),m,(52,64),flags=cv2.INTER_NEAREST)
                if brow[4:13,10:42].mean()>.64:return True
    return False
