"""Lightweight bow evidence in dim scenes. A proposal covers the bow, not the entire mob."""
import cv2
import numpy as np

def proposals(rgb):
    if rgb.shape != (512,512,3) or rgb.dtype != np.uint8:
        raise ValueError("Archer needs 512x512 RGB uint8")
    thumb=rgb[::8,::8].astype(np.int16)
    if thumb.mean()>54:return []
    r,g,b=thumb.transpose(2,0,1)
    wet=np.mean((b>r+9)&(b>g+6))
    gray=np.mean((np.ptp(thumb,axis=2)<=4)&(g>4))
    warm=np.mean((r>b+5)&(g>b)&(r>g+1))
    if gray<.08 or warm>.13 or np.mean(g>r+9)>.15:return []
    if wet<.025 and (warm>.047 or gray<.31):return []
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    mask=((r>=g+2)&(r>=b+5)&(g>=b+1)&(g*10>=r*4)&(g*10<=r*9)&(b*10<r*7)&(r>6)&(r<125))
    area=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    count,lab,props,_=cv2.connectedComponentsWithStats(area)
    out=[]
    for i in np.where((props[:,3]>=26)&(props[:,4]>85))[0]:
        if i==0:continue
        x,y,w,h,n=map(int,props[i])
        if not .17<=w/h<=.99 or not .046<n/(h*h)<.29 or y>.78*512:continue
        yy,xx=np.where(lab[y:y+h,x:x+w]==i)
        yy=yy.astype(float)
        u=yy-yy.mean()
        slope=float(np.dot(u,xx)/(np.dot(u,u)+1e-6))
        if not -.81<slope<-.035:continue
        spread=float(np.std(xx-slope*yy)/h)
        straight=spread<.088 and abs(slope)<.61
        drawn=(spread<=.17 and -.68<slope<-.21 and wet>.035 and h>=44 and w>=h*.53)
        if not (straight or drawn):continue
        # Short diagonal shafts without a curve also occur on flying arrows.
        if straight and h<44 and w/h>.54:continue
        # Dark, nearly solid inventory geometry can border dropped wooden tools.
        cx,cy=x+w//2,y+h//2
        near=rgb[max(0,cy-h):cy+h:3,max(0,cx-h):cx+h:3]
        if (near.max(axis=2)<5).mean()>.18:continue
        x1=max(0,x-int(h*.55))
        x2=min(512,x+w+int(h*.65))
        y1=max(0,y-h//3)
        y2=min(512,y+h+h//3)
        region=rgb[y1:y2:2,x1:x2:2].astype(np.int16)
        pale=(np.ptp(region,axis=2)<5)&(region[:,:,1]>6)
        if pale.mean()<.08:continue
        # A grey surface alone is weak evidence. Require either a blue water
        # boundary or an elongated bow with a narrow shaft in a neutral cave.
        if wet<.025 and (not straight or h<58 or w/h>.55 or spread>.061):continue
        out.append({'box':[(x+w/2)/512,(y+h/2)/512,w/512,h/512],
            'slope':round(slope,3),'spread':round(spread,3),'shape':'shaft' if straight else 'drawn',
            'pale':round(float(pale.mean()),3),'wet':round(float(wet),3)})
    return sorted(out,key=lambda q:-q['box'][3])[:3]

class BowWatch:
    """Agree in viewing direction and vertical angle on two observed frames."""
    def __init__(self,active=False):
        self.active=active
        self.reset()

    def reset(self):
        self.last=[]
        self.next_tick=0
        self.until=0

    def check(self,t,rgb,s,log,priority):
        if t<self.next_tick and not log['hit']:return False
        self.next_tick=t+3
        boxes=proposals(rgb)
        log['bow_hints']=boxes
        # Center ray in degrees, assuming the normal 70 degree square view.
        rays=[(s['yaw']+float(np.degrees(np.arctan((x-.5)*1.4))),
               s['pitch']+float(np.degrees(np.arctan((y-.5)*1.4)))) for x,y,_,_ in (q['box'] for q in boxes)]
        self.last=[item for item in self.last if 0<t-item[0]<=8]
        pair=any(abs((a-c+180)%360-180)<12 and abs(b-d)<12
                 for a,b in rays for _,c,d in self.last)
        log['bow_pair']=pair
        self.last.extend((t,a,b) for a,b in rays)
        if priority:
            self.last=[]
            log['bow_defer']=bool(boxes)
        if not (pair and self.active and not priority and t>=self.until):return False
        self.until=t+80
        return True
