"""Diagnostic only. Seek high contrast eye sockets and jaw line in dim close-ups."""
import numpy as np
import cv2

def skull(rgb):
    if rgb.shape!=(512,512,3):return None
    small=rgb[::8,::8]
    if not 8<=float(small.mean())<=42:return None
    # Threshold green, which darkens under shade and remains low on a red hit frame.
    g=cv2.resize(rgb[:,:,1],(256,256),interpolation=cv2.INTER_AREA)
    for limit in (21,16,28):
        contours=cv2.findContours((g<=limit).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[-2]
        for c in contours:
            x,y,w,h=cv2.boundingRect(c)
            if w<41 or w>146 or y<w*.48 or h>.47*w or h<.085*w:continue
            (cx,cy),(a,b),theta=cv2.minAreaRect(c)
            if a<b:a,b,theta=b,a,theta-90
            theta=(theta+90)%180-90
            if not (abs(theta)<23 and .085<b/a<.27 and cv2.contourArea(c)>.69*a*b):continue
            mat=cv2.getRotationMatrix2D((cx,cy),theta,96/a)
            mat[:,2]+=np.array([64-cx,75-cy])
            patch=cv2.warpAffine(g,mat,(128,100),borderValue=0)
            mouth=patch[72:79,22:106]
            # The eyes are separated by a pale bridge and there is a narrow cheek strip above the jaw.
            if (mouth<=limit).mean()<.88:continue
            for d in (24,30,36):
                def eye(x1,x2):
                    return min((patch[72-j:79-j,x1:x2] for j in (d-8,d-4,d,d+4,d+8)),key=lambda z:z.mean())
                left=eye(21,37)
                right=eye(84,100)
                nose=patch[72-d:79-d,52:69]
                brow=patch[51-d:61-d,24:98]
                strip=patch[73-d//2:77-d//2,24:104]
                if min((left<=limit).mean(),(right<=limit).mean())<.57:continue
                if max(left.mean(),right.mean())>mouth.mean()+7:continue
                if min(nose.mean(),brow.mean(),strip.mean())<mouth.mean()*1.52:continue
                if min((strip>limit).mean(),(brow>limit).mean())<.71:continue
                return dict(jaw=[round(cx*2),round(cy*2),round(a*2)],angle=round(theta,1),gap=d)
    return None

if __name__=='__main__':
    import argparse
    import csv
    import sys
    from pathlib import Path
    cli=argparse.ArgumentParser(description='Passive, saved-frame diagnostic only')
    cli.add_argument('folder',type=Path)
    cli.add_argument('--step',type=int,default=1)
    args=cli.parse_args()
    if args.step<1 or not args.folder.is_dir():cli.error('need an existing episode and positive step')
    frames=sorted((p for p in args.folder.iterdir() if p.suffix in ('.jpg','.png') and p.stem.isnumeric()),key=lambda p:int(p.stem))
    csvout=csv.writer(sys.stdout,lineterminator='\n')
    csvout.writerow(['tick','jaw_x','jaw_y','width','angle'])
    for p in frames[::args.step]:
        im=cv2.imread(str(p))
        if im is None or im.shape!=(512,512,3):raise ValueError(p.name)
        q=skull(im[:,:,::-1])
        csvout.writerow([int(p.stem)]+([*q['jaw'],q['angle']] if q else ['']*4))
