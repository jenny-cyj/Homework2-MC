"""Small manually reviewed dev slices. The x coordinate is a coarse bow reference, not a body box."""
import argparse,cv2,csv
from pathlib import Path
from archer import proposals
from confirm import confirm
bow_x={8682:56,8686:50,8687:48,8688:20,8689:8,8724:44,8770:455,8772:456,8778:380,
       8784:356,8790:258,8796:128,8802:258,8814:187,8820:45,8822:45,8904:498,9036:178,
       9042:145,9048:180,9051:218,9065:425,9138:442,9139:438,9140:449,9141:456,9150:471}
absent=[8874,8946,8964,8994,9006,9134,9135,9142,9144]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('frames',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    from cave import Cave
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net=Cave(args.checkpoint,with_wolf=False)
    photos={int(p.stem):p for p in args.frames.iterdir() if p.suffix.lower() in ('.jpg','.png') and p.stem.isnumeric()}
    with args.output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['tick','reference_bow_x','y8_skeleton_max_ge_003','y8_trigger','bow_x','bow_y','hint_in_band','extra_score','extra_side','extra_cx','extra_cy','extra_w','extra_h'])
        for t in sorted(list(bow_x)+absent):
            rgb=cv2.imread(str(photos[t]))[:,:,::-1].copy()
            pred=net.hostiles(rgb)
            sk=[(q,b[3]) for k,q,b in pred if k=='skeleton']
            opts=proposals(rgb)
            x,y=([round(u*512) for u in opts[0]['box'][:2]] if opts else ['',''])
            more=confirm(net,rgb,opts[0]['box']) if opts else []
            values=[more[0]['score'],more[0]['side'],*(round(u*512) for u in more[0]['box'])] if more else ['']*6
            w.writerow([t,bow_x.get(t,''),max([s[0] for s in sk],default=''),int(any(q>=.6 and h>=.043 for q,h in sk)),x,y,
                        int(bool(opts) and abs(x-bow_x.get(t,-999))<=52),*values])
            f.flush()
if __name__=='__main__':main()
