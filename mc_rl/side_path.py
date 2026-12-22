"""H5.1. Keep the frozen H5 chase and distinguish horizon sky in the side check."""
import cv2

from mc_rl.day_safety import GroundView
from mc_rl.focus import FocusedAim


def side_clear(sector,state):
    view=GroundView(sector)
    h=len(view.water)
    if (view.danger(sector,state) or view.hot[int(.43*h):].any()
            or view.water[int(.59*h):].any()):
        return False
    # The horizon can appear below y=.5. Only ignore blue components in
    # that narrow strip if they extend well above the horizon, like sky.
    _,_,stats,_=cv2.connectedComponentsWithStats(view.water.astype('uint8'))
    for _,top,_,height,_ in stats[1:]:
        if top>=.40*h and top+height>h//2:
            return False
    return True


class SidePathAim(FocusedAim):
    def choose_pursuit(self,s,box):
        action=super().choose_pursuit(s,box)
        # Recheck the chosen half before the parent movement and hazard vetoes.
        if (self.flank and s['ticks']<self.side_until and self.phase=='close_in'
                and action in ('forward','forward_jump') and abs(s['pitch'])<=10
                and box[4]>=.30):
            half=self.frame.shape[1]//2
            sector=self.frame[:,:half] if self.flank=='left' else self.frame[:,half:]
            self.side=self.flank if side_clear(sector,s) else None
        return action
