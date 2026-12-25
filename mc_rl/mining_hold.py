"""Finish breaking a targeted block, then move to the drop before changing targets."""
from mc_rl.day_safety import GroundView
from mc_rl.mining import Mining, aim
from mc_rl.woodland_v4 import angle, steer


class HoldMining(Mining):
    def reset(self):
        super().reset()
        self.follow = []
        self.hit_y = None
        self.work_heading = None
        self.table_side = None
        self.bank_turn = None

    def decide(self, pov, s):
        # Keep the original line of travel free. Place the workbench to
        # one side, then face the cleared tree column again with the tool.
        if self.start_y is None and s['air'] >= 292 and not self.escape:
            if s['crafting_table'] and not s['table_near'] and not s['wooden_pickaxe']:
                if self.work_heading is None:
                    self.work_heading = s['yaw']
                    self.table_side = self.work_heading + 90
                if not s.get('failed_places', 0):
                    turn = steer(angle(self.table_side - s['yaw']))
                    if turn:
                        self.phase = 'side_table'
                        return turn
            if s['wooden_pickaxe'] and self.work_heading is not None:
                turn = aim(s, 0) or steer(angle(self.work_heading - s['yaw']))
                if turn:
                    self.phase = 'resume_search'
                    return turn
                self.work_heading = None
        # A smooth blue opening *below* the horizon may be an exposed drop
        # or water. Stop before stepping through the end of a tunnel.
        if (self.start_y is not None and s['pitch'] >= 24 and s['air'] >= 292
                and not self.escape and not self.reason and not s['coal'] and not s['torch']):
            # Sky can still appear at the top of a pitched view. Require
            # stronger blue contrast in a band below the top margin.
            h, w = pov.shape[:2]
            r, g, b = pov[h//14:3*h//8:4, ::4].astype('int16').transpose(2, 0, 1)
            bank = ((b > r + 60) & (b > g + 40)).mean() > .04
            if s['pitch'] >= 45 and bank:
                self.follow.clear()
                self.queue_mine.clear()
                self.route = None
                self.scan = 6
                self.chase = 0
                self.failures += 1
                self.bank_turn = self.bank_turn or GroundView(pov).turn()
                if self.failures >= 6:
                    self.reason = 'wet_bank'
                    self.phase = 'stop'
                    return 'sneak'
                self.phase = 'bank'
                return self.bank_turn
            self.bank_turn = None
            center = pov[3*h//8:5*h//8, 7*w//16:9*w//16].astype(float)
            if ((center[..., 2]-center[..., 0] > 22).mean() > .55
                    or (center.max() < 7 and center.std() < 1)):
                self.follow.clear()
                self.queue_mine.clear()
                self.reason = 'unseen_floor'
                self.phase = 'stop'
                return 'sneak'
        if self.follow:
            view = GroundView(pov)
            drop = self.hit_y - s['y']
            if (s['coal'] or s['torch'] or s['air'] < 292 or s['life'] < self.last_life
                    or s['life'] <= 12 or s['hand'] != 'wooden_pickaxe'
                    or drop > 1.1 or view.lava() or view.water_path()):
                self.follow.clear()
            else:
                step = self.follow.pop(0)
                if step == 'chop':
                    self.phase = 'finish_cut'
                    return step
                if view.danger(pov, s) in ('ledge', 'blind'):
                    self.follow.clear()
                else:
                    self.phase = 'collect'
                    return step
        return super().decide(pov, s)

    def pursue(self, pov, s, view):
        action = super().pursue(pov, s, view)
        if action == 'chop':
            # Keep the camera fixed through the second swing. A 48-tick burst
            # may leave cracks without breaking the ore. Walk only on a safe view.
            self.hit_y = s['y']
            self.follow = ['chop']
            if abs(s['pitch']) <= 12 and s['y'] >= self.start_y - 1:
                self.follow.extend(['forward_jump', 'forward_jump', 'forward_jump'])
            elif 0 <= s['pitch'] <= 45:
                self.follow.append('forward')
        return action
