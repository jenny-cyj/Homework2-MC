"""Privileged teacher for collecting demonstrations. Never used by the student."""
import math
from mc_rl.expert import Expert, target_angles, wrap
from mc_rl.privileged import grid_index, GRID_CELLS, ANIMALS, MEAT_DROPS


class FieldExpert(Expert):
    def reset(self, task):
        super().reset(task)
        self.detour = 0
        self.travel_yaw = 0.
        self.last_resource = None
        self.last_position = None
        self.idle = 0
        self.last_ore = None
        self.tunnel_steps = 0
        self.survival_sword_tries = 0

    def get_sword(self, state, priv, tracker):
        # Survival can still succeed when a remembered table is unusable.
        # Avoid spending the entire daylight period repeating a failed recipe.
        if self.task.name not in ('nightfall', 'survive_day') or state['wooden_sword']:
            return super().get_sword(state, priv, tracker)
        if self.survival_sword_tries >= 3:
            if state['dist'] > 12:
                return self.go_home(state, self.mem)
            return self.wander(state, priv)
        action = super().get_sword(state, priv, tracker)
        if action == 'craft_sword':
            self.survival_sword_tries += 1
        return action

    @staticmethod
    def clearance(state, priv, yaw):
        """Number of usable half-block samples ahead, ignoring one-block steps."""
        grid = (priv or {}).get('grid')
        if grid is None or len(grid) != GRID_CELLS:
            return 0
        theta = math.radians(yaw)
        ox, oz = state['x'] % 1, state['z'] % 1
        last = 0
        for i in range(1, 17):
            x = math.floor(ox - math.sin(theta)*i*.5)
            z = math.floor(oz + math.cos(theta)*i*.5)
            col = [int(grid[grid_index(x,y,z)]) for y in range(-3,6)]
            candidates = [h for h in range(max(-2,last-1),min(3,last+1)+1)
                          if col[h+2] not in (1,7,8) and col[h+3:h+5]==[1,1]]
            if not candidates:
                return i-1
            last = min(candidates,key=lambda h:abs(h-last))
        return 16

    def choose_heading(self, state, priv, avoid_front=False):
        turns = (60,-60,120,-120,180) if avoid_front else (0,60,-60,120,-120,180)
        return max((wrap(state['yaw']+turn) for turn in turns),
                   key=lambda yaw:self.clearance(state,priv,yaw))

    def sprint_jump(self, state, priv):
        # Avoid running in place. Look farther than a single walking step.
        if self.in_danger(state):
            return self.go_home(state, self.mem)
        if abs(state['pitch']) > 20:
            return 'look_level'
        if self.clearance(state,priv,state['yaw']) < 7 or state['stuck'] >= 2:
            yaw = self.choose_heading(state,priv)
            turn = self._turn_towards(state,yaw)
            if turn:
                return turn
            if self.clearance(state,priv,yaw) < 4:
                return self._go(state,priv) if not self._hazard_ahead(state,priv) else 'turn_right_big'
        return 'sprint_jump'

    def hunt(self, state, priv):
        if state['wooden_sword'] >= 1 and state['hand'] != 'wooden_sword':
            return 'equip_sword'
        ray = priv.get('ray')
        if ray and ray['hit']=='entity' and ray['type'] in ANIMALS and ray['distance']<=3.1:
            return 'attack'
        # A nearby animal behind a wall or far below ground isn't within sword reach.
        entities = [e for e in priv.get('entities',[]) if abs(e['dy']) <= 4]
        targets = ([e for e in entities if e['name'] in MEAT_DROPS] or
                   [e for e in entities if e['name'] in ANIMALS])
        if not targets:
            return self.wander(state,priv)
        target = min(targets,key=lambda e:math.hypot(e['dx'],e['dz'])+1.8*abs(e['dy']))
        yaw,pitch,dist = target_angles(target['dx'],target['dy']+.6,target['dz'])
        turn = self._turn_towards(state,yaw)
        if turn:
            return turn
        if target['name'] in MEAT_DROPS or dist>2.2:
            if abs(state['pitch'])>30:
                return 'look_level'
            if dist>3 and self._hazard_ahead(state,priv):
                return self.start_detour(state,priv)
            return self._go(state,priv)
        look = self._pitch_towards(state,pitch,tolerance=11)
        if look:
            return look
        if ray and ray['hit']=='block' and ray['distance']<dist and ray['type'] in ('leaves','dirt'):
            return 'chop'
        if dist < .6 or abs(target['dy'])>1.6:
            return 'back'
        return 'attack' if self.idle%4!=3 else 'forward'

    def start_detour(self, state, priv):
        self.travel_yaw = self.choose_heading(state,priv,avoid_front=True)
        self.detour = 7
        self.idle = 0
        return self._turn_towards(state,self.travel_yaw) or 'back'

    def act(self, state, priv, mem, tracker):
        self.mem = mem
        name = self.task.name
        if name=='tools' and tracker.complete:
            return 'equip_pickaxe' if state['hand']!='wooden_pickaxe' else 'noop'
        if state['air']<290 or self.escape_remaining or name in ('shelter','survive_day','nightfall'):
            return super().act(state,priv,mem,tracker)
        if name=='eat' and state['meat'] and state['food']<20:
            return self.eat(state)
        if name == 'torch':
            # Coal drops can be picked up after the pickaxe breaks.
            if state['torch'] >= 1:
                return 'place_torch'
            if state['coal'] >= 1:
                if state['stick'] >= 1:
                    return 'craft_torch'
                if state['planks'] >= 2:
                    return 'craft_stick'
                if state['log'] >= 1:
                    return 'craft_planks'
        if name=='torch' and state['wooden_pickaxe']:
            return self.mine(state,priv,mem,tracker)
        # Count local loops, including those in which the player merely jumps and turns.
        point = (state['x'], state['z'])
        resource = tuple(state[k] for k in ('log','planks','crafting_table','wooden_sword','meat'))
        if (resource!=self.last_resource or self.last_position is None or
                math.dist(point,self.last_position)>3.5):
            self.idle = 0
            self.last_position = point
            if resource!=self.last_resource:
                self.detour = 0
            self.last_resource = resource
        else:
            self.idle += 1
        if self.detour:
            self.detour -= 1
            turn = self._turn_towards(state,self.travel_yaw)
            if turn:
                return turn
            if self._hazard_ahead(state,priv):
                self.detour = 0
                return 'back'
            return 'look_level' if abs(state['pitch'])>25 else self._go(state,priv)
        if self.idle>=18 and not state['crafting_table']:
            return self.start_detour(state,priv)
        return super().act(state,priv,mem,tracker)

    def next_dig(self, state, priv):
        # Avoid drilling straight into an observed cavity or fluid. Turn to
        # cut a side passage if rock is within reach, then move onto its floor.
        grid = priv.get('grid')
        if grid is None or len(grid) != GRID_CELLS:
            return 'dig_down'
        below = [int(grid[grid_index(0, y, 0)]) for y in (-1, -2, -3)]
        if not (any(v in (7,8) for v in below) or below[-2:] == [1,1]):
            return 'dig_down'
        if abs(state['pitch']) > 45:
            return 'look_level'
        if self._hazard_ahead(state, priv):
            return 'turn_right_big'
        ray = priv.get('ray') or {}
        if ray.get('hit') == 'block' and ray['distance'] < 2.5:
            return 'chop'
        if state['stuck'] >= 2 and state['pitch'] < 30:
            return 'look_down'
        return 'forward'

    def mine(self,state,priv,mem,tracker):
        if state['coal'] or state['torch'] or state['hand']!='wooden_pickaxe':
            return super().act(state,priv,mem,tracker)
        ore = [p for p in self._blocks(priv,('coal_ore',))
               if -2.5<=p[1]<=3.6 and self._key(state,p) not in self.blacklist]
        if not ore:
            return self.next_dig(state,priv)
        # At the bottom of a shaft, mine a short horizontal passage towards coal.
        goal = min(ore,key=lambda p:math.hypot(p[0],p[2])+.75*abs(p[1]-1))
        yaw,_,dist = target_angles(*goal)
        key = self._key(state,goal)
        if key!=self.last_ore:
            self.last_ore,self.tunnel_steps = key,0
        self.tunnel_steps += 1
        if self.tunnel_steps>44:
            self.blacklist.add(key)
            return self.next_dig(state,priv)
        if dist<2.5 or (priv.get('ray') or {}).get('type')=='coal_ore':
            return self.chop_toward(state,priv,('coal_ore',))
        turn = self._turn_towards(state,yaw)
        if turn:
            return turn
        if self._hazard_ahead(state,priv):
            self.blacklist.add(key)
            return 'turn_right_big'
        if abs(state['pitch'])>50:
            return 'look_level'
        if state['stuck']<2:
            return 'forward'
        if state['pitch']<20 and (priv.get('ray') or {}).get('distance',9)>2.3:
            return 'look_down'
        if state['pitch']>=20 and self.tunnel_steps%4==0:
            return 'look_level'
        return 'chop'
