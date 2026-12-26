"""Evaluator counters from standard observations; never added to policy features."""

from collections import Counter, deque
from math import hypot


class TargetMetrics:
    """A stall is 8 consecutive walking ticks totalling <0.25 horizontal blocks.

    Count an event on entry, ending it when walking stops or the rolling window
    recovers. Intentional idle, aiming and attack ticks cannot create stalls.
    """

    def __init__(self):
        self.walk = deque(maxlen=8)
        self.stalled = False
        self.streak = 0
        self.counts = Counter()
        self.moves = Counter()
        self.first = self.first_movable = self.last = self.lock = None

    def step(self, before, after, command):
        moving = any(command.get(k) for k in ('forward', 'back', 'left', 'right'))
        distance = hypot(after['x'] - before['x'], after['z'] - before['z'])
        self.counts['path_milliblocks'] += round(distance * 1000)
        self.counts['water_ticks'] += int(after['air'] < 300)
        if not moving:
            self.walk.clear()
            self.stalled = False
            self.streak = 0
            return
        self.counts['moving_ticks'] += 1
        self.counts['side_ticks'] += int(bool(command.get('left') or command.get('right')))
        self.walk.append(distance)
        stalled = len(self.walk) == 8 and sum(self.walk) < .25
        if stalled:
            self.counts['stuck_events'] += int(not self.stalled)
            self.counts['stuck_ticks'] += 1
            self.streak = self.streak + 1 if self.stalled else 8
            self.counts['max_stuck_ticks'] = max(self.counts['max_stuck_ticks'], self.streak)
        else:
            self.streak = 0
        self.stalled = stalled

    def control(self, frame):
        self.counts['control_windows'] += 1
        if self.first is None:
            self.first = frame.tick
        if self.last is not None:
            self.counts['max_control_gap'] = max(self.counts['max_control_gap'], frame.tick-self.last)
        self.last = frame.tick
        if any(m not in ('keep', 'stay') for m in frame.legal_moves):
            self.counts['movable_windows'] += 1
            if self.first_movable is None:
                self.first_movable = frame.tick
        self.counts['side_windows'] += int(any(m.startswith(('left', 'right')) for m in frame.legal_moves))
        if frame.lock is not None:
            self.counts['lock_changes'] += int(self.lock is not None and self.lock != frame.lock)
            self.lock = frame.lock

    def trace(self, trace):
        self.counts['overrides'] += int('override' in trace)
        self.moves[trace.get('requested', {}).get('move', 'keep')] += 1

    def summary(self):
        keys = ('moving_ticks', 'side_ticks', 'stuck_events', 'stuck_ticks', 'max_stuck_ticks',
                'water_ticks', 'path_milliblocks', 'control_windows', 'movable_windows',
                'side_windows', 'lock_changes', 'overrides', 'max_control_gap')
        return dict(**{k: self.counts[k] for k in keys}, first_control_tick=self.first,
                    first_movable_tick=self.first_movable, requested_moves=dict(self.moves))
