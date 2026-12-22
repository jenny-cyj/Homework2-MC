"""Stop pursuing animals after a hard fall or a sustained dark descent."""
from mc_rl.day_controller import DayController


class GuardedDayController(DayController):
    def reset(self):
        super().reset()
        self.dark_steps = 0
        self.hunt_height = None
        self.risk_reason = None

    def decide(self, pov, s):
        if self.hunting and not self.retired:
            if self.hunt_height is None:
                self.hunt_height = s['y']
            below = s['y'] <= self.hunt_height - 8
            dark = s['sky'] < .5 and s['light'] <= 4
            self.dark_steps = self.dark_steps + 1 if below and dark else 0
            if s['damage_recent'] >= 3:
                self.risk_reason = 'damage'
            elif self.dark_steps >= 5:
                self.risk_reason = 'dark_descent'
            if self.risk_reason:
                self.retired = True
        return super().decide(pov, s)
