"""Follow-up: finish a promising approach when the normal wood budget expires."""
from mc_rl.day_terrain import TerrainDay


class GraceDay(TerrainDay):
    def reset(self):
        super().reset()
        self.WOOD_LIMIT = TerrainDay.WOOD_LIMIT

    def decide(self, pov, s):
        if (not self.hunting and not self.retired and self.stage == 'wood'
                and TerrainDay.WOOD_LIMIT <= s['ticks'] < TerrainDay.WOOD_LIMIT + 64
                and self.phase in ('approach','align','chop','clear','refine','pickup')
                and s['air'] >= 292 and s['life'] > 10 and s['food'] > 10
                and max(self.best_logs,s['log']) < 3):
            self.WOOD_LIMIT = TerrainDay.WOOD_LIMIT + 800
        return super().decide(pov, s)
