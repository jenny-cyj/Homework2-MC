"""Independent evaluator-only walkability check. No interaction with policy inputs."""
from collections import deque
from functools import lru_cache


def witness(job):
    if job.get('pose'):
        return None

    @lru_cache(None)
    def blocked(x,y,z):
        return next((mat!='air' for a,b,c,d,e,f,mat in reversed(job['blocks'])
                     if a<=x<=d and b<=y<=e and c<=z<=f),False)

    def stand(x,y,z):
        return blocked(x,y-1,z) and not blocked(x,y,z) and not blocked(x,y+1,z)

    start=(0,64,0)
    if not stand(*start):
        raise ValueError(f'bad spawn {job["seed"]}')
    queue=deque([[start]])
    seen={start}
    while queue:
        path=queue.popleft()
        x,y,z=path[-1]
        if y>=job['surface'] and max(abs(x),abs(z))>=job['outside']:
            return path
        for X,Z in ((x+1,z),(x-1,z),(x,z+1),(x,z-1)):
            for Y in (y,y+1,y-1):
                if Y>y and blocked(x,y+2,z):
                    continue
                if Y<y and blocked(X,y+1,Z):
                    continue
                state=(X,Y,Z)
                if state not in seen and stand(*state):
                    queue.append(path+[state])
                    seen.add(state)
    return []
