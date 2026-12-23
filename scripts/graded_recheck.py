"""Replace only trials with pre-policy displacement. Preserve all original results."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.graded_course import RUN, SPECIES, name
from scripts.report_navigation import BASE, check_plan, read

START = [.5,64.,.5,0.,0.,'wooden_sword']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=RUN)
    args = parser.parse_args()
    root = BASE/args.run
    plan = check_plan(root)
    todo = []
    for case in plan['cases']:
        if case['lane'] not in SPECIES:
            continue
        folder = root/name(case)
        if not (folder/'result.json').exists() or read(folder/'result.json')['start']==START:
            continue
        dest = root/'exact'/name(case)
        if not (dest/'result.json').exists():
            todo.append((case,dest))
    if not todo:
        return

    from scripts.navigation_course import (NavCourse, trial, SEED, freeze, require_java8,
        ensure_display, torch, SurviveDayWrapper)
    freeze(root/'exact',dict(seed=SEED,source=root.name,start=START),
           ['graded_recheck.py','navigation_course.py','h5_course.py','h3_handoff.py'])
    files = check_plan(root/'exact')['files']
    if any(plan['files'].get(k)!=v for k,v in files.items() if k!='scripts/graded_recheck.py'):
        raise RuntimeError('Run using original policy and weights')
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env = SurviveDayWrapper(NavCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case,dest in todo:
            trial(env,case['lane'],case['version'],dest)
            if read(dest/'result.json')['start']!=START:
                raise RuntimeError('Repeated displacement. Preserve both trials and report separately.')
    finally:
        env.close()


if __name__=='__main__':
    main()
