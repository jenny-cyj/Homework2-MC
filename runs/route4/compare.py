from play import *
if __name__=='__main__':
    require_java8()
    ensure_display()
    m=json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    seeds=[7402,7403]
    assert not set(seeds)&set(EVAL_SEEDS).union(*m['raw_seeds'].values())
    # Reuse unchanged BC wood and craft games on these same world seeds.
    jobs=[(n,t,s) for t in ('wood','craft','tools','shelter','survive_day')
          for s in seeds for n in (('prototype',) if t in ['wood','craft'] else ('bc','prototype'))]
    (D/'plan.json').write_text(json.dumps(jobs))
    with mp.get_context('spawn').Pool(3,initializer=init) as pool:
        for row in pool.imap_unordered(play,jobs):
            print('saved',row['model'],row['task'],row['seed'],flush=True)
        pool.close()
        pool.join()
