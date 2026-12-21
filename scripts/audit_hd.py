"""Check the complete BC input through the disk-backed loader, without training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.imitation import load_demos
from mc_rl.features import task_of_vectors
from mc_rl.tasks import TASK_NAMES
from mc_rl.macros import MACROS
from scripts.collect_hd import write_json


def check(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    paths = sorted(folder.glob('*.npz'))
    expected = manifest['files']
    if len(paths)!=len(expected):
        raise ValueError('Unexpected file count')
    for path,entry in zip(paths,expected):
        if path.name!=entry['file'] or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('File mismatch '+path.name)
    with TemporaryDirectory(dir=folder) as tmp:
        data=load_demos(paths,frame_dir=tmp)
        groups,y=data['groups'],data['labels']
        if data['pov'].shape!=(len(y),512,512,3):
            raise ValueError('Unexpected final frame shape')
        rng=np.random.default_rng(33)
        for idx in np.array_split(rng.permutation(len(y)), (len(y)+15)//16):
            batch=data['pov'][idx]
            if batch.dtype!=np.uint8 or (batch.max(axis=(1,2,3))==0).any():
                raise ValueError('Invalid frame encountered')
        task=np.asarray(TASK_NAMES)[task_of_vectors(data['vec'])]
        if not np.all(data['mask'][np.arange(len(y)), y]):
            raise ValueError('Invalid action in output')
        for split,mask in [('train',groups%20!=1),('val',groups%20==1)]:
            if (np.unique(groups[mask]).tolist()!=manifest['seeds'][split]
                    or Counter(MACROS[i] for i in y[mask])!=manifest['actions'][split]):
                raise ValueError('Split mismatch')
            for t in TASK_NAMES:
                if int((mask & (task==t)).sum())!=manifest['stats'][split][t]['kept']:
                    raise ValueError('Task mismatch '+t)
    report=dict(files=len(paths),bytes=sum(p.stat().st_size for p in paths),raw=sum(r['raw'] for r in manifest['episodes']),
                successes=sum(int(r['success']) for r in manifest['episodes']),episodes=len(manifest['episodes']),
                train=int((groups%20!=1).sum()),val=int((groups%20==1).sum()),frames=len(y),shared_images=manifest['shared_images'])
    write_json(folder/'audit.json',report)
    print(report)
    lines=['# 原生 512×512 老师示范','',
           f"共 {report['episodes']} 局，其中 {report['successes']} 局达到任务成功条件。原始决策 {report['raw']} 条，整理后 {report['frames']} 条。下表记录老师的表现，学生尚未用这批数据训练。",'',
           '| 任务 | 老师成功 / 采集局数 | 原始步数 | 训练步数 | 验证步数 |','|---|---:|---:|---:|---:|']
    for t in TASK_NAMES:
        a,b=[manifest['stats'][s][t] for s in ('train','val')]
        lines.append(f"| {t} | {a['success']+b['success']}/{a['episodes']+b['episodes']} | {a['raw']+b['raw']} | {a['kept']} | {b['kept']} |")
    lines+=['','## 采集与整理','',
            '主批次和进食补采的原始轨迹分别在 ../batch/raw 和 ../extra/raw。每个分片最多 64 帧，观测采于动作执行前，effects 只表示可直接核验的动作效果，攻击次数不能当作命中次数。未加入早期试跑数据。文件清单与各动作数量见 [manifest.json](manifest.json)。',
            '按世界种子分组，seed % 20 == 1 的地图全部留作验证。训练侧减少连续蹲守，长串保留前两步，此后每 32 步保留一个采样点。失败训练局保留有实际效果的动作前后窗口，以及成功拿到第一块肉之前的过程，剔除致死或大量掉血的步骤。验证集完整保留，后续建议另报去掉蹲守后的指标。短任务可能在达成目标时提前结束，达到预算的轨迹以实际里程碑计分。训练集中的完整分片与原始数据使用硬链接，均应只读使用。','',
            '训练地图 '+', '.join(map(str,manifest['seeds']['train'])),'',
            '验证地图 '+', '.join(map(str,manifest['seeds']['val'])),'',
            f"已按分片核验 512×512 RGB、向量、动作合法性、时间顺序和文件摘要，并用 BC 磁盘加载器打乱顺序分批读完全部样本。训练和验证逐像素相同的图像有 {manifest['shared_images']} 种。",'',
            '从项目根目录使用以下命令重新检查。','',
            '```bash','python scripts/audit_hd.py runs/bc_512/ready','```','',
            '后续高清 BC 的输入参数为 `--arch hd_cnn --pov-size 512 --demos runs/bc_512/ready/*.npz`。']
    if manifest.get('field'):
        lines=[line.replace('主批次和进食补采的原始轨迹分别在 ../batch/raw 和 ../extra/raw。','每局原始轨迹的路径在 manifest.json 的 episodes 列表中。').replace('runs/bc_512/ready',str(folder)) for line in lines]
        lines += ['', '新旧老师示范按相同种子规则划分。额外减少了长串连续挥砍、攻击、下挖、放置和大角度转向，保留有可验证效果的动作和部分拾取前后帧。旧批次有些局按采集步数截断，新批次使用完整任务时限或提前达成目标。']
    (folder/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    check(p.parse_args().folder)
