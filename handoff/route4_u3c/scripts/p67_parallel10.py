"""Optional local companion to the coalLongB ZIP. Never modifies the policy.

Each child receives a single list index. Evaluation gets the corresponding
seed, the agent only receives the usual observation and AgentEnvView.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
BASE = "e9d40d89b8f8"
BASE_MANIFEST = "7bfb370ea8bdf46b6eb2b871e44f9a86bce31d0eaa5c287728a3712ca14b8b95"


def check_build(build):
    group = build.get("group")
    if group == "coalLongB" and build.get("source", "").startswith(BASE):
        return
    modes = ("off", "shadow", "active") if group == "u4r" else ("off",)
    if not (
        group in ("u3c", "u4r")
        and build.get("parent") == BASE
        and build.get("base_manifest") == BASE_MANIFEST
        and build.get("review") in ("V4", "V5.1")
        and build.get("graph") in modes
        and build.get("exploration") in modes
        and len(build.get("source", "")) == 12
        and build.get("payload_sha256", "")[:12] == build["source"]
    ):
        raise ValueError("仅支持已核对的 coalLongB 原包与 U3-C / U4-R 派生包")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(message):
    print(datetime.now().strftime("%H:%M:%S"), message, flush=True)


def worker(position, folder, recording):
    """One new Python interpreter, display, agent and game per episode."""
    from run10 import configure, status, save

    configure()
    from mc_rl.display import ensure_display, _find_xvfb
    from minerl.env.malmo import InstanceManager
    from submission import agent
    from survive_day.constants import EVAL_SEEDS
    from survive_day.eval import evaluate, agent_pov_size
    from record10 import Observer
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # MineRL 0.4.4 adds a process-dependent offset of up to 3988.
    InstanceManager.configure_malmo_base_port(11000 + 4000 * position)
    ensure_display(force_new=bool(_find_xvfb()))
    if agent_pov_size(agent) != (512, 512) or agent.action_repeat != 1:
        raise ValueError("策略输入接口与基准不一致")
    seed = EVAL_SEEDS[position]
    stop = threading.Event()
    t0 = time.monotonic()
    monitor = threading.Thread(
        target=status, args=(agent, folder, stop, t0), daemon=True
    )
    # The recorder writes its own per-tick status. Use one writer per file.
    if not recording:
        monitor.start()
    obs = None
    try:
        if recording:
            if hasattr(agent, "vision_log_dir"):
                agent.vision_log_dir = folder
            audit = (
                (folder / "control_trace.jsonl").open("x", encoding="utf8")
                if hasattr(agent, "diag")
                else nullcontext()
            )
            rows = folder / "rows.jsonl"
            with audit as control, rows.open("x", encoding="utf8") as stream:
                obs = Observer(agent, folder, stream)
                obs.control = control
                result = evaluate(obs, seeds=(seed,))
        else:
            result = evaluate(agent, seeds=(seed,))
        if result["seeds"] != [seed] or result["pov_size"] != [512, 512]:
            raise ValueError("种子或尺寸不匹配")
        (episode,) = result["episodes"]
        if episode["seed"] != seed:
            raise ValueError("种子不匹配")
        # Persist the actual result before rendering or aggregating anything.
        data = dict(
            slug=folder.name,
            episode=episode,
            events=obs.events if obs else {},
            elapsed_seconds=round(time.monotonic() - t0),
            run=stamp(folder.parent / "run.json"),
        )
        save(folder / "completed.json", data)
        if obs:
            obs.publish(episode)
    finally:
        stop.set()
        if not recording:
            monitor.join(timeout=5)
        agent.close()


def completed(out, seeds):
    found = {}
    current = stamp(out / "run.json")
    for file in sorted(out.glob("game_*/completed.json")):
        info = read(file)
        seed = info["episode"]["seed"]
        if (
            seed not in seeds
            or info["slug"] != file.parent.name
            or not info["slug"].startswith(f"game_{seeds.index(seed) + 1:02d}_{seed}_")
            or info["run"] != current
            or seed in found
        ):
            raise ValueError(f"重复、错配或来自其他目录的结果 {file}")
        found[seed] = info
    return [found[s] for s in seeds if s in found]


def diagnostics(folder):
    """Compact evidence for the return archive. No RGB, paths or weights."""
    first, counts, peaks, plans = {}, Counter(), Counter(), []
    prior = {}
    with (folder / "control_trace.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            nav, t = row["nav"], row["t"]
            for key in ("empty_coal", "after_entry"):
                peaks[key] = max(peaks[key], nav.get(key, 0))
            for key in (
                "precision",
                "retry_reason",
                "jump_veto",
                "fall_check",
                "probe",
                "released",
                "retreat",
                "exit_reason",
            ):
                if nav.get(key) is not None:
                    event = key + "/" + str(nav[key])
                    first.setdefault(event, t)
                    if key not in ("retreat", "retry_reason") or nav[key] != prior.get(
                        key
                    ):
                        counts[event] += 1
            prior = nav
            if nav.get("planner"):
                plans.append({"t": t, "stage": row["stage"], "planner": nav["planner"]})
            for key in ("calls", "raw", "scored", "kept"):
                n = nav.get("bvision", {}).get(key)
                if type(n) is int:
                    counts["vision_" + key] += n
    return dict(first=first, counts=counts, peaks=peaks, plans=plans)


def update(out, seeds, recording):
    from run10 import save
    from survive_day.scoring import summarize

    records = completed(out, seeds)
    if not records:
        return []
    if recording:
        from record10 import index

        index(out, records, len(seeds))
    report = summarize([r["episode"] for r in records])
    report.update(
        pov_size=[512, 512],
        action_repeat=1,
        recording=recording,
        evaluation_protocol="v1.2.0_fixed_seeds_separate_calls",
    )
    if len(records) == len(seeds):
        if report["seeds"] != list(seeds):
            raise ValueError("十局顺序不一致")
        save(out / "parallel.json", report)
    save(out / "partial.json", report)
    return records


def child_command(i, folder, recording):
    return [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        "--child",
        str(i),
        "--out",
        str(folder),
    ] + (["--record"] if recording else [])


def terminate(children):
    for proc, _, _ in children:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for proc, _, _ in children:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def queue(out, seeds, recording, workers, stagger, lock):
    """Issue new cases in official order as slots free up. Never reroll a death."""
    records = update(out, seeds, recording)
    done = {q["episode"]["seed"] for q in records}
    jobs = [i for i, s in enumerate(seeds) if s not in done]
    children = []
    errors = []
    next_job = last_report = 0
    try:
        while jobs or children:
            now = time.monotonic()
            if jobs and len(children) < workers and now >= next_job:
                i = jobs.pop(0)
                folder = out / f"game_{i + 1:02d}_{seeds[i]}_{time.time_ns()}"
                folder.mkdir()
                command = child_command(i, folder, recording)
                with (folder / "client.log").open("xb") as log_file:
                    proc = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                        pass_fds=(lock.fileno(),),
                    )
                children.append((proc, i, folder))
                log(f"开始第 {i + 1} 局，种子 {seeds[i]}，子进程 {proc.pid}")
                next_job = now + stagger
            for child in list(children):
                proc, i, folder = child
                rc = proc.poll()
                if rc is None:
                    continue
                children.remove(child)
                if (folder / "completed.json").is_file():
                    info = read(folder / "completed.json")
                    row = info["episode"]
                    log(
                        f"种子 {seeds[i]} 结束，生存 {row['survival_steps']} 刻，完成全天 {row['completed_day']}"
                    )
                    records = update(out, seeds, recording)
                    if rc:
                        log(f"已保留该局成绩，收尾异常见 {folder}/client.log")
                else:
                    errors.append(seeds[i])
                    log(
                        f"种子 {seeds[i]} 进程退出 {rc}，未计成绩。详见 {folder}/client.log"
                    )
                    if len(errors) >= workers and not records:
                        # The same missing dependency can affect all slots.
                        jobs.clear()
            if now - last_report >= 30 and children:
                progress = []
                for proc, i, folder in children:
                    f = folder / "progress.json"
                    state = read(f) if f.exists() else {}
                    progress.append(
                        f"{seeds[i]} {state.get('tick', state.get('t', '…'))} {state.get('phase', '启动中')}"
                    )
                log(f"完成 {len(records)} / {len(seeds)}　" + "　|　".join(progress))
                last_report = now
            if jobs or children:
                time.sleep(0.6)
    finally:
        terminate(children)
    return update(out, seeds, recording)


def run(args, dest, lock, config, seeds):
    from run10 import save, result_pack

    if args.resume:
        previous = read(dest / "run.json")
        if previous != config:
            raise ValueError(
                "运行环境、录像选项或文件版本与已有结果不一致。可调整 --workers，请保持 --record 等其他选项一致。"
            )
    else:
        dest.mkdir(parents=True, exist_ok=False)
        save(dest / "run.json", config)
    attempts = dest / "launches.jsonl"
    with attempts.open("a", encoding="utf8") as f:
        f.write(
            json.dumps(
                dict(
                    start=datetime.now().isoformat(),
                    workers=args.workers,
                    stagger=args.stagger,
                    resume=args.resume,
                )
            )
            + "\n"
        )
    records = queue(dest, seeds, args.record, args.workers, args.stagger, lock)
    if len(records) != len(seeds):
        missing = [s for s in seeds if s not in {r["episode"]["seed"] for r in records}]
        raise SystemExit(
            f"仍缺 {missing}。查看对应 client.log，修复后用原命令追加 --resume。"
        )
    result = read(dest / "parallel.json")
    evidence = {}
    for record in records:
        folder = dest / record["slug"]
        if (folder / "control_trace.jsonl").exists():
            evidence[str(record["episode"]["seed"])] = diagnostics(folder)
    if evidence:
        save(dest / "diagnostics.json", evidence)
    save(
        dest / "times.json",
        [
            dict(seed=r["episode"]["seed"], seconds=r["elapsed_seconds"])
            for r in records
        ],
    )
    result_pack(
        dest,
        ["parallel.json", "run.json", "times.json", "launches.jsonl"]
        + (["skills.csv"] if args.record else [])
        + (["diagnostics.json"] if evidence else []),
    )
    log(
        f"完成全天 {result['completed_day_count']} / {len(seeds)}，中位生存 {result['median_survival_steps']} 刻。回传 {dest / 'return.zip'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, default=3, choices=range(1, 11), metavar="1-10"
    )
    parser.add_argument(
        "--record", action="store_true", help="保存逐局离线网页和技能表"
    )
    parser.add_argument(
        "--resume", action="store_true", help="续跑因进程中断而没有结果的种子"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "parallel_results")
    parser.add_argument(
        "--stagger",
        type=int,
        default=10,
        choices=range(0, 181),
        metavar="0-180",
        help="启动间隔秒数",
    )
    parser.add_argument("--check", action="store_true", help="仅离线自检")
    parser.add_argument("--child", type=int, choices=range(10), help=argparse.SUPPRESS)
    args = parser.parse_args()
    dest = args.out.resolve()
    if not (ROOT / "run10.py").exists():
        parser.error(
            "请把 parallel10.py 放到已解压的 Route4_U3_coalLongB 中，与 run10.py 同级"
        )
    if args.child is not None:
        return worker(args.child, dest, args.record)
    from run10 import verify, preflight, configure

    configure()
    import fcntl

    with (ROOT / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("同一解压目录已有评测进程。请勿同时运行串行和并行脚本。")
        if not args.check and dest.exists() and not args.resume:
            parser.error(
                f"保留已有目录 {dest}。续跑请加 --resume，另开请用 --out 新目录。"
            )
        build = verify(ROOT)
        check_build(build)
        env = preflight()
        from survive_day.constants import EVAL_SEEDS

        config = dict(
            build=build,
            env=env,
            seeds=list(EVAL_SEEDS),
            record=args.record,
            runner=stamp(Path(__file__)),
            manifest=stamp(ROOT / "SHA256SUMS"),
            protocol="split_fixed10",
        )
        log(
            f"自检通过，最多 {args.workers} 个客户端，每个进程独立加载模型，分种子评测。"
        )
        if args.check:
            return
        run(args, dest, lock, config, tuple(EVAL_SEEDS))


if __name__ == "__main__":
    main()
