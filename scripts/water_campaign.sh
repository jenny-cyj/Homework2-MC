#!/usr/bin/env bash
# Source the project environment before running. Never reuse an old output tree.
set -euo pipefail
root=${1:?usage: bash scripts/water_campaign.sh RUN_DIR ACTOR [CLIENTS] [PORT]}
actor=${2:?missing TorchScript path}
clients=${3:-3}
port=${4:-8790}
test -r "$actor"
[[ "$clients" =~ ^[1-9][0-9]*$ && "$port" =~ ^[0-9]+$ ]]
if [[ -e "$root" ]];then echo "Choose an unused run directory" >&2; exit 1;fi
mkdir -p "$root"/{models/w2,queue,episodes,log}
cp "$actor" "$root/models/w2/frozen.pt"
for arm in rule heuristic ppo;do
    opts=()
    if [[ "$arm" == ppo ]];then opts=(--model w2/frozen.pt);fi
    python -m scripts.water_jobs "$root" hold "$arm" 2 3 "${opts[@]}"
done
if [[ -n "${WATER_BLIND_ACTOR:-}" ]];then
    mkdir -p "$root/models/w3"
    cp "$WATER_BLIND_ACTOR" "$root/models/w3/frozen.pt"
    python -m scripts.water_jobs "$root" hold w3 2 3 --model w3/frozen.pt
    for arm in rule heuristic ppo w3;do
        opts=()
        if [[ "$arm" == ppo ]];then opts=(--model w2/frozen.pt);fi
        if [[ "$arm" == w3 ]];then opts=(--model w3/frozen.pt);fi
        if [[ "$arm" != heuristic ]];then
            python -m scripts.water_jobs "$root" critical "$arm" 4 5 6 7 --lanes roof "${opts[@]}"
        fi
        if [[ "$arm" != rule ]];then
            python -m scripts.water_jobs "$root" extra "$arm" 8 9 10 11 --lanes bend "${opts[@]}"
        fi
    done
fi
if [[ "${WATER_QUEUE_ONLY:-0}" == 1 ]];then exit 0;fi
pids=()
cleanup(){
    touch "$root/stop"
    for pid in "${pids[@]}";do kill "$pid" 2>/dev/null || true;done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
python -m scripts.report_water "$root" --watch >"$root/log/report" 2>&1 &
pids+=("$!")
python -m http.server "$port" --bind 127.0.0.1 -d "$root" >"$root/log/web" 2>&1 &
pids+=("$!")
workers=()
for ((i=1;i<=clients;i++));do
    python -u -m scripts.water_course "$root" "$i" >"$root/log/client$i.log" 2>&1 &
    workers+=("$!")
    pids+=("$!")
done
echo "Local replay http://127.0.0.1:$port/"
while compgen -G "$root/queue/*.json" >/dev/null || compgen -G "$root/worker*.job" >/dev/null;do
    for pid in "${pids[@]}";do
        if ! kill -0 "$pid" 2>/dev/null; then echo "Process $pid exited early, see $root/log" >&2;exit 1;fi
    done
    sleep 5
done
touch "$root/stop"
for pid in "${workers[@]}";do wait "$pid";done
audit=--require-hold
if [[ -n "${WATER_BLIND_ACTOR:-}" ]];then audit=--require-expanded;fi
python -m scripts.check_water_ppo "$root" "$audit"
python -m scripts.report_water "$root"
echo "Done. To reopen run python -m http.server $port --bind 127.0.0.1 -d '$root'"
