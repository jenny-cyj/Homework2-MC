#!/usr/bin/env bash
# First scout and verify the spawn, then start each arm in a separate process.
set -eo pipefail
cd "$(dirname "$0")"
source scripts/water_env.sh
if [[ $# != 8 ]];then echo "bash natural_b.sh terrain|water NEW_DIR SEED X Y Z YAW PITCH";exit 2;fi
case "$1" in
 terrain) arms=(u2 S3_DA DA476);;
 water) arms=(u2 w3);;
 *) echo "Expected terrain or water";exit 2;;
esac
task=$1;out=$2;seed=$3;shift 3
if [[ -e "$out" ]];then echo "Existing output $out";exit 1;fi
mkdir -p "$out"
for arm in "${arms[@]}";do
  python -u -m scripts.b_natural_probe "$out/$arm" "$seed" --start "$@" --task "$task" --arm "$arm"
  python -m scripts.b_probe_view "$out/$arm"
done
python - "$out" "${arms[@]}" <<'PY'
import sys,json
from pathlib import Path
from PIL import Image
import numpy as np
root=Path(sys.argv[1])
data=[]
for arm in sys.argv[2:]:
    folder=root/arm
    image=np.array(Image.open(folder/'0.png'),dtype=float)
    s=json.loads((folder/'result.json').read_text())
    if not data:
        ref=image
        start=s['start']
    s.update(first_mae=float(abs(image-ref).mean()),same_start=s['start']==start)
    data.append(s)
(root/'comparison.json').write_text(json.dumps(data,indent=2))
print('Compare initial frames and review paths in',root)
PY
