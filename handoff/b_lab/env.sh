#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
: "${B_ROOT:?Set B_ROOT to the absolute path of the U3-C V5.1 runtime}"
export B_ROOT
export PYTHONPATH="$PWD:$B_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export B_OUT="${B_OUT:-$HOME/b_threat_lab/results}"
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -u "$@"
