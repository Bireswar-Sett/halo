#!/usr/bin/env bash
set -euo pipefail
cd /workspace
python /input/ep4_h200_sweep.py --base-tar /input/base.tar --head-tar /input/candidate.tar
