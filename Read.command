#!/bin/bash
# Double-click to open Adaptive Reading.
cd "$(dirname "$0")"
PY=/opt/anaconda3/envs/mlclass/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
exec "$PY" app.py
