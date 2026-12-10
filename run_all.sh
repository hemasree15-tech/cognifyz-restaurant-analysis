#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"
for f in level1_*.py level2_*.py level3_*.py; do echo ">>> $f"; python "$f"; done
