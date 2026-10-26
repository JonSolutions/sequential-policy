#!/bin/sh
set -eu
mkdir -p /app/output
cp /solution/pipeline.py /app/output/pipeline.py
chmod 0755 /app/output/pipeline.py
python3 /solution/generate_outputs.py
