#!/bin/sh
set -eu
umask 077
mkdir -p /logs/verifier /run/verifier-io /tmp/sequential-agent /opt/agent-submission
chmod 700 /logs/verifier /tests
chmod 755 /run/verifier-io
printf 0 > /logs/verifier/reward.txt
trap 'chmod 644 /logs/verifier/reward.txt /logs/verifier/ctrf.json 2>/dev/null || true' EXIT
printf '%s\n' '{"results":{"tool":{"name":"pytest"},"summary":{"tests":1,"passed":0,"failed":1,"pending":0,"skipped":0,"other":0,"start":0,"stop":0},"tests":[{"name":"verifier_startup","status":"failed","duration":0,"message":"Verifier did not finish."}]}}' > /logs/verifier/ctrf.json
for file in pipeline.py model.json value.json bootstrap.json sensitivity.json policy.json audit.json; do
  p="/app/output/$file"; [ -f "$p" ] && [ ! -L "$p" ] || exit 0
  bytes=$(stat -c '%s' "$p") || exit 0
  [ "$bytes" -le 16777216 ] || exit 0
done
cp /app/output/pipeline.py /opt/agent-submission/pipeline.py
chown root:root /opt/agent-submission/pipeline.py
chmod 0444 /opt/agent-submission/pipeline.py
chmod 0555 /opt/agent-submission
chown 10001:10001 /tmp/sequential-agent
chmod 0700 /tmp/sequential-agent
if pytest -q -p no:cacheprovider /tests/test_outputs.py --junitxml=/logs/verifier/junit.xml; then
  python3 /tests/junit_to_ctrf.py /logs/verifier/junit.xml /logs/verifier/ctrf.json
  printf 1 > /logs/verifier/reward.txt
else
  python3 /tests/junit_to_ctrf.py /logs/verifier/junit.xml /logs/verifier/ctrf.json 2>/dev/null || true
fi
