#!/usr/bin/env bash
set -u

cd "$(dirname "$0")/.."
log="results/mimicnow_13x5100/train_engineai_queue.log"

printf '[%s] waiting for lightweight queue to finish\n' "$(date +%F_%T)" >> "$log"
while tmux has-session -t light-train 2>/dev/null; do
  sleep 30
done

printf '[%s] START EngineAI queue\n' "$(date +%F_%T)" >> "$log"
.venv/bin/python scripts/train_13robots.py \
  --robots \
  engineai_pm01 \
  engineai_t800 \
  engineai_t800_pro \
  >> "$log" 2>&1
rc=$?
printf '[%s] END EngineAI queue rc=%s\n' "$(date +%F_%T)" "$rc" >> "$log"
exit "$rc"
