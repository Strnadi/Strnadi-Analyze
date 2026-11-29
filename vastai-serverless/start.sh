#!/bin/bash
# Start the model server (FastAPI, port $MODEL_SERVER_PORT) and the Vast.ai PyWorker in front of it.
set -e
. /venv/main/bin/activate

export WORKER_PORT="${WORKER_PORT:-3000}"            # the template must publish it: -p 3000:3000
export MODEL_LOG_FILE="${MODEL_LOG_FILE:-/var/log/model/server.log}"
mkdir -p "$(dirname "$MODEL_LOG_FILE")"

cd /opt/strnadi/vastai
[ -f benchmark_samples.py ] || python make_benchmark_samples.py      # synthetic clips the worker benchmarks with

# The worker tails $MODEL_LOG_FILE: it waits for "Application startup complete." and treats a
# traceback as an error. Everything the model server prints goes there (uvicorn's own messages
# and tracebacks included), into a file that starts empty at every start. MODEL_LOG_FILE is unset
# for the server itself, so that its own file handler does not write every line a second time.
cd /opt/strnadi
: > "$MODEL_LOG_FILE"
MODEL_LOG_FILE= uvicorn serving.app:app --host 127.0.0.1 --port "${MODEL_SERVER_PORT:-8080}" >> "$MODEL_LOG_FILE" 2>&1 &

cd /opt/strnadi/vastai
exec python main.py
