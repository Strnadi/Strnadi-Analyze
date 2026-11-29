"""
main.py — Vast.ai Serverless PyWorker (`vastai` package, 1.12)

Architecture
────────────
  client ──► Vast router (run.vast.ai/route/) ──► PyWorker (this file, $WORKER_PORT)
                                                  ──► FastAPI (serving/app.py, port 8080)

What the PyWorker can and cannot carry (checked against docs.vast.ai and the source of
vastai 1.12.0, 2026-11-29)
──────────────────────────────────────────────────────────────────────────────────────
  • Every route of the worker is POST and takes JSON only:
        {"auth_data": <the whole answer of /route/>, "payload": {...}}
    The payload is POSTed as JSON to the same route of the model server. A multipart upload
    cannot pass, and neither can a GET. The only client route is therefore /classify-json:
        payload = {"audio_b64": "<base64 audio file>", "filename": "<label>"}
    (Earlier versions of this file also declared /classify (multipart) and /health (GET);
    neither could ever have worked through the worker and both are gone. The model server
    still has them for direct deployments.)
  • Exactly one handler must carry a BenchmarkConfig.
  • Readiness: the worker tails `model_log_file` and waits for an `on_load` line (substring
    match), runs the benchmark, then polls `model_healthcheck_url` (GET, a path on the model
    server) until it answers 200. start.sh therefore sends ALL output of the model server
    into that file, truncated at every start.
  • Environment the worker needs: WORKER_PORT (start.sh: 3000; the template must publish it,
    `-p 3000:3000`), and from Vast: CONTAINER_ID, PUBLIC_IPADDR, VAST_TCP_PORT_<WORKER_PORT>,
    REPORT_ADDR, MASTER_TOKEN. Requests are refused while MASTER_TOKEN is empty unless
    UNSECURED=true. With USE_SSL=true the certificate is read from /etc/instance.crt.
  • Not verified on a live endpoint: this file has only been checked against the package and
    the documentation, not deployed.

Benchmark design
────────────────
  benchmark_samples.py (written by make_benchmark_samples.py) embeds three WAV files:
    • short_tone   4 s  clean 440 Hz sine
    • multi_tone   8 s  overlapping harmonics with FM modulation
    • noise_burst  4 s  band-limited noise 200–4000 Hz
  The generator picks one at random per call. Workload is measured in seconds of audio, so
  the autoscaler's throughput reads "audio-seconds per wall-second".
"""

import os

from aiohttp import ClientResponse, web

from vastai import (
    BenchmarkConfig,
    HandlerConfig,
    LogActionConfig,
    Worker,
    WorkerConfig,
)

from benchmark_samples import random_sample

# ---------------------------------------------------------------------------
# Model server coordinates
# ---------------------------------------------------------------------------

MODEL_SERVER_URL = 'http://127.0.0.1'
MODEL_SERVER_PORT = int(os.environ.get('MODEL_SERVER_PORT', 8080))
MODEL_LOG_FILE = os.environ.get('MODEL_LOG_FILE', '/var/log/model/server.log')

# ---------------------------------------------------------------------------
# Response generator
#
# Both /classify and /classify-json return application/json.  We echo the
# body and status unchanged; the only customisation is surfacing the model
# server's status code faithfully (e.g. 400 for malformed audio).
# ---------------------------------------------------------------------------


async def json_passthrough(
    client_request: web.Request,
    model_response: ClientResponse,
) -> web.Response:
    body = await model_response.read()
    return web.Response(
        body=body,
        status=model_response.status,
        content_type='application/json',
    )


# ---------------------------------------------------------------------------
# Benchmark generator
#
# Called once per benchmark run by PyWorker.  Returns a dict that is
# JSON-POSTed to /classify-json on the model server.
#
# Workload = duration of the audio clip in seconds.  This gives the
# autoscaler a meaningful unit: "audio-seconds processed per wall-second".
# ---------------------------------------------------------------------------

# Pre-decode durations so we can return exact workloads without re-parsing.
import base64, io, struct


def _wav_duration_seconds(b64_data: str) -> float:
    """Read sample-count and sample-rate from a WAV header without scipy."""
    raw = base64.b64decode(b64_data)
    buf = io.BytesIO(raw)
    buf.seek(24)  # byte offset of sample rate field
    sample_rate = struct.unpack_from('<I', buf.read(4))[0]
    buf.seek(4)
    chunk_size = struct.unpack_from('<I', buf.read(4))[0]
    # chunk_size = file_size - 8; data payload starts at byte 44 for PCM WAV
    data_bytes = chunk_size - 36
    buf.seek(34)
    bits_per_sample = struct.unpack_from('<H', buf.read(2))[0]
    buf.seek(22)
    num_channels = struct.unpack_from('<H', buf.read(2))[0]
    bytes_per_sample = bits_per_sample // 8
    num_samples = data_bytes // (bytes_per_sample * num_channels)
    return num_samples / sample_rate


from benchmark_samples import SAMPLES as _SAMPLES

_SAMPLE_DURATIONS: dict[str, float] = {
    name: _wav_duration_seconds(b64) for name, b64 in _SAMPLES.items()
}


def classify_benchmark_generator() -> dict:
    """
    Return one benchmark payload for POST /classify-json.

    Picks a random sample each call so the benchmark exercises a range of
    audio lengths and content types.  The chosen filename is included purely
    for logging on the server side.
    """
    name, b64_data = random_sample()
    return {
        'audio_b64': b64_data,
        'filename': name,
    }


def classify_workload_calculator(payload: dict) -> float:
    """
    Return the audio duration in seconds.

    For benchmark payloads the filename is always a known key; for
    production /classify-json calls the filename is arbitrary so we fall
    back to decoding the WAV header on the fly.
    """
    filename = payload.get('filename', '')
    if filename in _SAMPLE_DURATIONS:
        return _SAMPLE_DURATIONS[filename]

    # Production path: decode the header from the actual payload
    b64_data = payload.get('audio_b64', '')
    if b64_data:
        try:
            return _wav_duration_seconds(b64_data)
        except Exception:
            pass

    return 4.0  # safe fallback: assume one clip length


# ---------------------------------------------------------------------------
# WorkerConfig
# ---------------------------------------------------------------------------

worker_config = WorkerConfig(
    model_server_url=MODEL_SERVER_URL,
    model_server_port=MODEL_SERVER_PORT,
    model_log_file=MODEL_LOG_FILE,
    # GET on the model server; a path, because the worker's session is rooted at its URL
    model_healthcheck_url='/health',
    handlers=[
        # ── /classify-json ────────────────────────────────────────────────
        # The only route: clients and the benchmark both use it. FIFO-queued,
        # because the model server classifies one recording at a time.
        HandlerConfig(
            route='/classify-json',
            allow_parallel_requests=False,
            max_queue_time=120.0,
            workload_calculator=classify_workload_calculator,
            response_generator=json_passthrough,
            benchmark_config=BenchmarkConfig(
                # generator returns real audio samples — representative of
                # the actual workload the model will run in production.
                generator=classify_benchmark_generator,
                runs=6,  # 2 runs × 3 samples → covers all sample types
                concurrency=1,  # the handler is not parallel
            ),
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=[
            # Printed by uvicorn once the model is loaded AND the port is bound. The earlier
            # 'Application startup complete.' appears twice in the log (the app's own line and
            # uvicorn's), which started the benchmark twice, and it appears before the port is
            # bound, so a server that then failed to bind was still taken as loaded.
            'Uvicorn running on',
        ],
        on_error=[
            'Traceback (most recent call last):',
            'ERROR:    Application startup failed.',
            'error while attempting to bind on address',
            'RuntimeError:',
        ],
        on_info=[
            'INFO:     ',
        ],
    ),
)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

Worker(worker_config).run()
