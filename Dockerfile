FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY ./requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# the service needs only the pipeline, the segmenter and the shared constants (no torch, no training code)
COPY ./config.py ./runner.py ./
COPY ./serving ./serving
COPY ./processing/__init__.py ./processing/segment.py ./processing/audio_repair.py ./processing/

# export a trained run first:  python -m serving.export_onnx <run_dir> model.onnx
# (with --network-only the service computes the STFT once per scan: same answers, faster)
ARG HOST_MODEL_PATH=model.onnx
ENV MODEL_PATH=/app/model.onnx
COPY ${HOST_MODEL_PATH} ${MODEL_PATH}

# optional: a small song detector as a gate in front of the classifier. It is used only when the
# container is started with DETECTOR_PATH=/app/detector.onnx; without the build argument the
# classifier is copied a second time under that name and never read.
ARG HOST_DETECTOR_PATH=
COPY ${HOST_DETECTOR_PATH:-${HOST_MODEL_PATH}} /app/detector.onnx

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["uvicorn", "runner:app", "--host", "0.0.0.0", "--port", "8000"]
