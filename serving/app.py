"""Classification service.

POST /classify        multipart upload (`file`); options as query parameters
POST /classify-json   {"audio_b64": "<base64 audio file>", "filename": "...", options}
                      (the only form the Vast.ai worker can carry)
GET  /health

Options: `tags` (default false) adds the continuous tag track of the whole recording, one row of
probabilities per 40 ms; `embeddings` (default true) keeps each song's embedding in the answer.

The response is described in `serving.pipeline.SongClassifier.response`. Every key of the earlier
contract (the TFLite runner's `representantId`, `segments[].interval / label / isRepresentant /
fullPredictions`) is still there; with a model that tags elements each song also carries its
elements with start and end, its measured interval, the class its elements spell, and its
embedding.

MODEL_PATH is an ONNX graph of `serving/export_onnx.py`: either the ordinary one, which takes the
waveform and needs nothing else, or one exported with `--network-only`, which is fed the STFT
power computed once per scan (`serving/spectrogram.py`). The answers are the same and a scan
takes 1.45 times less; with a network-only detector as well, 2.1 times less than without a gate
(25 held-out recordings, 4 threads; `tests/check_serving_spectrogram.py`).
DETECTOR_PATH may be of either kind too.

MODEL_PATH may also be ONE graph of `serving/export_compact.py` with the detector inside
(`--detector`, with or without `--advance-seconds 0.4`). It is run one window at a time, its
gate deciding whether the classifier runs; no DETECTOR_PATH is given then, and the threshold is
the one the graph was exported with. The answers are those of the two graphs side by side
(`tests/check_serving_one_file.py`).

Environment: MODEL_PATH, MODEL_LABELS, MIN_CONFIDENCE_PERCENT, MIN_REPRESENTANT_CONFIDENCE_PERCENT,
MIN_ELEMENT_CONFIDENCE_PERCENT, DETECTOR_PATH (optional ONNX graph of a small song detector: the
classifier then only sees the windows it flags), DETECTOR_THRESHOLD_PERCENT, THREADS, MODEL_LOG_FILE (optional second log target, tailed by the Vast.ai worker),
SONG_VOTING (`peak`, the default: a window votes once, where its attention is highest; `curve`:
with every frame of its attention, which finds more of the annotated songs and fewer detections
beside them, `serving/scan.py`), REQUIRE_ELEMENTS (`1`: with a graph that tags elements, a song
is reported only where the tag track holds at least one of its elements).
"""

import base64
import io
import logging
import os
import time

import librosa
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from serving.pipeline import SongClassifier, SR

handlers = [logging.StreamHandler()]
if os.environ.get('MODEL_LOG_FILE'):
    os.makedirs(os.path.dirname(os.environ['MODEL_LOG_FILE']), exist_ok=True)
    handlers.append(logging.FileHandler(os.environ['MODEL_LOG_FILE']))
logging.basicConfig(
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    level=logging.INFO,
    handlers=handlers,
)
log = logging.getLogger('strnadi')

app = FastAPI()
_classifier = None


def classifier():
    global _classifier
    if _classifier is None:
        _classifier = SongClassifier(
            os.environ.get('MODEL_PATH', '/app/model.onnx'),
            os.environ.get('MODEL_LABELS', 'BC,BE,BhBl,BlBh,None,Unfinished,XB').split(','),
            threads=int(os.environ.get('THREADS', 4)),
            min_confidence=float(os.environ.get('MIN_CONFIDENCE_PERCENT', 60)) / 100,
            min_representant=float(os.environ.get('MIN_REPRESENTANT_CONFIDENCE_PERCENT', 65)) / 100,
            min_element_confidence=float(os.environ.get('MIN_ELEMENT_CONFIDENCE_PERCENT', 0)) / 100,
            detector_path=os.environ.get('DETECTOR_PATH') or None,
            detector_threshold=float(os.environ.get('DETECTOR_THRESHOLD_PERCENT', 50)) / 100,
            voting=os.environ.get('SONG_VOTING', 'peak'),
            require_elements=os.environ.get('REQUIRE_ELEMENTS', '0') not in ('0', '', 'false'),
        )
    return _classifier


@app.on_event('startup')
async def startup():
    classifier()
    log.info('Application startup complete.')


def run(data: bytes, tags: bool = False, embeddings: bool = True):
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'could not decode audio: {e}')
    t = time.time()
    out = classifier().classify(y, tags=tags, embeddings=embeddings)
    log.info(f'{len(y) / SR:.1f} s audio, {len(out["segments"])} segments, {time.time() - t:.2f} s')
    return JSONResponse(out)


@app.post('/classify')
async def classify(file: UploadFile, tags: bool = False, embeddings: bool = True):
    return run(await file.read(), tags, embeddings)


class JsonAudio(BaseModel):
    audio_b64: str
    filename: str | None = None
    tags: bool = False
    embeddings: bool = True


@app.post('/classify-json')
async def classify_json(body: JsonAudio):
    try:
        data = base64.b64decode(body.audio_b64)
    except Exception:
        raise HTTPException(status_code=400, detail='audio_b64 is not valid base64')
    return run(data, body.tags, body.embeddings)


@app.get('/health')
async def health():
    return {'status': 'ok'}
