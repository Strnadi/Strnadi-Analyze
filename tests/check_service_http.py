"""The HTTP interface answers every upload with 200 or 400, never with a crash.

    python -m tests.check_service_http <model.onnx> [detector.onnx]

Runs the FastAPI app of `serving/app.py` in-process (needs fastapi, httpx, python-multipart) and
posts what a client may send: the same excerpt as WAV at several sample rates, channel counts and
sample formats, as FLAC and OGG, files with no samples or one, a truncated file, an empty upload,
text, and the JSON form with good and bad base64. An answer of 200 must pass
`tests.check_serving_logic.check_answer`; anything the service cannot read must be a 400 with a
reason; a 5xx fails the test.
"""

import base64
import io
import os
import sys

import numpy as np
import soundfile

from config import SR
from serving.pipeline import WIN
from tests.check_serving_logic import check_answer
from training.data import read_table


def encoded(samples, rate, format='WAV', subtype='PCM_16'):
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, rate, format=format, subtype=subtype)
    return buffer.getvalue()


def resampled(samples, rate):
    """`samples` at 32 kHz, played at another rate (linear interpolation is enough for a test)."""
    positions = np.arange(int(len(samples) * rate / SR)) * SR / rate
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)


def main():
    os.environ['MODEL_PATH'] = sys.argv[1]
    os.environ['DETECTOR_PATH'] = sys.argv[2] if len(sys.argv) > 2 else ''
    from fastapi.testclient import TestClient

    from serving.app import app

    songs = read_table('data/vizina_eval.csv')
    song = (
        songs[(songs.split == 'test') & (songs.label == 'BhBl')].sort_values(['npy', 't0']).iloc[0]
    )
    audio = np.load(song.npy, mmap_mode='r')
    first = int(round((song.t1 + 0.6 - 4.0) * SR))
    clip = np.asarray(audio[first : first + WIN], np.float32) / 32768  # 4 s with one BhBl song
    longer = np.asarray(audio[first - 3 * SR : first + WIN + 2 * SR], np.float32) / 32768
    with_nan = clip.copy()
    with_nan[1000:1100] = np.nan

    wav = encoded(clip, SR)
    uploads = {  # name: (bytes, a song is expected)
        '4 s, 32 kHz mono, 16 bit': (wav, True),
        '3.5 s': (encoded(clip[SR // 2 :], SR), True),
        '9 s': (encoded(longer, SR), True),
        '4 s, 44.1 kHz stereo': (encoded(np.stack([resampled(clip, 44100)] * 2, 1), 44100), True),
        '4 s, 48 kHz, 24 bit': (encoded(resampled(clip, 48000), 48000, subtype='PCM_24'), True),
        '4 s, 16 kHz': (encoded(resampled(clip, 16000), 16000), None),
        '4 s, 8 kHz': (encoded(resampled(clip, 8000), 8000), None),
        '4 s, 32-bit float': (encoded(clip, SR, subtype='FLOAT'), True),
        '4 s, float with NaN': (encoded(with_nan, SR, subtype='FLOAT'), None),
        '4 s, FLAC': (encoded(clip, SR, 'FLAC'), True),
        '4 s, OGG Vorbis': (encoded(clip, SR, 'OGG', 'VORBIS'), True),
        '4 s of digital silence': (encoded(np.zeros(WIN, np.float32), SR), False),
        'no samples': (encoded(np.zeros(0, np.float32), SR), False),
        'one sample': (encoded(np.zeros(1, np.float32), SR), False),
        '0.1 s': (encoded(clip[:3200], SR), None),
        'a WAV cut off in the middle': (wav[: len(wav) // 2], None),
        'a WAV header alone': (wav[:44], None),
    }
    unreadable = {
        'an empty upload': b'',
        'text': b'this is not audio',
        'random bytes': os.urandom(4000),
    }

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get('/health').json() == {'status': 'ok'}
        for name, (data, has_song) in uploads.items():
            response = client.post('/classify?tags=true', files={'file': ('upload', data)})
            assert response.status_code in (200, 400), (
                name,
                response.status_code,
                response.text[:200],
            )
            if response.status_code == 400:
                assert has_song is None and response.json()['detail'], (name, response.text[:200])
                continue
            answer = response.json()
            check_answer(answer, int(round(answer['duration'] * SR)), tags=True)
            if has_song is not None:
                assert bool(answer['segments']) == has_song, (name, answer['segments'])
            if has_song:
                assert any(segment['label'] == 'BhBl' for segment in answer['segments']), name
        for name, data in unreadable.items():
            response = client.post('/classify', files={'file': ('upload', data)})
            assert response.status_code == 400 and response.json()['detail'], (
                name,
                response.status_code,
            )

        # options, and the JSON form (what the Vast.ai worker carries)
        plain = client.post('/classify', files={'file': ('clip.wav', wav)}).json()
        bare = client.post('/classify?embeddings=false', files={'file': ('clip.wav', wav)}).json()
        assert 'tags' not in plain and 'embedding' in plain['segments'][0]
        assert 'embedding' not in bare['segments'][0]
        body = {'audio_b64': base64.b64encode(wav).decode(), 'filename': 'clip.wav'}
        assert client.post('/classify-json', json=body).json() == plain
        assert client.post('/classify-json', json={'audio_b64': '%%%'}).status_code == 400
        assert (
            client.post(
                '/classify-json', json={'audio_b64': base64.b64encode(b'x').decode()}
            ).status_code
            == 400
        )
        assert client.post('/classify-json', json={}).status_code == 422
        assert client.post('/classify').status_code == 422  # no file at all
    gate = 'with the detector gate' if os.environ['DETECTOR_PATH'] else 'without a detector'
    print(
        f'{len(uploads)} uploads answered with 200 or a reasoned 400, {len(unreadable)} unreadable '
        f'ones with 400, JSON form and options as documented, {gate}'
    )


if __name__ == '__main__':
    main()
