"""Modal.com: training on GPUs and the classification service, both serverless.

One Modal volume plays the workspace (`$STRNADI_WS`): tables, audio cache, runs, exports. It is
mounted at the path the tables were built in, because they hold absolute paths under it, so nothing
has to be rewritten.

    pip install modal && modal setup                       # once (or MODAL_TOKEN_ID / MODAL_TOKEN_SECRET)

    # 1. the files the experiments need, from this machine's workspace to the volume (resumable)
    STRNADI_WS=<local workspace> modal run modal-serverless/strnadi_modal.py::upload \\
        --experiments merged_190k_tags,merged_190k_tags_fixed_directions --also data/vizina_eval.csv
    STRNADI_WS=<local workspace> modal run modal-serverless/strnadi_modal.py::upload --everything

    # 2. train: one container with a GPU per fold and seed, all at once
    modal run --detach modal-serverless/strnadi_modal.py::train \\
        --experiment merged_190k_tags_fixed_directions --seeds 0,1,2

    # 3. anything else in the repository, on the volume (evaluation, export)
    modal run modal-serverless/strnadi_modal.py::run --module evaluation.element_frames \\
        --arguments merged_190k_tags_fixed_directions --gpu
    modal run modal-serverless/strnadi_modal.py::export \\
        --run merged_190k_tags_fixed_directions --fixed-map

    # 4. results back to this machine
    modal volume get strnadi-ml runs/merged_190k_tags_fixed_directions "$STRNADI_WS/runs/"

    # 5. the service: POST /classify (multipart), POST /classify-json, GET /health (serving/app.py)
    STRNADI_MODAL_SERVICE=1 modal deploy modal-serverless/strnadi_modal.py
    curl -F file=@recording.wav https://<workspace>--strnadi-classify.modal.run/classify

Settings, read from the environment of the `modal` command:

    STRNADI_MODAL_VOLUME      volume name (default strnadi-ml; created on first use, Volumes v2)
    STRNADI_MODAL_WORKSPACE   where the volume is mounted (default: the local $STRNADI_WS,
                              the path inside the tables)
    STRNADI_MODAL_GPU         GPU of a training container (default T4; L4, A10, ... see modal.com/docs/guide/gpu)
    STRNADI_MODAL_CPU         CPU cores of a training container (default 8; all but two feed the data loaders)
    STRNADI_MODAL_MODEL       ONNX file of the service, relative to the volume
                              (default export/strnadi_classifier.onnx); a waveform graph or a
                              `--network-only` one
    STRNADI_MODAL_DETECTOR    optional ONNX file of a small song detector, relative to the volume:
                              the classifier then only sees the windows it flags
    STRNADI_MODAL_SERVICE     1 = the app includes the service (needed for `modal deploy`; left out of
                              training and evaluation runs)
    STRNADI_MODAL_PROXY_AUTH  1 = the service asks for Modal proxy tokens (Modal-Key / Modal-Secret
                              headers); without it the URL is public

Run on Modal with modal 1.6.4 (2026-11-29): the upload, `train` (30 folds on T4) and `run`.
Not run there yet: the deployed service.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
CODE = '/root/strnadi'  # the repository inside a container
VOLUME_NAME = os.environ.get('STRNADI_MODAL_VOLUME', 'strnadi-ml')
WORKSPACE = os.environ.get('STRNADI_MODAL_WORKSPACE') or os.environ.get('STRNADI_WS', '')
if not WORKSPACE:
    raise SystemExit('set STRNADI_WS: the workspace path inside the tables')
GPU = os.environ.get('STRNADI_MODAL_GPU', 'T4')
# Packages only some experiments need (the pretrained encoders of model/pretrained_audio_temporal.py:
# "transformers einops torchaudio"), space-separated. Empty by default: the image stays as it is.
EXTRA_PACKAGES = os.environ.get('STRNADI_MODAL_EXTRA_PIP', '').split()
CPU = float(os.environ.get('STRNADI_MODAL_CPU', '8'))  # cores of a training container
MODEL = os.environ.get('STRNADI_MODAL_MODEL', 'export/strnadi_classifier.onnx')
DETECTOR = os.environ.get('STRNADI_MODAL_DETECTOR', '')
PROXY_AUTH = os.environ.get('STRNADI_MODAL_PROXY_AUTH', '') == '1'
# The service is part of the app only when asked for (and inside its own containers, where the
# image sets the variable): otherwise every `modal run` of a training or an evaluation would
# bring up a temporary public URL of it for as long as the job runs.
SERVICE = os.environ.get('STRNADI_MODAL_SERVICE', '') == '1'

app = modal.App('strnadi')
# v2: no limit on the number of files and many containers may write at once (one per fold)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

NOT_CODE = ['.git', '.git/**', '**/__pycache__/**', '.ruff_cache/**', '.venv/**', '.claude/**']
NOT_CODE += ['**/*.onnx', '**/*.tflite', '**/*.pt', '**/*.npy']

train_image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'ffmpeg')
    .pip_install(
        'torch',
        'torchvision',
        'timm',
        'numpy',
        'scipy',
        'pandas',
        'pyarrow',
        'scikit-learn',
        'matplotlib',
        'librosa',
        'soundfile',
        'tensorboard',
        'onnx',
        'onnxruntime',
        'umap-learn',
        *EXTRA_PACKAGES,
    )
    .env({'STRNADI_WS': WORKSPACE, 'PYTHONPATH': CODE, 'PYTHONUNBUFFERED': '1'})
    .workdir(CODE)
    .add_local_dir(REPO, CODE, ignore=NOT_CODE)  # last: local files are added at start-up
)

# the service needs only the pipeline, the segmenter and the shared constants (as the Dockerfile)
serve_image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'ffmpeg')
    .pip_install(
        'onnxruntime', 'numpy', 'scipy', 'librosa', 'fastapi[standard]', 'python-multipart'
    )
    .env(
        {
            'STRNADI_WS': WORKSPACE,
            'MODEL_PATH': f'{WORKSPACE}/{MODEL}',
            'DETECTOR_PATH': f'{WORKSPACE}/{DETECTOR}' if DETECTOR else '',
            'PYTHONPATH': CODE,
            'THREADS': '2',
            'STRNADI_MODAL_SERVICE': '1',
        }
    )
    .workdir(CODE)
    .add_local_file(REPO / 'config.py', f'{CODE}/config.py')
    .add_local_dir(REPO / 'serving', f'{CODE}/serving', ignore=['**/__pycache__/**'])
    .add_local_file(REPO / 'processing/__init__.py', f'{CODE}/processing/__init__.py')
    .add_local_file(REPO / 'processing/segment.py', f'{CODE}/processing/segment.py')
    .add_local_file(REPO / 'processing/audio_repair.py', f'{CODE}/processing/audio_repair.py')
)


def run_name(experiment, seed):
    """The run directory of an experiment and seed, as `config.effective_run_name` names it."""
    return experiment if int(seed) == 0 else f'{experiment}_s{int(seed)}'


def python_module(module, arguments=(), environment=None, log_name=None):
    """`python -m <module> <arguments>` in the repository; output to the container log and, with
    `log_name`, appended to `logs/<log_name>.txt` on the volume. The volume is committed after."""
    command = [sys.executable, '-W', 'ignore', '-m', module, *arguments]
    log_file = None
    if log_name:
        os.makedirs(f'{WORKSPACE}/logs', exist_ok=True)
        log_file = open(f'{WORKSPACE}/logs/{log_name}.txt', 'a')
    process = subprocess.Popen(
        command,
        cwd=CODE,
        env={**os.environ, **(environment or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in process.stdout:
        print(line, end='', flush=True)
        if log_file:
            log_file.write(line)
            log_file.flush()
    exit_code = process.wait()
    if log_file:
        log_file.close()
    volume.commit()
    if exit_code:
        raise RuntimeError(f'{" ".join(command)} ended with exit code {exit_code}')


# ------------------------------------------------------------------------------------- training
@app.function(
    image=train_image,
    gpu=GPU,
    cpu=CPU,  # the data loaders, not the GPU, limit the speed of these small networks
    memory=16384,
    timeout=8 * 3600,
    retries=2,  # the trainer resumes a fold from its last epoch (`last.pt`) after a pre-emption
    volumes={WORKSPACE: volume},
)
def train_fold(experiment: str, fold: int, seed: int = 0):
    """One fold of one experiment (`experiments/<experiment>.py`) on one GPU."""
    environment = {
        'STRNADI_FOLDS': str(fold),
        'STRNADI_SEED': str(seed),
        'STRNADI_WORKERS': str(max(2, int(CPU) - 2)),
        'STRNADI_THREADS': '2',
    }
    log_name = f'{run_name(experiment, seed)}_fold{fold}'
    python_module(f'experiments.{experiment}', environment=environment, log_name=log_name)
    return log_name


@app.function(image=train_image, cpu=2, memory=8192, timeout=24 * 3600, volumes={WORKSPACE: volume})
def train_all(experiment: str, seeds: list[int], folds: list[int]):
    """Every fold of every seed in its own GPU container, then the summary of each run.

    It runs on Modal itself, so `modal run --detach` survives the local machine going away.
    """
    jobs = [(experiment, fold, seed) for seed in seeds for fold in folds]
    finished = list(train_fold.starmap(jobs, return_exceptions=True))
    failed = [job for job, result in zip(jobs, finished) if isinstance(result, Exception)]
    if failed:
        raise RuntimeError(f'folds that failed (experiment, fold, seed): {failed}')
    for seed in seeds:
        # the requested folds have their predictions now: the script skips their training and
        # writes the summary (results/cv_<run>.json) and the plots. STRNADI_FOLDS keeps it to those
        # folds; without it the script would start training the missing ones here, on the CPU.
        volume.reload()
        python_module(
            f'experiments.{experiment}',
            environment={
                'STRNADI_SEED': str(seed),
                'STRNADI_FOLDS': ','.join(str(fold) for fold in folds),
            },
            log_name=run_name(experiment, seed),
        )
    return [run_name(experiment, seed) for seed in seeds]


@app.local_entrypoint()
def train(experiment: str, seeds: str = '0', folds: str = '0,1,2,3,4'):
    """modal run [--detach] modal-serverless/strnadi_modal.py::train --experiment <name> --seeds 0,1,2"""
    runs = train_all.remote(
        experiment,
        [int(seed) for seed in seeds.split(',')],
        [int(fold) for fold in folds.split(',')],
    )
    print('finished:', ', '.join(runs))
    print(f'fetch with: modal volume get {VOLUME_NAME} runs/<run> <local workspace>/runs/')


# ------------------------------------------------------------- any module of the repository
@app.function(image=train_image, cpu=4, memory=16384, timeout=6 * 3600, volumes={WORKSPACE: volume})
def run_module(module: str, arguments: list[str], environment: dict[str, str] | None = None):
    python_module(module, arguments, environment)


@app.function(
    image=train_image, gpu=GPU, cpu=4, memory=16384, timeout=6 * 3600, volumes={WORKSPACE: volume}
)
def run_module_gpu(module: str, arguments: list[str], environment: dict[str, str] | None = None):
    python_module(module, arguments, environment)


@app.local_entrypoint()
def run(module: str, arguments: str = '', gpu: bool = False, environment: str = ''):
    """modal run modal-serverless/strnadi_modal.py::run --module evaluation.element_frames --arguments "<run>" [--gpu]

    `--environment "STRNADI_RECIPE=merged_190k_tags,STRNADI_SEED=1"` sets variables for the module.
    """
    variables = dict(pair.split('=', 1) for pair in environment.split(',') if pair)
    (run_module_gpu if gpu else run_module).remote(module, arguments.split(), variables)


@app.local_entrypoint()
def export(
    run: str, name: str = 'strnadi_classifier', fixed_map: bool = False, network_only: bool = False
):
    """Fold models of a run averaged into `export/<name>.onnx` on the volume (serving/export_onnx.py).

    `--network-only`: the graph takes the STFT power instead of the waveform; the service then
    computes the STFT once per scan (1.45 times faster, same answers). Give it another `--name`
    than the waveform graph, which stays the one that works on its own.
    """
    arguments = [f'{WORKSPACE}/runs/{run}', f'{WORKSPACE}/export/{name}.onnx']
    if fixed_map:
        arguments.append('--fixed-map')
    if network_only:
        arguments.append('--network-only')
    run_module.remote('serving.export_onnx', arguments)
    print(f'exported to {VOLUME_NAME}:export/{name}.onnx')


# --------------------------------------------------------------------------------------- upload
def upload_files(experiments='', also='', everything=False, batch=100):
    """Copy what the experiments need from the local workspace ($STRNADI_WS) to the volume, or
    with `everything` the whole dataset (audio32k/ and data/ without data/meta/, 155 GB).

    Files already on the volume with the same size are skipped, so an interrupted upload can simply
    be started again.
    """
    sys.path.insert(0, str(REPO))
    from config import WS
    from tools.training_pack import all_files, pack_files

    if everything:
        files, missing = all_files(), []
    else:
        names = [name for name in experiments.split(',') if name]
        files, missing, _ = pack_files(names, [name for name in also.split(',') if name])
    if missing:
        sys.exit(f'{len(missing)} files are missing locally, e.g. {missing[:3]}')

    on_volume = {}
    for directory in sorted({os.path.dirname(relative) for relative in files}):
        try:
            for entry in volume.listdir(f'/{directory}'):
                on_volume[entry.path.lstrip('/')] = entry.size
        except Exception:  # the directory is not there yet
            pass
    todo = [relative for relative in sorted(files) if on_volume.get(relative) != files[relative]]
    total = sum(files[relative] for relative in todo)
    print(
        f'{len(files) - len(todo)} of {len(files)} files are there; uploading {total / 1e9:.1f} GB',
        flush=True,
    )

    sent = 0
    for first in range(0, len(todo), batch):
        with volume.batch_upload(force=True) as uploader:
            for relative in todo[first : first + batch]:
                uploader.put_file(os.path.join(WS, relative), f'/{relative}')
                sent += files[relative]
        print(
            f'  {min(first + batch, len(todo))} / {len(todo)} files, {sent / 1e9:.1f} GB',
            flush=True,
        )


@app.local_entrypoint()
def upload(experiments: str = '', also: str = '', everything: bool = False, batch: int = 100):
    """modal run modal-serverless/strnadi_modal.py::upload --everything (see `upload_files`)"""
    upload_files(experiments, also, everything, batch)


# -------------------------------------------------------------------------------------- service
if SERVICE:

    @app.function(
        image=serve_image,
        cpu=2,
        memory=2048,
        timeout=600,
        scaledown_window=300,  # a container stays warm for five minutes after its last request
        volumes={WORKSPACE: volume.read_only()},
    )
    @modal.asgi_app(label='strnadi-classify', requires_proxy_auth=PROXY_AUTH)
    def classify():
        """The FastAPI service of serving/app.py; the ONNX model is read from the volume.

        One request per container at a time (the handlers decode and classify inside the event loop);
        Modal starts further containers under load. A web request may take up to 150 s.
        """
        from serving.app import app as service

        return service


# The upload alone, without starting the app (no image is built and no GPU function registered,
# so it also works on an account that cannot run GPU functions yet):
#     STRNADI_WS=... python modal-serverless/strnadi_modal.py --everything
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Upload workspace files to the Modal volume.')
    parser.add_argument('--experiments', default='')
    parser.add_argument('--also', default='')
    parser.add_argument('--everything', action='store_true')
    parser.add_argument('--batch', type=int, default=100)
    arguments = parser.parse_args()
    upload_files(arguments.experiments, arguments.also, arguments.everything, arguments.batch)
