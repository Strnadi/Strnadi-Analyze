#!/bin/bash
# Train on a rented Vast.ai GPU with the dataset on a Vast.ai volume, so that later runs need no
# new upload.
#
#   pip install vastai && vastai set api-key <key>      # once; and an ssh key: vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"
#
#   tools/vast_train.sh offers                           # GPU offers on machines that also offer a volume
#   tools/vast_train.sh create <offer_id> <volume_offer_id> [GB]   # instance + new volume (default 250 GB)
#   tools/vast_train.sh attach <offer_id> <volume_id>    # later: a new instance on the SAME machine, old volume
#   tools/vast_train.sh push <instance_id> [list.txt]    # the dataset (default: all of audio32k/ and data/, 155 GB)
#   tools/vast_train.sh setup <instance_id>              # this checkout, the Python packages, the workspace path
#   tools/vast_train.sh train <instance_id> <experiment>...   # SEEDS="0 1 2" LANES=2 (trainings side by side)
#   tools/vast_train.sh status <instance_id>
#   tools/vast_train.sh pull <instance_id> <run>...      # runs/, results/, logs/ back into $STRNADI_WS (never overwrites)
#   tools/vast_train.sh stop|destroy <instance_id>       # the volume stays (and is billed) until: vastai delete volume <id>
#
# How it fits together (docs.vast.ai, vastai 1.12, read 2026-11-29):
# - A volume is tied to the physical machine it was created on; an instance can use it only on
#   that machine, and it is linked when the instance is created, not later. It survives the
#   instance. Nothing can be copied from this computer straight into a volume: the data goes to
#   the instance, into the volume's mount path ($MOUNT).
# - The tables hold absolute paths under the workspace they were built in ($BUILT_IN). `setup`
#   makes that path a symlink to the volume, so no table is rewritten.
# - On the earlier GPU server the data loaders, not the GPU, limited the speed (about 15 CPU cores
#   fed two trainings side by side, 25 minutes per five-fold run). `offers` therefore asks for CPU
#   cores, and `train` gives every lane its share of them.
#
# NOT verified against a live account: written from the documentation and the CLI's source. Check
# `offers` and `create` by eye the first time (the field names of `--raw` output are the likeliest
# thing to differ).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${STRNADI_WS:?set STRNADI_WS to the local workspace}"
BUILT_IN="${BUILT_IN:-$STRNADI_WS}"   # the workspace path inside the tables (built in the local workspace)
MOUNT="${MOUNT:-/data}"                                 # where the volume is mounted in the instance
REMOTE_WS="$MOUNT/strnadi-ml"
REMOTE_CODE="${REMOTE_CODE:-/workspace/Strnadi-Analyze}"
IMAGE="${IMAGE:-vastai/base-image:cuda-12.8.1-auto}"
PARALLEL="${PARALLEL:-8}"                               # rsync streams of `push`
SSH_OPTIONS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

ssh_target() {   # instance id -> sets HOST and PORT
    local url; url="$(vastai ssh-url "$1")"            # ssh://root@IP:PORT
    url="${url#ssh://}"; HOST="${url%%:*}"; PORT="${url##*:}"
}
remote() { local id="$1"; shift; ssh_target "$id"; ssh "${SSH_OPTIONS[@]}" -p "$PORT" "$HOST" "$@"; }

command="${1:-}"; shift || true
case "$command" in
offers)
    # machines that offer both a volume and a GPU with enough CPU cores, cheapest first
    QUERY="${QUERY:-num_gpus=1 gpu_ram>=12 cpu_cores_effective>=16 reliability>0.98 direct_port_count>=1 inet_up>=200 rented=False}"
    VOLUME_QUERY="${VOLUME_QUERY:-disk_space>=300}"
    scratch="$(mktemp -d)"
    vastai search volumes "$VOLUME_QUERY" --raw > "$scratch/volumes.json"
    vastai search offers "$QUERY" -o 'dph' --raw > "$scratch/offers.json"
    python3 - "$scratch/offers.json" "$scratch/volumes.json" <<'EOF'
import json, sys
offers, volumes = (json.load(open(path)) for path in sys.argv[1:3])
by_machine = {}
for volume in volumes:
    by_machine.setdefault(volume.get('machine_id'), volume)
print(f'{"offer":>10} {"volume offer":>12} {"machine":>8}  {"GPU":<14} {"$/h":>6} {"cores":>5} {"up Mbit":>8} {"$/GB/mo":>8}  where')
for offer in offers:
    volume = by_machine.get(offer.get('machine_id'))
    if volume is None:
        continue
    print(f'{offer["id"]:>10} {volume["id"]:>12} {offer.get("machine_id"):>8}  {offer.get("gpu_name", "?"):<14} '
          f'{offer.get("dph_total", 0):>6.3f} {offer.get("cpu_cores_effective", 0):>5.0f} {offer.get("inet_up", 0):>8.0f} '
          f'{volume.get("storage_cost", 0):>8.3f}  {offer.get("geolocation", "")}')
EOF
    rm -rf "$scratch"
    ;;
create)
    vastai create instance "$1" --image "$IMAGE" --disk "${DISK:-60}" --ssh --direct \
        --create-volume "$2" --volume-size "${3:-250}" --volume-label strnadi-ml --mount-path "$MOUNT"
    echo "wait until 'vastai show instances' says running, then: tools/vast_train.sh push <instance_id>"
    ;;
attach)
    vastai create instance "$1" --image "$IMAGE" --disk "${DISK:-60}" --ssh --direct \
        --link-volume "$2" --mount-path "$MOUNT"
    ;;
push)
    id="$1"; list="${2:-}"; ssh_target "$id"
    scratch="$(mktemp -d)"
    if [ -z "$list" ]; then
        PYTHONPATH="$PWD" python3 -m tools.training_pack --everything > "$scratch/list.txt"
    else
        cp "$list" "$scratch/list.txt"
    fi
    list="$scratch/list.txt"
    ssh "${SSH_OPTIONS[@]}" -p "$PORT" "$HOST" "mkdir -p '$REMOTE_WS'"
    # several rsync streams side by side: one ssh stream does not fill a fast line. Files that
    # are already there with the same size and time are skipped, so `push` can simply be repeated.
    split -n "l/$PARALLEL" -d "$list" "$list.part."
    for part in "$list".part.*; do
        rsync -a --partial --files-from="$part" -e "ssh ${SSH_OPTIONS[*]} -p $PORT" \
            "$STRNADI_WS/" "$HOST:$REMOTE_WS/" &
    done
    wait
    rm -rf "$scratch"
    remote "$id" "du -sh '$REMOTE_WS' && find '$REMOTE_WS' -type f | wc -l"
    ;;
setup)
    id="$1"; ssh_target "$id"
    git ls-files -co --exclude-standard | rsync -a --files-from=- -e "ssh ${SSH_OPTIONS[*]} -p $PORT" ./ "$HOST:$REMOTE_CODE/"
    ssh "${SSH_OPTIONS[@]}" -p "$PORT" "$HOST" bash -s <<EOF
set -e
mkdir -p "$(dirname "$BUILT_IN")" "$REMOTE_WS"/{runs,logs,results,figs,export}
[ -e "$BUILT_IN" ] || ln -s "$REMOTE_WS" "$BUILT_IN"
. /venv/main/bin/activate
python -c 'import torch' 2>/dev/null || pip install -q torch torchvision
pip install -q timm numpy scipy pandas pyarrow scikit-learn matplotlib librosa soundfile tensorboard onnx onnxruntime umap-learn
cd "$REMOTE_CODE" && STRNADI_WS="$BUILT_IN" STRNADI_DRY_RUN=1 PYTHONPATH=\$PWD python -m experiments.merged_190k_tags
python -c 'import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")'; nproc
EOF
    ;;
train)
    id="$1"; shift
    seeds="${SEEDS:-0}"; lanes="${LANES:-2}"
    jobs=""; for seed in $seeds; do for name in "$@"; do jobs+="$seed $name"$'\n'; done; done
    remote "$id" bash -s <<EOF
set -e
. /venv/main/bin/activate
cd "$REMOTE_CODE"
export STRNADI_WS="$BUILT_IN" PYTHONPATH="\$PWD"
export STRNADI_WORKERS=\$(( (\$(nproc) - 2) / $lanes )); [ "\$STRNADI_WORKERS" -ge 2 ] || export STRNADI_WORKERS=2
mkdir -p "\$STRNADI_WS/logs"
printf '%s' "$jobs" > "\$STRNADI_WS/logs/vast_jobs.txt"
# every line "seed experiment" is one five-fold run; $lanes of them at a time. A finished run is
# skipped by the trainer, an interrupted fold resumes, so this command can be given again.
nohup setsid xargs -P $lanes -L 1 sh -c 'STRNADI_SEED="\$0" tools/run_queue.sh "\$1"' \
    < "\$STRNADI_WS/logs/vast_jobs.txt" > "\$STRNADI_WS/logs/vast_train.out" 2>&1 &
echo "started \$(wc -l < "\$STRNADI_WS/logs/vast_jobs.txt") runs, $lanes at a time, \$STRNADI_WORKERS loader workers each"
EOF
    ;;
status)
    remote "$1" "tail -n 12 '$BUILT_IN/logs/queue.txt' 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; for f in \$(ls -t '$BUILT_IN'/logs/*.txt | grep -v -e queue.txt -e vast_jobs | head -4); do echo \"== \$f\"; grep -v -i warn \"\$f\" | tail -n 1 | cut -c1-200; done"
    ;;
pull)
    id="$1"; shift; ssh_target "$id"
    for run in "$@"; do
        rsync -a --ignore-existing -e "ssh ${SSH_OPTIONS[*]} -p $PORT" --include="runs/" --include="runs/$run*/***" \
            --include="results/" --include="results/*$run*" --include="logs/" --include="logs/$run*" --exclude='*' \
            "$HOST:$REMOTE_WS/" "$STRNADI_WS/"
    done
    ;;
stop)    vastai stop instance "$1" ;;
destroy) vastai destroy instance "$1"; echo "the volume is kept: vastai show volumes" ;;
*)       sed -n '2,16p' "$0"; exit 1 ;;
esac
