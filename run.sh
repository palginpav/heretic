#!/usr/bin/env bash
set -euo pipefail

root=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
heretic="$root/.venv/bin/heretic"

# To recreate the environment with the V100-compatible PyTorch wheel:
# UV_CACHE_DIR=.cache/uv uv sync --frozen --no-dev --no-install-package torch --no-install-package torchvision --python 3.12
# UV_CACHE_DIR=.cache/uv uv pip install --python .venv/bin/python --torch-backend cu126 torch==2.14.1+cu126 torchvision==0.29.1+cu126

usage() {
    cat <<'HELP'
Usage:
  ./run.sh [--dry-run] MODEL [HERETIC_OPTIONS...]
  ./run.sh [--dry-run] --target MODEL [HERETIC_OPTIONS...]
  ./run.sh --help

MODEL is a local model directory or a Hugging Face model ID.
All model invocations use run-on-v100. --dry-run prints the command only.
HELP
}

fail() {
    echo "$*" >&2
    exit 2
}

model=
args=()
show_help=0
dry_run=0
while (( $# )); do
    case $1 in
        --dry-run) dry_run=1; shift; continue ;;
        -h|--help) show_help=1; shift; continue ;;
        --target|--model)
            if [[ -z ${2:-} || $2 == -* ]]; then
                fail "$1 requires a model directory or a Hugging Face ID"
            fi
            shift
            candidate=$1 ;;
        --target=*|--model=*) candidate=${1#*=} ;;
        -*) args+=("$1"); shift; continue ;;
        *)
            if (( ${#args[@]} )); then
                args+=("$1"); shift; continue
            fi
            candidate=$1 ;;
    esac

    [[ -z $model ]] || fail "Specify the model target only once"
    [[ -n $candidate ]] || fail "Missing model target"
    model=$candidate
    shift
done

cache="$root/.cache"
# Scope preapproved model code to this invocation's selected local directory.
unset HERETIC_TRUSTED_MODEL_PATH
# Explicit assignments inside the adapter survive sudo's environment filtering.
project_env=(
    "PATH=$root/.venv/bin:/usr/bin:$PATH"
    "CUDA_HOME=/usr"
    "CUDA_PATH=/usr"
    "XDG_CACHE_HOME=$cache"
    "HF_HOME=$cache/huggingface"
    "HF_HUB_CACHE=$cache/huggingface/hub"
    "HF_DATASETS_CACHE=$cache/huggingface/datasets"
    "TORCH_HOME=$cache/torch"
    "TRITON_HOME=$cache/triton"
    "CUDA_CACHE_PATH=$cache/cuda"
    "IPYTHONDIR=$cache/ipython"
    "TMPDIR=$cache/tmp"
    "TEMP=$cache/tmp"
    "TMP=$cache/tmp"
)

if (( show_help )); then
    usage
    cd -- "$root"
    [[ -x $heretic ]] || fail "Missing $heretic. Install the project in .venv first."
    mkdir -p -- "$cache/tmp"
    exec /usr/bin/env "${project_env[@]}" "$heretic" --help
fi

[[ -n $model ]] || fail "Missing model target. See ./run.sh --help."
# Resolve existing local directories from the caller's working directory.
if [[ -d $model ]]; then
    model=$(realpath -- "$model")
elif [[ -e $model || $model == /* || $model == .* || $model == */*/* ]]; then
    fail "Model directory not found: $model"
fi

if [[ $model == "$root/models/Matilda-Quokka-1-40B" && -d $model ]]; then
    project_env+=("HERETIC_TRUSTED_MODEL_PATH=$model")
fi

# Use Quokka's PyTorch fallback on Volta without fetching optional Hub kernels.
if [[ -f "$model/modeling_quokka.py" || $model == Maincode/Matilda-Quokka-1-40B ]]; then
    project_env+=("USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}")
fi

# PATH lookup must find the stand adapter before any execution of Heretic.
adapter=$(type -P run-on-v100 || true)
if [[ -n $adapter ]]; then
    adapter=$(realpath -- "$adapter")
fi
command=("${adapter:-run-on-v100}" /usr/bin/env "${project_env[@]}" HERETIC_REQUIRE_V100=1 "$heretic" --model "$model" "${args[@]}")

cd -- "$root"
if (( dry_run )); then
    printf 'cd %q\n' "$root"
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

[[ -n $adapter ]] || fail "run-on-v100 is required but was not found on PATH"
[[ -x $heretic ]] || fail "Missing $heretic. Install the project in .venv first."
mkdir -p -- "$cache/tmp"
exec "${command[@]}"
