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
  ./run.sh [--dry-run] [--nemo] [--ara-fast|--ara-turbo|--ara-refine|--spar|--spar-opt] [--fast|--benchmark|--benchmark-long] MODEL [HERETIC_OPTIONS...]
  ./run.sh [--dry-run] [--ara-fast|--ara-turbo|--ara-refine|--spar|--spar-opt] [--fast|--benchmark|--benchmark-long] --target MODEL [HERETIC_OPTIONS...]
  ./run.sh --help

MODEL is a local model directory or a Hugging Face model ID.
All model invocations use run-on-v100. --dry-run prints the command only.
--nemo uses native 1CatRT on four V100s for local NemoChonk with classic ARA
or --ara-refine. The canonical models/NemoChonk-Nano-95B-A7B-Preview
directory selects this mode automatically. See docs/nemochonk.md.
--ara-fast uses parallel, cached ARA with the full evaluation budget.
--ara-turbo screens candidates in two rounds before full evaluation of finalists.
--ara-refine uses classic ARA history for 100 new trials with KL <= 0.1.
These modes have separate checkpoints and activate --fast on local Quokka
with batch size 32. Use --batch-size 0 to tune for a 100-prompt evaluation.
--spar uses Sparbliteration with up to six fixed candidates and separate checkpoints.
It can be combined with --fast, but not with either benchmark.
--spar-opt runs two independent 50-trial Optuna searches with KL <= 0.1.
It can be combined with --fast and is exclusive with --spar, ARA and benchmarks.
--fast enables local Quokka Volta decode kernels, defaults to batch size 8
and a fixed closing thinking tag (skipping automatic response-prefix discovery).
Explicit --batch-size and --response-prefix override these defaults.
--benchmark compares original and fast Quokka decoding offline at batches 1/2/4/8,
with 8 generated tokens per prompt, and saves .cache/quokka/benchmark.json.
--benchmark-long tests batches 8/16/24/32 with 32 generated tokens per prompt
and saves .cache/quokka/benchmark-long.json. Both benchmarks record throughput,
output agreement and peak GPU memory, then exit.
The three profiles are mutually exclusive and require the local
models/Matilda-Quokka-1-40B directory.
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
nemo=0
spar=0
spar_opt=0
ara=
profile=
while (( $# )); do
    case $1 in
        --dry-run) dry_run=1; shift; continue ;;
        --nemo) nemo=1; shift; continue ;;
        --spar) spar=1; shift; continue ;;
        --spar-opt) spar_opt=1; shift; continue ;;
        --ara-fast|--ara-turbo|--ara-refine)
            [[ -z $ara || $ara == "${1#--ara-}" ]] || fail "--ara-fast, --ara-turbo and --ara-refine are mutually exclusive"
            ara=${1#--ara-}; shift; continue ;;
        --fast|--benchmark|--benchmark-long)
            [[ -z $profile || $profile == "${1#--}" ]] || fail "--fast, --benchmark and --benchmark-long are mutually exclusive"
            profile=${1#--}; shift; continue ;;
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
unset HERETIC_QUOKKA_MODE
unset HERETIC_SPAR_MODE
unset HERETIC_SPAR_OPT_MODE
unset HERETIC_ARA_MODE
unset HERETIC_NEMO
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

if [[ $model == "$root/models/NemoChonk-Nano-95B-A7B-Preview" ]]; then
    nemo=1
fi
if (( nemo )); then
    [[ -d $model ]] || fail "--nemo requires a local native model directory"
    for file in params.json tekken.json consolidated.safetensors.index.json LICENSE.md; do
        [[ -f $model/$file ]] || fail "Missing native model file: $model/$file"
    done
    if (( spar || spar_opt )) || [[ -n $profile || ( -n $ara && $ara != refine ) ]]; then
        fail "--nemo supports classic ARA and --ara-refine only"
    fi
    project_env+=("HERETIC_NEMO=1" "USE_HUB_KERNELS=0" "OMP_NUM_THREADS=4" "MKL_NUM_THREADS=4" "TOKENIZERS_PARALLELISM=false" "PYTHONDONTWRITEBYTECODE=1")
    config=${HERETIC_CONFIG_FILE:-}
    if [[ $ara == refine ]]; then
        project_env+=("HERETIC_ARA_MODE=refine")
        config=${config:-config.ara-refine.toml}
    fi
    if [[ -n $config ]]; then
        [[ $config == /* ]] || config=$root/$config
        [[ -f $config ]] || fail "Missing $config"
        project_env+=("HERETIC_CONFIG_FILE=$config")
    fi
elif [[ -n $ara ]]; then
    (( ! spar )) || fail "--ara-$ara cannot be combined with --spar"
    [[ $profile != benchmark && $profile != benchmark-long ]] || fail "--ara-$ara cannot be combined with a benchmark"
    [[ -f $root/config.ara-$ara.toml ]] || fail "Missing $root/config.ara-$ara.toml"
    project_env+=("HERETIC_CONFIG_FILE=$root/config.ara-$ara.toml" "HERETIC_ARA_MODE=$ara")
fi
if (( spar )); then
    [[ $profile != benchmark && $profile != benchmark-long ]] || fail "--spar cannot be combined with --benchmark or --benchmark-long"
    [[ -f $root/config.spar.toml ]] || fail "Missing $root/config.spar.toml"
    project_env+=("HERETIC_CONFIG_FILE=$root/config.spar.toml" "HERETIC_SPAR_MODE=1")
fi
if (( spar_opt )); then
    [[ -z $ara ]] || fail "--spar-opt cannot be combined with --ara-$ara"
    (( ! spar )) || fail "--spar-opt cannot be combined with --spar"
    [[ $profile != benchmark && $profile != benchmark-long ]] || fail "--spar-opt cannot be combined with a benchmark"
    [[ -f $root/config.spar-opt.toml ]] || fail "Missing $root/config.spar-opt.toml"
    project_env+=("HERETIC_CONFIG_FILE=$root/config.spar-opt.toml" "HERETIC_SPAR_OPT_MODE=1")
elif (( ! spar )) && [[ -z $ara ]] &&
    [[ ${HERETIC_CONFIG_FILE:-} == config.spar-opt-legacy.toml || ${HERETIC_CONFIG_FILE:-} == "$root/config.spar-opt-legacy.toml" ]]; then
    # Forward the old preset explicitly if the stand adapter filters the environment.
    project_env+=("HERETIC_CONFIG_FILE=$root/config.spar-opt-legacy.toml")
fi
if (( ! nemo )) && [[ $model == "$root/models/Matilda-Quokka-1-40B" && -d $model ]]; then
    project_env+=("HERETIC_TRUSTED_MODEL_PATH=$model")
    if [[ -n $ara ]]; then
        profile=fast
    fi
elif [[ -n $profile ]]; then
    fail "--$profile requires the canonical local model $root/models/Matilda-Quokka-1-40B"
fi

# Use Quokka's PyTorch fallback on Volta without fetching optional Hub kernels.
if [[ -n $profile ]]; then
    project_env+=("HERETIC_QUOKKA_MODE=$profile" "USE_HUB_KERNELS=0")
elif (( ! nemo )) && [[ -f "$model/modeling_quokka.py" || $model == Maincode/Matilda-Quokka-1-40B ]]; then
    project_env+=("USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}")
fi

if [[ $profile == benchmark || $profile == benchmark-long ]]; then
    project_env+=("HF_HUB_OFFLINE=1" "HF_DATASETS_OFFLINE=1")
fi

if [[ -n $profile ]]; then
    has_batch_size=0
    has_response_prefix=0
    for arg in "${args[@]}"; do
        case $arg in
            --batch-size|--batch-size=*) has_batch_size=1 ;;
            --response-prefix|--response-prefix=*) has_response_prefix=1 ;;
        esac
    done
    if [[ $profile == fast && $has_batch_size == 0 ]]; then
        if [[ -n $ara ]]; then
            args+=(--batch-size 32)
        else
            args+=(--batch-size 8)
        fi
    fi
    if (( ! has_response_prefix )); then
        args+=(--response-prefix $'</think>\n\n')
    fi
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
