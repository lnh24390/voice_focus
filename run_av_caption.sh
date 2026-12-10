#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${AV_CAPTION_VENV:-$HOME/Desktop/av_caption}"
python_bin="$venv_dir/bin/python"
app="$project_dir/stt_face_tracking_latest.py"
if [[ ! -f "$app" ]]; then
    app="$project_dir/src/stt_face_tracking.py"
fi

if [[ ! -x "$python_bin" ]]; then
    echo "가상환경의 Python을 찾을 수 없습니다. $python_bin" >&2
    exit 1
fi

case "${1:-}" in
    -h|--help|--check-cuda|--list-devices)
        exec "$python_bin" -B -u "$app" "$@"
        ;;
esac

export FACE_MODEL_PATH="${FACE_MODEL_PATH:-$project_dir/data/face_landmarker.task}"
if [[ ! -r "$FACE_MODEL_PATH" ]]; then
    echo "얼굴 랜드마크 모델을 읽을 수 없습니다. $FACE_MODEL_PATH" >&2
    exit 1
fi

model="${STT_MODEL_PATH:-}"
if [[ -z "$model" ]]; then
    cache="$project_dir/models/hf/hub/models--Systran--faster-whisper-small"
    if [[ -r "$cache/refs/main" ]]; then
        revision="$(<"$cache/refs/main")"
        model="$cache/snapshots/$revision"
    fi
    if [[ -z "$model" || ! -r "$model/model.bin" || ! -r "$model/config.json" || ! -r "$model/tokenizer.json" ]]; then
        echo "로컬 Whisper small 모델을 찾을 수 없습니다. STT_MODEL_PATH에 모델 폴더를 지정하세요." >&2
        exit 1
    fi
fi

exec "$python_bin" -B -u "$app" --model "$model" --offline --device cuda --compute-type float16 "$@"
