#!/usr/bin/env python3
"""학습 환경 점검: 패키지·GPU·정밀도 지원 여부를 한 번에 출력한다.
사용: python check_train_env.py
"""
import importlib
import platform
import shutil
import sys

PKGS = [
    ("torch", "torch"), ("transformers", "transformers"), ("peft", "peft"),
    ("soundfile", "soundfile"), ("pyarrow", "pyarrow"), ("scipy", "scipy"),
    ("numpy", "numpy"), ("huggingface_hub", "huggingface_hub"),
]


def main():
    print(f"Python {sys.version.split()[0]} / {platform.platform()}")
    missing = []
    for label, mod in PKGS:
        try:
            m = importlib.import_module(mod)
            print(f"  OK   {label} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  없음 {label}  ({type(e).__name__})")
            missing.append(label)
    try:
        import torch
        print(f"\ntorch {torch.__version__}  CUDA 빌드 {torch.version.cuda}  사용 가능 {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            print(f"GPU {p.name}  VRAM 전체 {total / 2**30:.1f}GB / 지금 비어 있는 양 {free / 2**30:.1f}GB")
            print(f"bf16 지원 {torch.cuda.is_bf16_supported()}")
    except Exception as e:  # noqa: BLE001
        print(f"\ntorch 점검 실패: {e}")
    try:
        import soundfile as sf
        print(f"FLAC 지원 {'FLAC' in sf.available_formats()}")
    except Exception:  # noqa: BLE001
        pass
    print(f"\ndisk 여유: {shutil.disk_usage('.').free / 2**30:.0f} GB (Zeroth 전체에 약 10GB 필요)")
    if missing:
        pip_names = {"soundfile": "soundfile", "pyarrow": "pyarrow", "scipy": "scipy",
                     "transformers": "transformers", "peft": "peft", "huggingface_hub": "huggingface_hub"}
        need = [pip_names[m] for m in missing if m in pip_names]
        if need:
            print("\n설치 명령:\n  pip install " + " ".join(need))


if __name__ == "__main__":
    main()
