#!/usr/bin/env python3
"""sherpa-onnx가 빈 문자열만 내놓는 원인을 좁히는 진단 스크립트.

사용:  python debug_sherpa.py models\\sherpa-ko
(compare_stt.py 와 같은 폴더에서 실행. data\\wavs\\001_1m.wav 가 있으면 함께 시험)

핵심 판별: 모델 폴더의 test_wavs(공식 예제 음성)가 인식되는가?
  - 예제도 빈 문자열  -> 모델 파일/설치/sherpa-onnx 버전 문제
  - 예제는 되고 내 녹음만 빈 문자열 -> 입력 음량·형식 문제
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_stt import read_wav  # noqa: E402


def stats(x):
    return f"len={len(x)/16000:.1f}s max={np.abs(x).max():.3f} rms={np.sqrt((x**2).mean()):.4f}"


def build(sherpa_onnx, d, variant):
    suf = ".int8.onnx" if variant == "int8" else ".onnx"
    kw = dict(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / f"encoder-epoch-99-avg-1{suf}"),
        decoder=str(d / f"decoder-epoch-99-avg-1{suf}"),
        joiner=str(d / f"joiner-epoch-99-avg-1{suf}"),
        num_threads=2, sample_rate=16000, feature_dim=80,
        decoding_method="greedy_search",
    )
    return sherpa_onnx.OnlineRecognizer.from_transducer(**kw)


def decode(rec, x, sr=16000, tail=1.0):
    s = rec.create_stream()
    s.accept_waveform(sr, x)
    s.accept_waveform(sr, np.zeros(int(tail * sr), dtype=np.float32))
    s.input_finished()
    n = 0
    while rec.is_ready(s):
        rec.decode_stream(s)
        n += 1
    r = rec.get_result(s)
    return (r if isinstance(r, str) else getattr(r, "text", repr(r))), n


def main():
    import sherpa_onnx
    d = Path(sys.argv[1])
    print("sherpa_onnx", getattr(sherpa_onnx, "__version__", "?"))
    print("\n[폴더 파일]")
    for p in sorted(d.iterdir()):
        print(f"  {p.name:45s} {p.stat().st_size/1e6:8.2f} MB" if p.is_file() else f"  {p.name}/")
    tk = (d / "tokens.txt").read_text(encoding="utf-8").splitlines()
    print(f"\n[tokens.txt] {len(tk)}줄, 앞 8줄: {tk[:8]}")

    cases = []
    for w in sorted((d / "test_wavs").glob("*.wav"))[:3]:
        try:
            x, sr = read_wav(w)
            cases.append((f"공식예제 {w.name}", x, sr))
        except Exception as e:  # noqa: BLE001
            print("예제 읽기 실패:", w, e)
    mine = Path("data/wavs/001_1m.wav")
    if mine.exists():
        x, sr = read_wav(mine)
        cases.append(("내 녹음", x, sr))
        peak = x / max(np.abs(x).max(), 1e-6) * 0.9
        cases.append(("내 녹음(피크 정규화 0.9)", peak.astype(np.float32), sr))
        cases.append(("내 녹음(x4 증폭)", np.clip(x * 4, -1, 1).astype(np.float32), sr))
    if not cases:
        sys.exit("시험할 음성이 없습니다 (test_wavs 폴더 또는 data/wavs/001_1m.wav)")

    for variant in ("int8", "fp32"):
        print(f"\n===== encoder/decoder/joiner: {variant} =====")
        try:
            rec = build(sherpa_onnx, d, variant)
        except Exception as e:  # noqa: BLE001
            print("  모델 생성 실패:", repr(e))
            continue
        for name, x, sr in cases:
            try:
                text, n = decode(rec, x, sr)
                print(f"  {name:28s} sr={sr} {stats(x)} decode호출={n}\n     -> '{text}'")
            except Exception as e:  # noqa: BLE001
                print(f"  {name}: 실패 {e!r}")


if __name__ == "__main__":
    main()
