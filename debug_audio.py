#!/usr/bin/env python3
"""sherpa 모델이 내 녹음에서만 실패하는 이유를 좁히는 2차 진단.

1) 공식 예제 음성과 내 녹음의 음향 특성(음량·잡음바닥·SNR·주파수 분포·DC)을 나란히 출력
2) 내 녹음에 여러 변환(앞 무음 추가, 저주파 제거, 음량 맞춤, 무음 제거)을 적용해 sherpa로 재인식

사용:  python debug_audio.py models\\sherpa-ko
옵션:  --files 001_1m 003_1m 011_1m 015_1m   (data\\wavs 의 파일, 확장자 제외·접두 일치)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_stt import read_wav  # noqa: E402


# ---------------------------------------------------------------- 음향 지표
def frame_rms(x, n=320):
    m = len(x) // n
    f = x[: m * n].reshape(m, n)
    return np.sqrt((f ** 2).mean(axis=1) + 1e-12)


def metrics(x, sr=16000):
    fr = frame_rms(x, int(0.02 * sr))
    lo, hi = float(np.percentile(fr, 10)), float(np.percentile(fr, 90))
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    tot = spec.sum() + 1e-12
    return dict(
        sec=len(x) / sr,
        peak=float(np.abs(x).max()),
        rms=float(np.sqrt((x ** 2).mean())),
        dc=float(x.mean()),
        floor=lo,
        speech=hi,
        snr_db=20 * np.log10(hi / lo),
        low_pct=100 * spec[freqs < 200].sum() / tot,
        mid_pct=100 * spec[(freqs >= 200) & (freqs < 4000)].sum() / tot,
        high_pct=100 * spec[freqs >= 4000].sum() / tot,
    )


def fmt_metrics(name, m):
    return (f"{name:26s} {m['sec']:4.1f}s peak={m['peak']:.2f} rms={m['rms']:.3f} "
            f"dc={m['dc']:+.4f} 잡음바닥={m['floor']:.4f} SNR≈{m['snr_db']:4.1f}dB "
            f"에너지% <200Hz={m['low_pct']:4.1f} 200-4k={m['mid_pct']:4.1f} >4k={m['high_pct']:4.1f}")


# ---------------------------------------------------------------- 변환
def v_pad_silence(x, sr=16000, sec=1.0):
    return np.concatenate([np.zeros(int(sec * sr), np.float32), x]).astype(np.float32)


def v_highpass(x, sr=16000, cutoff=80.0):
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / sr) < cutoff] = 0
    return np.fft.irfft(X, len(x)).astype(np.float32)


def v_match_rms(x, target=0.1):
    r = float(np.sqrt((x ** 2).mean())) + 1e-9
    return np.clip(x * (target / r), -1, 1).astype(np.float32)


def v_trim(x, sr=16000, thr_ratio=0.3, pad=0.2):
    fr = frame_rms(x, int(0.02 * sr))
    th = thr_ratio * float(np.percentile(fr, 90))
    idx = np.where(fr > th)[0]
    if len(idx) == 0:
        return x
    n = int(0.02 * sr)
    a = max(0, idx[0] * n - int(pad * sr))
    b = min(len(x), (idx[-1] + 1) * n + int(pad * sr))
    return x[a:b].astype(np.float32)


VARIANTS = [
    ("원본", lambda x: x),
    ("앞에 무음 1초", v_pad_silence),
    ("저주파(<80Hz) 제거", v_highpass),
    ("음량 맞춤(rms 0.1)", v_match_rms),
    ("앞뒤 무음 제거", v_trim),
    ("저주파 제거+음량 맞춤+무음 제거", lambda x: v_trim(v_match_rms(v_highpass(x)))),
]


# ---------------------------------------------------------------- sherpa
def build(sherpa_onnx, d, variant="int8"):
    suf = ".int8.onnx" if variant == "int8" else ".onnx"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / f"encoder-epoch-99-avg-1{suf}"),
        decoder=str(d / f"decoder-epoch-99-avg-1{suf}"),
        joiner=str(d / f"joiner-epoch-99-avg-1{suf}"),
        num_threads=2, sample_rate=16000, feature_dim=80, decoding_method="greedy_search")


def decode(rec, x, sr=16000, tail=1.0):
    s = rec.create_stream()
    s.accept_waveform(sr, x)
    s.accept_waveform(sr, np.zeros(int(tail * sr), dtype=np.float32))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    r = rec.get_result(s)
    return (r if isinstance(r, str) else getattr(r, "text", repr(r))).strip()


def pick_files(prefixes):
    wavs = sorted(Path("data/wavs").glob("*.wav"))
    out = []
    for p in prefixes:
        out += [w for w in wavs if w.stem.startswith(p)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--files", nargs="+", default=["001_1m", "003_1m", "011_1m", "015_1m"])
    a = ap.parse_args()
    d = Path(a.model_dir)

    print("[1] 음향 지표 비교 (공식 예제 vs 내 녹음)")
    for w in sorted((d / "test_wavs").glob("*.wav"))[:4]:
        x, sr = read_wav(w)
        print(fmt_metrics("공식 " + w.name, metrics(x, sr)))
    mine = pick_files(a.files)
    if not mine:
        sys.exit("data\\wavs 에서 파일을 찾지 못했습니다")
    for w in mine:
        x, sr = read_wav(w)
        print(fmt_metrics("내 " + w.name, metrics(x, sr)))

    import sherpa_onnx
    rec = build(sherpa_onnx, d)
    print("\n[2] 변환별 sherpa 인식 결과 (int8)")
    for w in mine:
        x, sr = read_wav(w)
        print(f"\n  {w.name}")
        for name, fn in VARIANTS:
            try:
                t = decode(rec, fn(x))
            except Exception as e:  # noqa: BLE001
                t = f"(실패 {e!r})"
            print(f"    {name:30s} -> '{t}'")


if __name__ == "__main__":
    main()
