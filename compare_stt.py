#!/usr/bin/env python3
"""한국어 STT 후보 비교 도구 (Day 1~2용).

하위 명령
  record   문장을 보여 주고 마이크로 녹음 (거리 라벨 포함)
  eval     녹음 파일을 여러 STT 후보로 돌려 CER·지연을 표로 출력
  selftest 마이크·모델 없이 CER 계산과 표 출력만 점검

예시
  python compare_stt.py record --sentences sentences_ko.txt --dist 1m
  python compare_stt.py record --sentences sentences_ko.txt --dist 2m
  python compare_stt.py eval --backends fw:small fw:large-v3-turbo \
      --sherpa-dir ./models/sherpa-onnx-streaming-zipformer-korean-2024-06-16 \
      --backends sherpa
"""
import argparse
import csv
import re
import statistics
import sys
import time
import unicodedata
import wave
from pathlib import Path

DATA = Path("data")
WAVS = DATA / "wavs"
REF = DATA / "ref.tsv"
SR = 16000


def set_data_dir(path):
    """평가 데이터 폴더를 바꾼다 (기본 data). 예: data_hard"""
    global DATA, WAVS, REF
    DATA = Path(path)
    WAVS, REF = DATA / "wavs", DATA / "ref.tsv"


def parse_label(label):
    """파일명 라벨 -> (화자, 거리, 조건).
    '1m' -> ('-','1m',''), 's1-1m' -> ('s1','1m',''), 's1-3m-snr10' -> ('s1','3m','snr10')"""
    parts = label.split("-")
    spk = "-"
    if re.fullmatch(r"s\d+", parts[0]) and len(parts) > 1:
        spk, parts = parts[0], parts[1:]
    return spk, parts[0], "-".join(parts[1:])


def group_key(label, by):
    spk, dist, cond = parse_label(label)
    return {"label": label, "speaker": spk, "distance": dist, "condition": cond or "clean"}[by]


# ----------------------------------------------------------------- 오디오 입출력
def read_wav(path):
    """16bit PCM wav -> (float32 mono numpy, sample_rate). 표준 라이브러리만 사용."""
    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: 16bit PCM wav만 지원합니다 (sampwidth={sw})")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path, x_float, sr=SR):
    import numpy as np
    x = np.clip(x_float, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


# ----------------------------------------------------------------- CER
_PUNCT = re.compile(r"[^\w가-힣]", re.UNICODE)


_NATIVE_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
                "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
_NATIVE_UNITS = {"하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "석": 3, "서": 3,
                 "넷": 4, "네": 4, "넉": 4, "너": 4, "다섯": 5, "여섯": 6, "일곱": 7,
                 "여덟": 8, "아홉": 9}
_NATIVE_COUNTERS = "시간|시|명|번째|번|개|살|분|가지|권|장|곳|마리|대|잔|채"
_RE_NATIVE = re.compile(
    r"(?=[열스서마쉰예일여아한하두둘세셋석네넷넉너다여아])"
    r"(열|스물|스무|서른|마흔|쉰|예순|일흔|여든|아흔)?"
    r"(다섯|여섯|일곱|여덟|아홉|하나|한|두|둘|세|셋|석|서|네|넷|넉|너)?"
    r"\s*(" + _NATIVE_COUNTERS + r")")
_SINO_DIGITS = {"영": 0, "공": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6,
                "칠": 7, "팔": 8, "구": 9}
_SINO_UNITS = {"십": 10, "백": 100, "천": 1000}
_SINO_COUNTERS = "학년|개월|퍼센트|교시|층|월|일|년|분|초|호|번|회|주|원|점|도|조|반|차"
_RE_SINO = re.compile(r"([영공일이삼사오육칠팔구십백천만]+)\s*(" + _SINO_COUNTERS + r")")


def _native_to_int(m):
    tens, unit = m.group(1), m.group(2)
    if not tens and not unit:
        return None
    return (_NATIVE_TENS.get(tens, 0)) + (_NATIVE_UNITS.get(unit, 0))


def _sino_to_int(tok):
    """십이->12, 이십칠->27, 이공이삼->2023(자릿수 나열). 해석 불가면 None."""
    if tok[0] == "만":          # '만점', '만원' 처럼 앞에 수가 없는 만은 수량이 아님
        return None
    if all(c in _SINO_DIGITS for c in tok):
        return int("".join(str(_SINO_DIGITS[c]) for c in tok)) if len(tok) > 1 or tok else None
    total, section, cur = 0, 0, None
    for c in tok:
        if c in _SINO_DIGITS:
            cur = _SINO_DIGITS[c]
        elif c in _SINO_UNITS:
            section += (cur if cur is not None else 1) * _SINO_UNITS[c]
            cur = None
        elif c == "만":
            section += cur or 0
            total += (section or 1) * 10000
            section, cur = 0, None
        else:
            return None
    return total + section + (cur or 0)


def to_digits(text):
    """수량 표현의 한글 수사를 아라비아 숫자로 통일한다 (예: 아홉 시->9시, 이십칠 일->27일,
    세 번째->3번째, 일 층->1층). 정답과 인식 결과에 같은 변환을 적용하므로 표기 차이만 사라진다."""
    def nat(m):
        n = _native_to_int(m)
        return m.group(0) if n is None else f"{n}{m.group(3)}"

    def sino(m):
        if m.group(1) == "이" and m.group(2) == "번":   # '이번'(this time)은 숫자가 아니다
            return m.group(0)
        n = _sino_to_int(m.group(1))
        return m.group(0) if n is None else f"{n}{m.group(2)}"
    return _RE_SINO.sub(sino, _RE_NATIVE.sub(nat, text))


def normalize(text, digits=True):
    """비교용 정규화: NFKC, 소문자, (digits=True면) 수사->아라비아 숫자, 공백·구두점 제거."""
    t = unicodedata.normalize("NFKC", text).lower()
    if digits:
        t = to_digits(t)
    return _PUNCT.sub("", t).replace("_", "")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp, digits=True):
    r, h = normalize(ref, digits), normalize(hyp, digits)
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


# ----------------------------------------------------------------- 후보(backend)
def register_cuda_dlls():
    """Windows: pip로 설치된 nvidia-*(cublas, cudnn)와 torch\\lib 폴더를 DLL 검색 경로에 등록한다.
    CTranslate2(faster-whisper)가 cublas64_12.dll 등을 못 찾는 문제를 막기 위한 것."""
    if sys.platform != "win32":
        return
    import glob
    import os
    import site
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    cands = []
    for sp in roots:
        cands += glob.glob(os.path.join(sp, "nvidia", "*", "bin"))
        cands.append(os.path.join(sp, "torch", "lib"))
    found = []
    for d in cands:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            if glob.glob(os.path.join(d, "cublas64_12.dll")):
                found.append(d)
    print("cublas64_12.dll 위치:", found if found else "찾지 못함 (pip install nvidia-cublas-cu12 필요)")


class FasterWhisper:
    def __init__(self, model, device="cuda", compute_type="float16"):
        if device == "cuda":
            register_cuda_dlls()
        from faster_whisper import WhisperModel
        self.name = f"fw:{model}"
        self.m = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, path):
        segs, _ = self.m.transcribe(
            str(path), language="ko", beam_size=5,
            vad_filter=True, condition_on_previous_text=False,
        )
        return "".join(s.text for s in segs).strip()


class Sherpa:
    """sherpa-onnx 스트리밍 transducer. 모델 폴더에서 파일을 이름 패턴으로 찾는다."""

    def __init__(self, model_dir, num_threads=4, provider="cpu"):
        import sherpa_onnx
        self.name = "sherpa:" + Path(model_dir).name
        d = Path(model_dir)

        def pick(pattern):
            c = sorted(d.glob(pattern))
            if not c:
                raise FileNotFoundError(f"{d} 에서 {pattern} 파일을 찾지 못했습니다")
            return str(c[0])

        self.r = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=pick("tokens.txt"),
            encoder=pick("encoder*.int8.onnx"),
            decoder=pick("decoder*.onnx"),
            joiner=pick("joiner*.int8.onnx"),
            num_threads=num_threads,
            sample_rate=SR,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=provider,
        )

    def transcribe(self, path):
        import numpy as np
        x, sr = read_wav(path)
        s = self.r.create_stream()
        s.accept_waveform(sr, x)
        s.accept_waveform(sr, np.zeros(int(0.66 * sr), dtype=np.float32))  # 꼬리 패딩
        s.input_finished()
        while self.r.is_ready(s):
            self.r.decode_stream(s)
        res = self.r.get_result(s)
        return (res if isinstance(res, str) else res.text).strip()


class Dummy:
    """자체 점검용: 정답에 약간의 오류를 섞어 돌려준다."""

    def __init__(self, name="dummy", noise=0):
        self.name, self.noise, self._ref = name, noise, {}

    def set_refs(self, refs):
        self._ref = refs

    def transcribe(self, path):
        t = self._ref[Path(path).name]
        return t[: len(t) - self.noise] if self.noise else t


def build_backends(args):
    out = []
    for spec in args.backends:
        if spec.startswith("fw:"):
            out.append(FasterWhisper(spec[3:], args.device, args.compute_type))
        elif spec == "sherpa":
            if not args.sherpa_dir:
                sys.exit("sherpa 후보는 --sherpa-dir 모델 폴더가 필요합니다")
            out.append(Sherpa(args.sherpa_dir, args.threads, args.sherpa_provider))
        elif spec.startswith("dummy"):
            out.append(Dummy(spec, noise=int(spec.split(":")[1]) if ":" in spec else 0))
        else:
            sys.exit(f"알 수 없는 후보: {spec}  (fw:<모델>, sherpa 중 선택)")
    return out


# ----------------------------------------------------------------- 명령: record
def level_verdict(peak):
    """녹음 음량 판정. 공식 예제 음성은 peak 0.7~0.95, rms 0.1 안팎이다."""
    if peak < 0.15:
        return "너무 작음 (마이크 입력 볼륨을 올리거나 가까이서 녹음)"
    if peak < 0.3:
        return "작은 편"
    if peak > 0.98:
        return "클리핑 위험 (볼륨을 낮추세요)"
    return "적당"


def cmd_level(args):
    """3초 녹음으로 마이크 입력 레벨만 확인한다 (파일은 저장하지 않음)."""
    import numpy as np
    import sounddevice as sd
    print(f"{args.seconds}초 동안 평소 목소리로 말해 보세요...")
    x = sd.rec(int(args.seconds * SR), samplerate=SR, channels=1, dtype="float32",
               device=args.device_index)
    sd.wait()
    x = x.reshape(-1)
    peak, rms = float(np.abs(x).max()), float((x ** 2).mean() ** 0.5)
    print(f"peak={peak:.2f} rms={rms:.3f}  -> {level_verdict(peak)}")
    if args.gain_db:
        g = 10 ** (args.gain_db / 20)
        print(f"  (+{args.gain_db:g} dB 적용 시 peak={min(peak * g, 9.99):.2f} rms={rms * g:.3f}  "
              f"-> {level_verdict(peak * g)})")


def cmd_record(args):
    set_data_dir(args.data_dir)
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as e:  # noqa: BLE001
        sys.exit(f"sounddevice가 필요합니다: pip install sounddevice  ({e})")
    sents = [s.strip() for s in Path(args.sentences).read_text(encoding="utf-8").splitlines()
             if s.strip() and not s.startswith("#")]
    WAVS.mkdir(parents=True, exist_ok=True)
    RAW = WAVS.parent / "wavs_raw"
    gain = 10 ** (args.gain_db / 20)
    if args.gain_db:
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"디지털 게인 +{args.gain_db:g} dB (x{gain:.2f}) 적용. 원본은 {RAW} 에 보관합니다.")
    rows = {}
    if REF.exists():
        for line in REF.read_text(encoding="utf-8").splitlines():
            f, _, r = line.partition("\t")
            rows[f] = r
    label = f"{args.speaker}-{args.dist}" if args.speaker else args.dist
    print(f"문장 {len(sents)}개, 라벨 '{label}'. 각 문장마다 Enter로 시작, 다시 Enter로 종료합니다.")
    print("건너뛰려면 s + Enter, 종료는 q + Enter.\n")
    for i, text in enumerate(sents, 1):
        fname = f"{i:03d}_{label}.wav"
        if (WAVS / fname).exists() and not args.overwrite:
            continue
        print(f"[{i}/{len(sents)}] {text}")
        cmd = input("  Enter=녹음 시작 > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            continue
        while True:
            chunks = []
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                device=args.device_index,
                                callback=lambda indata, f, t, s: chunks.append(indata.copy())):
                input("  녹음 중... Enter=종료 > ")
            x = np.concatenate(chunks).reshape(-1)
            peak, rms = float(np.abs(x).max()), float((x ** 2).mean() ** 0.5)
            print(f"  음량: peak={peak:.2f} rms={rms:.3f}  {level_verdict(peak)}")
            if peak >= args.min_peak:
                break
            if input("  음량이 낮습니다. 다시 녹음할까요? (Enter=다시, k=그대로 저장) > ").strip().lower() == "k":
                break
        if args.gain_db:
            write_wav(RAW / fname, x)
            x = np.clip(x * gain, -1.0, 1.0)
            if float(np.abs(x).max()) >= 0.999:
                print("  [주의] 게인 적용 후 클리핑 발생. --gain-db 를 낮추세요.")
        write_wav(WAVS / fname, x)
        rows[fname] = text
        REF.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items())), encoding="utf-8")
        print(f"  저장: {fname} ({len(x) / SR:.1f}s)\n")


# ----------------------------------------------------------------- 명령: eval
def load_refs():
    if not REF.exists():
        sys.exit(f"{REF} 가 없습니다. 먼저 record 를 실행하세요.")
    refs = {}
    for line in REF.read_text(encoding="utf-8").splitlines():
        f, _, r = line.partition("\t")
        if f and (WAVS / f).exists():
            refs[f] = r
    return refs


def dist_of(fname):
    m = re.match(r"\d+_(.+)\.wav$", fname)
    return m.group(1) if m else "?"


def run_eval(backends, refs, out_csv):
    rows = []
    for b in backends:
        if isinstance(b, Dummy):
            b.set_refs(refs)
        first = next(iter(refs))
        b.transcribe(WAVS / first)  # 워밍업(시간 측정 제외)
        for f, ref in sorted(refs.items()):
            x, sr = read_wav(WAVS / f)
            t0 = time.perf_counter()
            hyp = b.transcribe(WAVS / f)
            dt = time.perf_counter() - t0
            rows.append(dict(backend=b.name, file=f, dist=dist_of(f), ref=ref, hyp=hyp,
                             cer=cer(ref, hyp), cer_raw=cer(ref, hyp, digits=False),
                             sec=dt, rtf=dt / (len(x) / sr)))
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(rows, by="label"):
    names = sorted({r["backend"] for r in rows})
    dists = sorted({group_key(r["dist"], by) for r in rows})
    head = ["후보"] + [f"CER({d})" for d in dists] + ["CER(전체)", "원문 CER(전체)", "지연 평균(s)", "RTF 평균"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        rs = [r for r in rows if r["backend"] == n]
        cells = [n]
        for d in dists:
            v = [r["cer"] for r in rs if group_key(r["dist"], by) == d]
            cells.append(f"{statistics.mean(v) * 100:.1f}%" if v else "-")
        cells += [f"{statistics.mean(r['cer'] for r in rs) * 100:.1f}%",
                  f"{statistics.mean(r.get('cer_raw', r['cer']) for r in rs) * 100:.1f}%",
                  f"{statistics.mean(r['sec'] for r in rs):.2f}",
                  f"{statistics.mean(r['rtf'] for r in rs):.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def extra_tables(rows, by):
    """라벨이 화자·거리·조건으로 나뉘는 경우 축별 표를 추가로 만든다."""
    out = ""
    for ax, title in [("speaker", "화자별"), ("distance", "거리별"), ("condition", "조건별")]:
        if ax == by or len({group_key(r["dist"], ax) for r in rows}) < 2:
            continue
        out += f"\n\n**{title}**\n\n" + summarize(rows, ax)
    return out


def cmd_eval(args):
    set_data_dir(args.data_dir)
    refs = load_refs()
    print(f"평가 파일 {len(refs)}개, 후보 {args.backends}")
    import numpy as np
    quiet = [f for f in refs if float(np.abs(read_wav(WAVS / f)[0]).max()) < 0.15]
    if quiet:
        print(f"[경고] 음량이 너무 작은 파일 {len(quiet)}개 (peak<0.15): {quiet[:5]}... "
              "결과가 실제보다 나쁘게 나올 수 있습니다. 재녹음을 권장합니다.")
    rows = run_eval(build_backends(args), refs, args.out)
    table = summarize(rows, args.group_by)
    extra = extra_tables(rows, args.group_by)
    print("\n" + table + extra)
    Path(args.out).with_suffix(".md").write_text(table + "\n" + extra + "\n", encoding="utf-8")
    print(f"\n상세: {args.out}  /  요약: {Path(args.out).with_suffix('.md')}")
    worst = sorted(rows, key=lambda r: -r["cer"])[:5]
    print("\n오류 큰 사례 상위 5개 (후보, 정답 -> 인식):")
    for r in worst:
        print(f"  [{r['backend']}] {r['ref']} -> {r['hyp']}  (CER {r['cer'] * 100:.0f}%)")


# ----------------------------------------------------------------- 명령: noise-rec / mix
def speech_rms(x, sr=SR):
    """발화 구간만의 RMS. 20ms 프레임 중 최대 프레임보다 20dB 이내인 것만 사용(무음 제외)."""
    import numpy as np
    n = int(sr * 0.02)
    m = len(x) // n
    if m == 0:
        return float((x ** 2).mean() ** 0.5)
    fr = x[: m * n].reshape(m, n)
    r = (fr ** 2).mean(axis=1) ** 0.5
    act = r > r.max() * 0.1
    if not act.any():
        return 0.0
    return float((fr[act] ** 2).mean() ** 0.5)


def pink_noise(n, rng):
    import numpy as np
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    y = np.fft.irfft(spec, n).astype(np.float32)
    return y / (float((y ** 2).mean() ** 0.5) + 1e-9)


def mix_snr(x, noise, snr_db):
    """발화 RMS 대비 snr_db 가 되도록 noise 를 섞는다. 클리핑되면 전체를 줄여 SNR은 유지."""
    import numpy as np
    nr = float((noise ** 2).mean() ** 0.5) + 1e-9
    target = speech_rms(x) / (10 ** (snr_db / 20))
    y = x + noise * (target / nr)
    pk = float(np.abs(y).max())
    if pk > 0.98:
        y = y * (0.98 / pk)
    return y.astype(np.float32)


def cmd_noise_rec(args):
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as e:  # noqa: BLE001
        sys.exit(f"sounddevice가 필요합니다: pip install sounddevice  ({e})")
    set_data_dir(args.data_dir)
    out = DATA / "noise"
    out.mkdir(parents=True, exist_ok=True)
    gain = 10 ** (args.gain_db / 20)
    print(f"{args.seconds:g}초 동안 교실 소리를 녹음합니다 (말하지 말고, 평소 시연 때처럼 주변 학생이 있는 상태로).")
    input("준비되면 Enter > ")
    x = sd.rec(int(args.seconds * SR), samplerate=SR, channels=1, dtype="float32", device=args.device_index)
    sd.wait()
    x = np.clip(x.reshape(-1) * gain, -1, 1)
    path = out / f"{args.name}.wav"
    write_wav(path, x)
    print(f"저장: {path}  rms={float((x ** 2).mean() ** 0.5):.4f} peak={float(np.abs(x).max()):.3f} "
          f"(게인 +{args.gain_db:g} dB)")
    print("※ 문장 녹음 때와 같은 --gain-db 를 써야 SNR 이 실제와 맞습니다.")


def cmd_mix(args):
    import numpy as np
    set_data_dir(args.data_dir)
    refs = load_refs()
    rng = np.random.default_rng(args.seed)
    if args.noise_file:
        noise, sr = read_wav(args.noise_file)
        if sr != SR:
            sys.exit(f"noise 파일 샘플레이트가 {SR}Hz 여야 합니다 (현재 {sr})")
        src = args.noise_file
    elif args.pink:
        noise, src = None, "pink"
    else:
        default = DATA / "noise" / "classroom.wav"
        if not default.exists():
            sys.exit(f"{default} 가 없습니다. noise-rec 로 교실 소리를 먼저 녹음하거나 --pink 를 쓰세요.")
        noise, _ = read_wav(default)
        src = str(default)
    print(f"소음 원본: {src}, SNR {args.snr} dB")
    tag = args.tag
    rows = dict(refs)
    made = 0
    for f, text in sorted(refs.items()):
        m = re.match(r"(\d+)_(.+)\.wav$", f)
        if not m or parse_label(m.group(2))[2]:        # 이미 조건이 붙은 파일(합성본)은 건너뜀
            continue
        x, _ = read_wav(WAVS / f)
        for snr in args.snr:
            if noise is None:
                nz = pink_noise(len(x), rng)
            else:
                if len(noise) < len(x):
                    nz = np.tile(noise, len(x) // len(noise) + 1)
                else:
                    nz = noise
                st = int(rng.integers(0, len(nz) - len(x) + 1))
                nz = nz[st: st + len(x)]
            name = f"{m.group(1)}_{m.group(2)}-{tag}{snr:g}.wav"
            write_wav(WAVS / name, mix_snr(x, nz, snr))
            rows[name] = text
            made += 1
    REF.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items())), encoding="utf-8")
    print(f"합성 파일 {made}개 생성 (조건 라벨 '{tag}<SNR>'). 평가: eval --data-dir {DATA} --group-by condition")


# ----------------------------------------------------------------- 명령: record-long / segment
def read_script(path):
    """대화 대본: 'sN: 문장' 한 줄이 한 발화. # 로 시작하는 줄은 무시."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"\s*(s\d+)\s*[:：]\s*(.+?)\s*$", line)
        if not m:
            sys.exit(f"대본 형식 오류(예: 's1: 문장'): {line}")
        out.append((m.group(1), m.group(2)))
    return out


def to_16k(x, sr):
    import numpy as np
    if sr == SR:
        return x
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        return resample_poly(x, SR // g, sr // g).astype(np.float32)
    except Exception:  # noqa: BLE001
        n = int(len(x) * SR / sr)
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def split_speech(x, min_silence=0.6, min_speech=0.25, pad=0.15, sr=SR):
    """에너지 기반 발화 구간 분할. 반환: [(start_s, end_s), ...].
    임계값 = max(하위10% 프레임 에너지 x3, 상위5% 에너지의 -20dB). min_silence 보다 짧은 쉼은 한 발화로 합친다."""
    import numpy as np
    hop = int(sr * 0.02)
    m = len(x) // hop
    if m == 0:
        return []
    r = np.sqrt((x[: m * hop].reshape(m, hop) ** 2).mean(axis=1) + 1e-12)
    thr = max(float(np.percentile(r, 10)) * 3.0, float(np.percentile(r, 95)) * 0.1)
    act = r > thr
    runs, i = [], 0
    while i < m:
        if act[i]:
            j = i
            while j < m and act[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    gap = int(round(min_silence / 0.02))
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    segs = [(a * 0.02, b * 0.02) for a, b in merged if (b - a) * 0.02 >= min_speech]
    total = len(x) / sr
    out = []
    for k, (a, b) in enumerate(segs):
        lo = max(0.0, a - pad)
        hi = min(total, b + pad)
        if out:
            lo = max(lo, out[-1][1])
        if k + 1 < len(segs):
            hi = min(hi, segs[k + 1][0] - 0.0)
        out.append((lo, hi))
    return out


def cmd_record_long(args):
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as e:  # noqa: BLE001
        sys.exit(f"sounddevice가 필요합니다: pip install sounddevice  ({e})")
    gain = 10 ** (args.gain_db / 20)
    print("Enter를 누르면 녹음이 시작되고, 다시 Enter를 누르면 끝납니다. 대본 줄 사이에 1초 정도 쉬세요.")
    input("시작 > ")
    chunks = []
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=args.device_index,
                        callback=lambda indata, f, t, s: chunks.append(indata.copy())):
        input("녹음 중... 끝나면 Enter > ")
    x = np.concatenate(chunks).reshape(-1)
    out = Path(args.out)
    if args.gain_db:
        raw = out.with_name(out.stem + "_raw.wav")
        write_wav(raw, x)
        print(f"원본 저장: {raw}")
    y = np.clip(x * gain, -1.0, 1.0)
    write_wav(out, y)
    clipped = int((np.abs(x * gain) >= 0.999).sum())
    print(f"저장: {out} ({len(y) / SR:.0f}초) peak={float(np.abs(y).max()):.2f} "
          f"rms={float((y ** 2).mean() ** 0.5):.3f} 클리핑 샘플 {clipped}개 (게인 +{args.gain_db:g} dB)")


def cmd_segment(args):
    import numpy as np
    set_data_dir(args.data_dir)
    script = read_script(args.script)
    x, sr = read_wav(args.audio)
    x = to_16k(x, sr)
    n = len(script)
    if args.whole:
        # 분할하지 않고 전체를 한 파일로 평가: 정답 = 대본 전체를 순서대로 이어 붙인 것
        WAVS.mkdir(parents=True, exist_ok=True)
        name = f"001_all-{args.dist}.wav"
        write_wav(WAVS / name, x)
        REF.write_text(f"{name}\t" + " ".join(t for _, t in script) + "\n", encoding="utf-8")
        print(f"전체 {len(x) / SR:.0f}초를 {WAVS / name} 한 파일로 저장, 정답은 대본 {n}줄을 이어 붙임.")
        print("평가: eval --data-dir", DATA, "--backends fw:small ...  (CER만 의미 있음, 지연은 무시)")
        return
    if args.min_silence is not None:
        cands = [args.min_silence]
    else:
        cands = [round(0.3 + 0.1 * i, 1) for i in range(13)]       # 0.3 ~ 1.5 초
    counts = {c: len(split_speech(x, c, args.min_speech, args.pad)) for c in cands}
    ok = [c for c in cands if counts[c] == n]
    print(f"녹음 {len(x) / SR:.0f}초, 대본 {n}줄. 쉼 기준(초)별 분할 개수: "
          + ", ".join(f"{c:g}→{counts[c]}" for c in cands))
    if not ok:
        best = min(cands, key=lambda c: abs(counts[c] - n))
        segs = split_speech(x, best, args.min_speech, args.pad)
        print(f"\n분할 개수가 대본 줄 수({n})와 같아지는 설정이 없습니다. (가장 가까운 {best:g}초 기준 {len(segs)}개)")
        print("발화별 시작~끝(초)과 길이. 지나치게 길면 두 줄이 합쳐진 것, 짧으면 한 줄이 쪼개진 것입니다:")
        for i, (a, b) in enumerate(segs, 1):
            flag = "  <- 길다" if b - a > 12 else ("  <- 짧다" if b - a < 0.8 else "")
            print(f"  {i:3d}: {a:7.1f} ~ {b:7.1f}  ({b - a:4.1f}s){flag}")
        sys.exit("--min-silence 를 직접 지정해 다시 시도하거나, 녹음에서 줄 사이 쉼을 더 길게 두세요.")
    chosen = ok[len(ok) // 2]
    segs = split_speech(x, chosen, args.min_speech, args.pad)
    WAVS.mkdir(parents=True, exist_ok=True)
    rows = {}
    if REF.exists():
        for line in REF.read_text(encoding="utf-8").splitlines():
            f, _, r = line.partition("\t")
            rows[f] = r
    names = [f"{i:03d}_{spk}-{args.dist}.wav" for i, (spk, _) in enumerate(script, 1)]
    if not args.overwrite and any((WAVS / f).exists() for f in names):
        sys.exit("이미 같은 이름의 파일이 있습니다. --overwrite 를 쓰거나 다른 --data-dir 를 지정하세요.")
    tsv = ["idx\tspeaker\tstart\tend\ttext"]
    for i, ((spk, text), (a, b), f) in enumerate(zip(script, segs, names), 1):
        write_wav(WAVS / f, x[int(a * SR): int(b * SR)])
        rows[f] = text
        tsv.append(f"{i}\t{spk}\t{a:.2f}\t{b:.2f}\t{text}")
    REF.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items())), encoding="utf-8")
    (DATA / "segments.tsv").write_text("\n".join(tsv) + "\n", encoding="utf-8")
    durs = [b - a for a, b in segs]
    print(f"\n쉼 기준 {chosen:g}초로 분할: {len(segs)}개 -> {WAVS}")
    print(f"발화 길이 평균 {sum(durs) / len(durs):.1f}s, 최소 {min(durs):.1f}s, 최대 {max(durs):.1f}s")
    print(f"구간표: {DATA / 'segments.tsv'} (대본과 소리를 몇 개 골라 들어 보며 순서가 맞는지 확인하세요)")


# ----------------------------------------------------------------- 명령: rescore
def cmd_rescore(args):
    """기존 결과 CSV(ref, hyp 열)를 현재 정규화 규칙으로 다시 채점한다. 모델은 다시 돌리지 않는다."""
    rows = []
    for path in args.csv:
        with open(path, encoding="utf-8-sig", newline="") as fp:
            for r in csv.DictReader(fp):
                rows.append(dict(backend=r["backend"], file=r["file"], dist=r["dist"],
                                 ref=r["ref"], hyp=r["hyp"],
                                 cer=cer(r["ref"], r["hyp"]), cer_raw=cer(r["ref"], r["hyp"], digits=False),
                                 sec=float(r["sec"]), rtf=float(r["rtf"])))
    table = summarize(rows, args.group_by) + extra_tables(rows, args.group_by)
    print(table)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    Path(args.out).with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(f"\n저장: {args.out} / {Path(args.out).with_suffix('.md')}")


# ----------------------------------------------------------------- 명령: selftest
def cmd_selftest(_):
    import numpy as np
    import tempfile
    assert cer("안녕하세요", "안녕하세요") == 0
    assert abs(cer("안녕하세요", "안녕하세") - 0.2) < 1e-9          # 삭제 1/5
    assert abs(cer("오늘 시험 있어요?", "오늘시험있어요") - 0.0) < 1e-9  # 공백·구두점 무시
    assert abs(cer("가나다라", "가마다라") - 0.25) < 1e-9            # 치환 1/4
    assert cer("", "") == 0 and cer("", "a") == 1
    for a, b in [("내일 오전 아홉 시까지", "내일 오전 9시까지"), ("이번 달 이십칠 일에", "이번 달 27일에"),
                 ("열두 시부터 한 시까지", "12시부터 1시까지"), ("식당은 일 층에", "식당은 1층에"),
                 ("네 명씩", "4명씩"), ("세 번째 단원부터 일곱 번째", "3번째 단원부터 7번째"),
                 ("스무 살", "20살"), ("백이십 원", "120원")]:
        assert cer(a, b) == 0, (a, b, normalize(a), normalize(b))
    assert normalize("이번 달") == "이번달"
    assert normalize("백 점 만점으로") == "100점만점으로" and cer("만 원", "만원") == 0
    assert cer("한국산업인력공단", "한국산업인력공단") == 0 and normalize("한글 파일") == "한글파일"
    assert parse_label("1m") == ("-", "1m", "") and parse_label("s2-3m-snr10") == ("s2", "3m", "snr10")
    assert group_key("s2-3m-snr10", "condition") == "snr10" and group_key("s2-3m", "condition") == "clean"
    rng = np.random.default_rng(1)
    t = np.arange(SR * 2) / SR
    sp = (0.3 * np.sin(2 * np.pi * 220 * t) * (t > 0.5)).astype(np.float32)   # 앞 0.5초 무음
    for snr in (20, 10, 5):
        nz = rng.standard_normal(len(sp)).astype(np.float32)
        y = mix_snr(sp, nz, snr)
        k = y - sp
        got = 20 * np.log10(speech_rms(sp) / float((k ** 2).mean() ** 0.5))
        assert abs(got - snr) < 0.3, (snr, got)
    assert abs(pink_noise(SR, rng)).max() > 0
    # 대화 분할 테스트: 발화 6줄(그중 하나는 안에 0.2초 쉼), 줄 사이 0.9초 무음 + 약한 배경소음
    rngd = np.random.default_rng(3)
    parts, tcur = [], 0
    lines_t = [1.0, 1.5, 0.8, 2.0, 1.2, 1.0]
    for k, d in enumerate(lines_t):
        tt = np.arange(int(d * SR)) / SR
        seg = (0.3 * np.sin(2 * np.pi * (200 + 40 * k) * tt)).astype(np.float32)
        if k == 3:
            seg[int(0.9 * SR): int(1.1 * SR)] = 0
        parts += [seg, np.zeros(int(0.9 * SR), np.float32)]
    dx = np.concatenate([np.zeros(SR // 2, np.float32)] + parts)
    dx = dx + 0.002 * rngd.standard_normal(len(dx)).astype(np.float32)
    sg = split_speech(dx, 0.5)
    assert len(sg) == 6, sg
    assert abs(sg[0][0] - 0.35) < 0.1 and abs((sg[0][1] - sg[0][0]) - 1.3) < 0.15, sg[0]
    with tempfile.TemporaryDirectory() as td:
        set_data_dir(td)
        write_wav(Path(td) / "d.wav", dx)
        (Path(td) / "sc.txt").write_text("# c\n" + "".join(f"s{1 + k % 2}: 문장 {k}\n" for k in range(6)), encoding="utf-8")
        cmd_segment(argparse.Namespace(data_dir=td, audio=str(Path(td) / "d.wav"), script=str(Path(td) / "sc.txt"),
                                       dist="room", min_silence=None, min_speech=0.25, pad=0.15, overwrite=False, whole=False))
        assert len(load_refs()) == 6 and (WAVS / "004_s2-room.wav").exists()
        cmd_segment(argparse.Namespace(data_dir=td + "/w", audio=str(Path(td) / "d.wav"), script=str(Path(td) / "sc.txt"),
                                       dist="room", min_silence=None, min_speech=0.25, pad=0.15, overwrite=False, whole=True))
        assert list(load_refs()) == ["001_all-room.wav"] and "문장 5" in load_refs()["001_all-room.wav"]
        (Path(td) / "sc7.txt").write_text("".join(f"s1: 문장 {k}\n" for k in range(7)), encoding="utf-8")
        try:
            cmd_segment(argparse.Namespace(data_dir=td + "/x", audio=str(Path(td) / "d.wav"), script=str(Path(td) / "sc7.txt"),
                                           dist="room", min_silence=None, min_speech=0.25, pad=0.15, overwrite=False, whole=False))
            raise AssertionError("줄 수 불일치를 잡아야 함")
        except SystemExit:
            pass
    with tempfile.TemporaryDirectory() as td:
        set_data_dir(td)
        WAVS.mkdir()
        refs = {}
        for i, (t, d) in enumerate([("내일 과제 제출입니다", "s1-1m"), ("시험은 금요일입니다", "s2-3m"),
                                    ("직업능력개발원 안내", "s1-1m")], 1):
            f = f"{i:03d}_{d}.wav"
            write_wav(WAVS / f, np.zeros(SR, dtype=np.float32))
            refs[f] = t
        REF.write_text("".join(f"{k}\t{v}\n" for k, v in refs.items()), encoding="utf-8")
        rows = run_eval([Dummy("dummy:0"), Dummy("dummy:2", noise=2)], load_refs(),
                        Path(td) / "r.csv")
        print(summarize(rows))
        assert statistics.mean(r["cer"] for r in rows if r["backend"] == "dummy:0") == 0
        a = argparse.Namespace(data_dir=td, snr=[10, 5], noise_file=None, pink=True, tag="snr", seed=0)
        cmd_mix(a)
        refs2 = load_refs()
        assert len(refs2) == 9 and "001_s1-1m-snr10.wav" in refs2
        cmd_mix(a)                                   # 재실행해도 합성본을 다시 합성하지 않음
        assert len(load_refs()) == 9
        rows2 = run_eval([Dummy("dummy:0")], refs2, Path(td) / "r2.csv")
        print(summarize(rows2, "condition") + extra_tables(rows2, "condition"))
        assert statistics.mean(r["cer"] for r in rows if r["backend"] == "dummy:2") > 0
    print("selftest 통과")


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    dd = argparse.ArgumentParser(add_help=False)
    dd.add_argument("--data-dir", default="data", help="평가 데이터 폴더 (기본 data, 어려운 세트는 data_hard)")
    GB = ["label", "speaker", "distance", "condition"]

    r = sub.add_parser("record", parents=[dd])
    r.add_argument("--sentences", default="sentences_ko.txt")
    r.add_argument("--dist", required=True, help="거리 라벨 (예: 1m, 2m, noise)")
    r.add_argument("--speaker", default="", help="화자 라벨 (예: s1). 파일명 라벨이 s1-1m 형태가 됨")
    r.add_argument("--device-index", type=int, default=None, help="sounddevice 입력 장치 번호")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--min-peak", type=float, default=0.15, help="이보다 작으면 재녹음 권유 (원본 기준)")
    r.add_argument("--gain-db", type=float, default=0.0,
                   help="저장 시 디지털 게인(dB). 모든 문장에 동일하게 적용. 원본은 data/wavs_raw 에 보관")
    r.set_defaults(fn=cmd_record)

    lv = sub.add_parser("level", help="마이크 입력 레벨 확인")
    lv.add_argument("--seconds", type=float, default=3.0)
    lv.add_argument("--device-index", type=int, default=None)
    lv.add_argument("--gain-db", type=float, default=0.0, help="이 게인을 적용했을 때의 레벨 미리보기")
    lv.set_defaults(fn=cmd_level)

    e = sub.add_parser("eval", parents=[dd])
    e.add_argument("--backends", nargs="+", required=True)
    e.add_argument("--sherpa-dir")
    e.add_argument("--sherpa-provider", default="cpu", choices=["cpu", "cuda"])
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--device", default="cuda", help="faster-whisper 장치 (cuda/cpu)")
    e.add_argument("--compute-type", default="float16", help="float16 / int8_float16 / int8")
    e.add_argument("--out", default="results.csv")
    e.add_argument("--group-by", default="label", choices=GB, help="열로 나눌 기준")
    e.set_defaults(fn=cmd_eval)

    rs = sub.add_parser("rescore", help="기존 결과 CSV를 현재 정규화 규칙으로 재채점")
    rs.add_argument("csv", nargs="+")
    rs.add_argument("--out", default="results_rescored.csv")
    rs.add_argument("--group-by", default="label", choices=GB)
    rs.set_defaults(fn=cmd_rescore)

    nr = sub.add_parser("noise-rec", parents=[dd], help="교실 소리(소음 원본) 녹음")
    nr.add_argument("--seconds", type=float, default=60.0)
    nr.add_argument("--name", default="classroom")
    nr.add_argument("--device-index", type=int, default=None)
    nr.add_argument("--gain-db", type=float, default=0.0, help="문장 녹음 때와 같은 값")
    nr.set_defaults(fn=cmd_noise_rec)

    mx = sub.add_parser("mix", parents=[dd], help="깨끗한 녹음에 소음을 SNR 기준으로 합성")
    mx.add_argument("--snr", type=float, nargs="+", default=[20, 10, 5])
    mx.add_argument("--noise-file", default=None, help="소음 wav(16kHz). 생략하면 <data-dir>/noise/classroom.wav")
    mx.add_argument("--pink", action="store_true", help="소음 파일 대신 핑크 노이즈 사용")
    mx.add_argument("--tag", default="snr", help="조건 라벨 접두어 (기본 snr -> snr10)")
    mx.add_argument("--seed", type=int, default=0)
    mx.set_defaults(fn=cmd_mix)

    rl = sub.add_parser("record-long", help="대화처럼 길게 이어서 녹음 (대본 낭독)")
    rl.add_argument("--out", default="dialogue.wav")
    rl.add_argument("--device-index", type=int, default=None)
    rl.add_argument("--gain-db", type=float, default=0.0, help="문장 녹음 때와 같은 값")
    rl.set_defaults(fn=cmd_record_long)

    sg = sub.add_parser("segment", parents=[dd], help="긴 녹음을 대본 줄 단위로 잘라 평가용 폴더 생성")
    sg.add_argument("--audio", required=True, help="긴 녹음 wav")
    sg.add_argument("--script", default="dialogue_ko.txt")
    sg.add_argument("--dist", default="room", help="거리 라벨 (파일명 s1-room 처럼 붙음)")
    sg.add_argument("--min-silence", type=float, default=None, help="생략하면 대본 줄 수와 맞는 값을 자동으로 찾음")
    sg.add_argument("--min-speech", type=float, default=0.25)
    sg.add_argument("--pad", type=float, default=0.15)
    sg.add_argument("--overwrite", action="store_true")
    sg.add_argument("--whole", action="store_true", help="분할하지 않고 녹음 전체를 한 파일(정답=대본 전체)로 만든다")
    sg.set_defaults(fn=cmd_segment)

    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
