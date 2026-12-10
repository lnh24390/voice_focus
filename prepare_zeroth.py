#!/usr/bin/env python3
"""Zeroth-Korean(kresnik/zeroth_korean) 준비: 내려받기 -> FLAC 저장 -> train/dev/test 매니페스트.

사용 예 (stt 폴더에서 실행)
  python prepare_zeroth.py --root data                 # 전체 (약 10GB 디스크 필요)
  python prepare_zeroth.py --root data --max-utts 2000 # 동작 확인용 소량(전체의 약 9%)
  python prepare_zeroth.py --root data --digits        # 학습 텍스트의 한글 수량 표현을 아라비아 숫자로

만들어지는 것
  data/raw/zeroth/{train,test}/<발화ID>.flac
  data/manifests/{train,dev,test_zeroth}.tsv   열: path, text, speaker, source, split, duration
  data/manifests/zeroth_report.json            규모·분리 결과·텍스트 형식 통계

분리 규칙 (Day 1 문서)
  - 공식 test(10명)는 test_zeroth.tsv 로만 두고, 최종 회귀 점검 때만 쓴다.
  - dev 는 공식 train 에서 화자 N명을 통째로 빼서 만든다(화자 분리).
  - dev 에 들어간 문장과 같은 문장(정규화 기준)은 train 에서도 제거한다(문장 분리).
    같은 문장을 여러 화자가 읽기 때문에 이 단계가 없으면 dev 점수가 부풀려진다.
  - 고정 평가셋(data/wavs, ref.tsv)은 이 스크립트와 무관하며 학습에 쓰지 않는다.
"""
import argparse
import io
import json
import os
import random
import re
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "kresnik/zeroth_korean"
API_URL = "https://datasets-server.huggingface.co/parquet?dataset={}"
SR = 16000
UA = {"User-Agent": "stt-prep/1.0"}
_PUNCT = re.compile(r"[^\w가-힣]", re.UNICODE)


# ----------------------------------------------------------------- 텍스트
def norm_key(text):
    """문장 동일성 판단용 정규화: NFKC, 소문자, 공백·구두점 제거."""
    t = unicodedata.normalize("NFKC", text).lower()
    return _PUNCT.sub("", t).replace("_", "")


def clean_text(text):
    return re.sub(r"\s+", " ", (text or "").replace("\t", " ")).strip()


def load_to_digits():
    """compare_stt.py 의 수량 표현 변환기를 가져온다(없으면 None)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from compare_stt import to_digits
        return to_digits
    except Exception:  # noqa: BLE001
        return None


def text_stats(rows, to_digits):
    c = Counter()
    for r in rows:
        t = r["text"]
        c["n"] += 1
        if re.search(r"\d", t):
            c["has_digit"] += 1
        if re.search(r"[A-Za-z]", t):
            c["has_latin"] += 1
        if re.search(r"[.?!]$", t):
            c["ends_with_punct"] += 1
        if "," in t:
            c["has_comma"] += 1
        if to_digits is not None and to_digits(t) != t:
            c["has_hangul_numeral_phrase"] += 1
    return dict(c)


# ----------------------------------------------------------------- 내려받기
def list_parquet(dataset):
    """datasets-server 에서 자동 변환된 parquet 파일 목록을 얻는다."""
    req = urllib.request.Request(API_URL.format(dataset), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        info = json.load(r)
    out = defaultdict(list)
    for f in info.get("parquet_files", []):
        if f.get("config", "default") == "default":
            out[f["split"]].append(f)
    for s in out:
        out[s].sort(key=lambda f: f.get("filename", ""))
    return out


def download(url, dest, size=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as fp:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_report = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fp.write(chunk)
            done += len(chunk)
            if done >= next_report:
                print(f"\r  {dest.parent.name}/{dest.name}: {done / 2**20:.0f}/{total / 2**20:.0f} MB",
                      end="", flush=True)
                next_report = done + 50 * 2**20
    part.replace(dest)
    print()


def fetch_parquet(raw_dir):
    print(f"{DATASET} parquet 목록을 조회합니다...")
    listing = list_parquet(DATASET)
    if not listing:
        sys.exit("parquet 목록을 받지 못했습니다. --parquet-dir 로 직접 내려받은 폴더를 지정하세요 "
                 "(안내: 스크립트 상단 설명 참고).")
    files = {}
    for split, fs in listing.items():
        files[split] = []
        for f in fs:
            dest = raw_dir / "parquet" / split / f["filename"]
            print(f"[{split}] {f['filename']}  ({f.get('size', 0) / 2**20:.0f} MB)")
            download(f["url"], dest, f.get("size"))
            files[split].append(dest)
    return files


def find_local(parquet_dir):
    """이미 내려받은 parquet 폴더에서 split 별 파일을 찾는다(경로나 파일명에 train/test 포함)."""
    files = defaultdict(list)
    for p in sorted(Path(parquet_dir).rglob("*.parquet")):
        parts = [x.lower() for x in p.parts] + [p.name.lower()]
        if any(x == "train" or x.startswith("train") for x in parts):
            files["train"].append(p)
        elif any(x == "test" or x.startswith("test") for x in parts):
            files["test"].append(p)
    return files


# ----------------------------------------------------------------- 오디오·행 처리
def save_audio(audio, dest):
    """audio: {'bytes':..., 'path':...}. 16kHz mono FLAC 로 저장하고 길이(초)를 돌려준다."""
    import soundfile as sf
    if dest.exists():
        return float(sf.info(str(dest)).duration)
    data = (audio or {}).get("bytes")
    if data is None:
        src = (audio or {}).get("path")
        if not src or not Path(src).exists():
            raise ValueError("오디오 바이트가 없고 경로도 없습니다.")
        x, sr = sf.read(src, dtype="float32", always_2d=False)
    else:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
    tmp = dest.with_name(dest.name + ".part")
    sf.write(str(tmp), x, SR, format="FLAC", subtype="PCM_16")
    tmp.replace(dest)
    return len(x) / SR


def process_split(split, parquet_files, out_dir, max_utts, digits_fn):
    import pyarrow.parquet as pq
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, n, idx = [], 0, 0
    # 소량 모드: 파일이 화자 순서로 정렬돼 있어도 여러 화자가 섞이도록 일정 간격으로 뽑는다
    total = sum(pq.ParquetFile(str(p)).metadata.num_rows for p in parquet_files)
    stride = max(1, total // max_utts) if max_utts else 1
    for pf_path in parquet_files:
        pf = pq.ParquetFile(str(pf_path))
        for batch in pf.iter_batches(batch_size=32):
            for r in batch.to_pylist():
                idx += 1
                if stride > 1 and (idx - 1) % stride:
                    continue
                if max_utts and n >= max_utts:
                    return rows
                audio = r.get("audio") or {}
                uid = r.get("id") or Path(audio.get("path") or r.get("path") or f"{split}_{n}").stem
                spk = r.get("speaker_id")
                spk = str(spk) if spk is not None else str(uid).split("_")[0]
                text = clean_text(r.get("text"))
                if digits_fn is not None:
                    text = digits_fn(text)
                if not text:
                    continue
                dest = out_dir / f"{uid}.flac"
                dur = save_audio(audio, dest)
                rows.append(dict(id=uid, path=dest, text=text, speaker=spk, duration=dur))
                n += 1
                if n % 500 == 0:
                    print(f"\r  [{split}] {n}개 처리", end="", flush=True)
    print()
    return rows


# ----------------------------------------------------------------- 분리
def make_splits(train_rows, dev_speakers, dev_max_utts, seed):
    """화자 분리 + 문장 분리. (train, dev, info) 를 돌려준다."""
    rng = random.Random(seed)
    by_spk = defaultdict(list)
    for r in train_rows:
        by_spk[r["speaker"]].append(r)
    speakers = sorted(by_spk)
    if dev_speakers >= len(speakers):
        raise ValueError("dev 화자 수가 전체 화자 수 이상입니다.")
    dev_spk = sorted(rng.sample(speakers, dev_speakers))

    pool = [r for s in dev_spk for r in by_spk[s]]
    rng.shuffle(pool)
    seen, dev = set(), []
    for r in pool:                       # dev 안에서도 같은 문장은 한 번만
        k = norm_key(r["text"])
        if k in seen:
            continue
        seen.add(k)
        dev.append(r)
        if len(dev) >= dev_max_utts:
            break
    dev_keys = {norm_key(r["text"]) for r in dev}

    train, removed_sentence = [], 0
    for s in speakers:
        if s in dev_spk:                 # dev 화자의 발화는 train 에서 전부 제외
            continue
        for r in by_spk[s]:
            if norm_key(r["text"]) in dev_keys:
                removed_sentence += 1
                continue
            train.append(r)
    info = dict(dev_speakers=dev_spk, removed_speaker_utts=sum(len(by_spk[s]) for s in dev_spk),
                removed_by_sentence=removed_sentence, dev_sentences=len(dev_keys))
    return train, dev, info


def write_manifest(path, rows, source, split, base_dir):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fp:
        fp.write("path\ttext\tspeaker\tsource\tsplit\tduration\n")
        for r in rows:
            rel = os.path.relpath(r["path"], start=base_dir).replace("\\", "/")
            fp.write(f"{rel}\t{r['text']}\t{r['speaker']}\t{source}\t{split}\t{r['duration']:.2f}\n")


def hours(rows):
    return sum(r["duration"] for r in rows) / 3600


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data", help="데이터 루트 (raw/, manifests/ 가 생김)")
    ap.add_argument("--base-dir", default=".", help="매니페스트 경로의 기준 폴더 (보통 stt 폴더)")
    ap.add_argument("--parquet-dir", help="이미 내려받은 parquet 폴더(지정하면 내려받기 생략)")
    ap.add_argument("--dev-speakers", type=int, default=3)
    ap.add_argument("--dev-max-utts", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-utts", type=int, default=0,
                    help="split 별 처리 상한(동작 확인용, 0=전체). 여러 화자가 섞이도록 일정 간격으로 뽑음")
    ap.add_argument("--digits", action="store_true",
                    help="학습 텍스트의 한글 수량 표현을 아라비아 숫자로 바꿈 (compare_stt.to_digits 사용)")
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    raw = root / "raw" / "zeroth"
    to_digits = load_to_digits()
    if a.digits and to_digits is None:
        sys.exit("--digits 는 같은 폴더의 compare_stt.py 가 필요합니다.")

    files = find_local(a.parquet_dir) if a.parquet_dir else fetch_parquet(raw)
    if not files.get("train"):
        sys.exit("train parquet 파일을 찾지 못했습니다.")
    if a.download_only:
        print("내려받기 완료.")
        return

    train_all = process_split("train", files["train"], raw / "train", a.max_utts, to_digits if a.digits else None)
    test_rows = process_split("test", files.get("test", []), raw / "test", a.max_utts,
                              to_digits if a.digits else None) if files.get("test") else []
    if len(train_all) == 0:
        sys.exit("처리된 train 발화가 없습니다.")

    dev_spk = min(a.dev_speakers, max(1, len({r["speaker"] for r in train_all}) - 1))
    train, dev, info = make_splits(train_all, dev_spk, a.dev_max_utts, a.seed)

    man = root / "manifests"
    write_manifest(man / "train.tsv", train, "zeroth", "train", a.base_dir)
    write_manifest(man / "dev.tsv", dev, "zeroth", "dev", a.base_dir)
    write_manifest(man / "test_zeroth.tsv", test_rows, "zeroth", "test", a.base_dir)

    train_keys = {norm_key(r["text"]) for r in train}
    test_overlap = sum(1 for r in test_rows if norm_key(r["text"]) in train_keys)
    report = dict(
        source=DATASET, digits_applied=bool(a.digits), seed=a.seed,
        counts=dict(train=len(train), dev=len(dev), test_zeroth=len(test_rows)),
        hours=dict(train=round(hours(train), 2), dev=round(hours(dev), 2), test_zeroth=round(hours(test_rows), 2)),
        speakers=dict(train=len({r["speaker"] for r in train}), dev=info["dev_speakers"],
                      test_zeroth=len({r["speaker"] for r in test_rows})),
        split_info=info, test_sentences_also_in_train=test_overlap,
        text_stats_train=text_stats(train_all, to_digits),
    )
    (man / "zeroth_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 결과 ===")
    print(f"train {len(train)}개 ({hours(train):.1f}h) / dev {len(dev)}개 ({hours(dev):.2f}h) / "
          f"test_zeroth {len(test_rows)}개 ({hours(test_rows):.2f}h)")
    print(f"dev 화자 {info['dev_speakers']} 의 발화 {info['removed_speaker_utts']}개를 train 에서 제외, "
          f"dev 와 같은 문장 {info['removed_by_sentence']}개도 train 에서 제외")
    print(f"공식 test 문장 중 train 에도 있는 것: {test_overlap}/{len(test_rows)} (참고용, 제거하지 않음)")
    st = report["text_stats_train"]
    n = max(1, st.get("n", 1))
    print(f"텍스트 형식: 숫자 포함 {st.get('has_digit', 0) / n:.1%}, 문장 끝 구두점 {st.get('ends_with_punct', 0) / n:.1%}, "
          f"한글 수량 표현(시·명·번째 등) 포함 {st.get('has_hangul_numeral_phrase', 0) / n:.1%}")
    print(f"자세한 내용: {man / 'zeroth_report.json'}")


if __name__ == "__main__":
    main()
