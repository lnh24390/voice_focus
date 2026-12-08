#!/usr/bin/env python3
"""Whisper 파인튜닝 (순수 PyTorch 루프, Trainer 미사용).

두 가지 방식
  --method full   모델 전체 학습 (base 권장)
  --method lora   LoRA 어댑터만 학습 (small 권장), 끝나면 병합본(merged)도 저장

예시 (stt 폴더에서)
  # 0) 학습 전 기준 점수: 사전학습 모델을 dev·고정 평가셋에서 채점
  python finetune_whisper.py --model openai/whisper-base --eval-only --fixed-eval data
  # 1) 동작 확인(약 몇 분): 소량 데이터로 30스텝
  python finetune_whisper.py --model openai/whisper-base --method full --smoke --out runs/smoke_base
  python finetune_whisper.py --model openai/whisper-small --method lora --smoke --out runs/smoke_small
  # 2) 본 학습 예
  python finetune_whisper.py --model openai/whisper-small --method lora --epochs 2 --out runs/small_lora_1

결과(--out 폴더): train_log.csv, summary.json(최대 VRAM·속도·CER), best/ 또는 best_adapter/, merged/
고정 평가셋(data/wavs + ref.tsv)은 채점에만 쓰고 학습에는 쓰지 않는다.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

SR = 16000

# ----------------------------------------------------------------- CER (compare_stt 와 같은 규칙)
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compare_stt import edit_distance, normalize  # 숫자 표기 통일 포함
except Exception:  # noqa: BLE001
    _P = re.compile(r"[^\w가-힣]", re.UNICODE)

    def normalize(text, digits=True):  # noqa: ARG001
        return _P.sub("", unicodedata.normalize("NFKC", text).lower()).replace("_", "")

    def edit_distance(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def corpus_cer(refs, hyps):
    """문자 수 가중 CER (발화별 평균이 아니라 전체 편집거리 합 / 전체 정답 길이)."""
    err = tot = 0
    for r, h in zip(refs, hyps):
        rn, hn = normalize(r), normalize(h)
        err += edit_distance(rn, hn)
        tot += len(rn)
    return err / max(1, tot)


# ----------------------------------------------------------------- 데이터
def load_audio(path):
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def read_manifest(path, base_dir, max_n=0, seed=0, max_dur=29.5):
    items = []
    with open(path, encoding="utf-8", newline="") as fp:
        header = fp.readline().rstrip("\n").split("\t")
        for line in fp:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < len(header):
                continue
            row = dict(zip(header, cols))
            dur = float(row.get("duration") or 0)
            if dur and dur > max_dur:
                continue
            items.append(dict(path=str(Path(base_dir) / row["path"]), text=row["text"],
                              speaker=row.get("speaker", ""), tag=row.get("split", "")))
    if max_n and len(items) > max_n:
        random.Random(seed).shuffle(items)
        items = items[:max_n]
    return items


def _split_label(label):
    """'s1-3m-snr10' -> ('s1','3m','snr10'), '1m' -> ('-','1m','')  (compare_stt.parse_label 과 같은 규칙)"""
    parts = label.split("-")
    spk = "-"
    if re.fullmatch(r"s\d+", parts[0]) and len(parts) > 1:
        spk, parts = parts[0], parts[1:]
    return spk, parts[0], "-".join(parts[1:])


def read_fixed_eval(data_dir, include_mixed=False):
    """compare_stt 로 녹음한 평가셋(<dir>/wavs + <dir>/ref.tsv).
    tag = 거리 라벨(1m, 3m ...). 소음 합성본('-snr10' 등 조건이 붙은 파일)은 기본으로 제외하고,
    include_mixed=True 이면 포함하되 tag 를 조건(clean, snr20 ...)으로 한다."""
    d = Path(data_dir)
    items = []
    ref = d / "ref.tsv"
    if not ref.exists():
        return items
    for line in ref.read_text(encoding="utf-8").splitlines():
        f, _, text = line.partition("\t")
        p = d / "wavs" / f
        if not (f and p.exists()):
            continue
        m = re.match(r"\d+_(.+)\.wav$", f)
        spk, dist, cond = _split_label(m.group(1)) if m else ("-", "", "")
        if cond and not include_mixed:
            continue
        tag = (cond or "clean") if include_mixed else dist
        items.append(dict(path=str(p), text=text, speaker="fixed", tag=tag))
    return sorted(items, key=lambda x: x["path"])


class Augment:
    """게인 변화 + (선택) 배경 소음 섞기. 소음 파일은 --noise-dir 의 wav/flac."""

    def __init__(self, noise_files=None, noise_prob=0.3, snr_db=(5.0, 20.0), gain_db=(-6.0, 6.0)):
        self.noise_files = list(noise_files or [])
        self.noise_prob, self.snr_db, self.gain_db = noise_prob, snr_db, gain_db

    def __call__(self, x):
        x = x * (10 ** (random.uniform(*self.gain_db) / 20))
        if self.noise_files and random.random() < self.noise_prob:
            n = load_audio(random.choice(self.noise_files))
            if len(n) < len(x):
                n = np.tile(n, int(math.ceil(len(x) / max(1, len(n)))))
            start = random.randint(0, len(n) - len(x))
            n = n[start:start + len(x)]
            rms_x = float(np.sqrt(np.mean(x ** 2)) + 1e-8)
            rms_n = float(np.sqrt(np.mean(n ** 2)) + 1e-8)
            snr = random.uniform(*self.snr_db)
            x = x + n * (rms_x / (rms_n * 10 ** (snr / 20)))
        return np.clip(x, -1.0, 1.0).astype(np.float32)


class SpeechDataset:
    """DataLoader 용 map-style 데이터셋 (torch 상속 없이 __len__/__getitem__ 만 구현)."""

    def __init__(self, items, feature_extractor, tokenizer, augment=None, with_labels=True):
        self.items, self.fe, self.tok = items, feature_extractor, tokenizer
        self.augment, self.with_labels = augment, with_labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = load_audio(it["path"])
        if self.augment is not None:
            x = self.augment(x)
        feats = self.fe(x, sampling_rate=SR, return_tensors="np").input_features[0]
        out = {"input_features": feats}
        if self.with_labels:
            out["labels"] = self.tok(it["text"]).input_ids[:448]
        return out


class Collate:
    """DataLoader 작업자 프로세스(Windows spawn)에서 피클 가능하도록 모듈 수준 클래스로 둔다."""

    def __init__(self, decoder_start_token_id):
        self.dst = decoder_start_token_id

    def __call__(self, batch):
        import torch
        feats = torch.from_numpy(np.stack([b["input_features"] for b in batch]))
        out = {"input_features": feats}
        if "labels" in batch[0]:
            labels = [b["labels"] for b in batch]
            lab = torch.full((len(labels), max(len(l) for l in labels)), -100, dtype=torch.long)
            for i, l in enumerate(labels):
                lab[i, :len(l)] = torch.tensor(l, dtype=torch.long)
            # 모델이 labels 를 오른쪽으로 밀어 시작 토큰을 다시 붙이므로, 이미 있는 시작 토큰은 뗀다
            if bool((lab[:, 0] == self.dst).all()):
                lab = lab[:, 1:]
            out["labels"] = lab
        return out


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


# ----------------------------------------------------------------- 평가
def evaluate(model, tokenizer, fe, items, device, amp_dtype, batch_size, num_workers, collate_eval, max_new_tokens=225):
    import torch
    from torch.utils.data import DataLoader
    ds = SpeechDataset(items, fe, tokenizer, augment=None, with_labels=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_eval)
    model.eval()
    hyps = []
    with torch.no_grad():
        for batch in dl:
            feats = batch["input_features"].to(device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=(amp_dtype is not None and device == "cuda")):
                gen = model.generate(input_features=feats, language="ko", task="transcribe",
                                     max_new_tokens=max_new_tokens, num_beams=1)
            hyps += tokenizer.batch_decode(gen, skip_special_tokens=True)
    refs = [it["text"] for it in items]
    res = {"cer": corpus_cer(refs, hyps), "n": len(items)}
    tags = sorted({it["tag"] for it in items if it["tag"]})
    if len(tags) > 1:
        for t in tags:
            idx = [i for i, it in enumerate(items) if it["tag"] == t]
            res[f"cer_{t}"] = corpus_cer([refs[i] for i in idx], [hyps[i] for i in idx])
    res["samples"] = [(refs[i], hyps[i]) for i in range(min(3, len(items)))]
    return res


def fmt(res):
    parts = [f"CER {res['cer'] * 100:.2f}% (n={res['n']})"]
    parts += [f"{k[4:]}: {v * 100:.2f}%" for k, v in res.items() if k.startswith("cer_")]
    return "  ".join(parts)


# ----------------------------------------------------------------- 메인
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/whisper-base")
    p.add_argument("--method", choices=["full", "lora"], default="full")
    p.add_argument("--base-dir", default=".")
    p.add_argument("--train", default="data/manifests/train.tsv")
    p.add_argument("--dev", default="data/manifests/dev.tsv")
    p.add_argument("--fixed-eval", metavar="DATA_DIR", help="고정 평가셋 폴더(data). 지정하면 학습 전·후에 채점")
    p.add_argument("--hard-eval", metavar="DATA_DIR", help="어려운 평가셋 폴더(data_hard). 지정하면 학습 전·후에 따로 채점 (학습에 쓰지 않음)")
    p.add_argument("--hard-include-mixed", action="store_true",
                   help="--hard-eval 에서 소음 합성본(-snr)도 포함하고 조건(clean/snr20...)별 CER 을 낸다")
    p.add_argument("--out", default="runs/run1")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="0이면 epochs 로 계산")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0, help="0이면 full=1e-5, lora=1e-3")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing(메모리↓ 속도↓)")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-dev-utts", type=int, default=200)
    p.add_argument("--max-train-utts", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2, help="Windows 에서 문제가 생기면 0")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,out_proj,fc1,fc2")
    p.add_argument("--augment", action="store_true", help="게인 변화(+ --noise-dir 이 있으면 소음 섞기)")
    p.add_argument("--noise-dir", help="배경 소음 wav/flac 폴더")
    p.add_argument("--noise-prob", type=float, default=0.3)
    p.add_argument("--eval-only", action="store_true", help="학습 없이 사전학습 모델만 채점")
    p.add_argument("--smoke", action="store_true", help="동작 확인용 소량 설정으로 덮어씀")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.smoke:
        a.max_train_utts, a.max_steps, a.eval_every = 256, 30, 15
        a.max_dev_utts, a.warmup, a.log_every = 32, 5, 5
    if a.lr == 0.0:
        a.lr = 1e-5 if a.method == "full" else 1e-3
    return a


def main():
    a = parse_args()
    import torch
    from torch.utils.data import DataLoader
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    import transformers
    transformers.logging.set_verbosity_error()   # generate() 경고(max_length 등)가 평가 배치마다 반복 출력되는 것을 숨김

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
        print(f"GPU: {torch.cuda.get_device_name(0)}  VRAM {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    else:
        print("[경고] GPU 를 쓰지 않습니다. 학습이 매우 느립니다.")

    prec = a.precision
    if prec == "auto":
        prec = "bf16" if (device == "cuda" and torch.cuda.is_bf16_supported()) else ("fp16" if device == "cuda" else "fp32")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[prec]
    print(f"정밀도: {prec}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(a.model)
    tokenizer, fe = processor.tokenizer, processor.feature_extractor
    tokenizer.set_prefix_tokens(language="korean", task="transcribe")

    model = WhisperForConditionalGeneration.from_pretrained(a.model)
    model.generation_config.language = "ko"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if a.grad_ckpt and not a.eval_only:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    dst = model.config.decoder_start_token_id
    collate_train = collate_eval = Collate(dst)

    if a.method == "lora" and not a.eval_only:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                         target_modules=[t.strip() for t in a.lora_targets.split(",") if t.strip()])
        if a.grad_ckpt:
            model.enable_input_require_grads()
        model = get_peft_model(model, cfg)
    model.to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"파라미터 {n_total / 1e6:.1f}M 중 학습 대상 {n_train / 1e6:.2f}M ({a.method})")

    dev_items = read_manifest(Path(a.base_dir) / a.dev, a.base_dir, a.max_dev_utts, a.seed) if Path(a.base_dir, a.dev).exists() else []
    fixed_items = read_fixed_eval(Path(a.base_dir) / a.fixed_eval) if a.fixed_eval else []
    hard_items = read_fixed_eval(Path(a.base_dir) / a.hard_eval, a.hard_include_mixed) if a.hard_eval else []
    if a.hard_eval and not hard_items:
        sys.exit(f"--hard-eval {a.hard_eval}: 평가 파일이 없습니다 (ref.tsv, wavs 확인)")
    print(f"dev {len(dev_items)}개, 고정 평가셋 {len(fixed_items)}개, 어려운 평가셋 {len(hard_items)}개")

    def run_eval(m, label):
        res = {}
        for name, items in (("dev", dev_items), ("fixed", fixed_items), ("hard", hard_items)):
            if items:
                r = evaluate(m, tokenizer, fe, items, device, amp_dtype, a.eval_batch_size, a.num_workers, collate_eval)
                print(f"[{label}] {name}: {fmt(r)}")
                res[name] = {k: v for k, v in r.items() if k != "samples"}
                for ref, hyp in r["samples"][:2]:
                    print(f"    정답: {ref}\n    인식: {hyp}")
        return res

    summary = dict(model=a.model, method=a.method, precision=prec, params_total_m=round(n_total / 1e6, 1),
                   params_trainable_m=round(n_train / 1e6, 2), batch_size=a.batch_size, grad_accum=a.grad_accum,
                   lr=a.lr, grad_ckpt=a.grad_ckpt)
    summary["before"] = run_eval(model, "학습 전")
    if a.eval_only:
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    # ---------------- 학습 데이터
    train_items = read_manifest(Path(a.base_dir) / a.train, a.base_dir, a.max_train_utts, a.seed)
    if not train_items:
        sys.exit("학습 데이터가 없습니다. prepare_zeroth.py 를 먼저 실행하세요.")
    noise_files = []
    if a.noise_dir:
        noise_files = [str(p) for p in Path(a.noise_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac")]
        print(f"소음 파일 {len(noise_files)}개")
    aug = Augment(noise_files, a.noise_prob) if (a.augment or noise_files) else None
    ds = SpeechDataset(train_items, fe, tokenizer, augment=aug)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.num_workers,
                    collate_fn=collate_train, pin_memory=(device == "cuda"),
                    persistent_workers=a.num_workers > 0)
    steps_per_epoch = max(1, len(dl) // a.grad_accum)
    total_steps = a.max_steps if a.max_steps > 0 else int(math.ceil(a.epochs * steps_per_epoch))
    print(f"학습 {len(train_items)}개, 에폭당 {steps_per_epoch}스텝, 총 {total_steps}스텝 "
          f"(유효 배치 {a.batch_size * a.grad_accum})")

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, fused=(device == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, total_steps))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))
    except Exception:  # noqa: BLE001
        scaler = torch.cuda.amp.GradScaler(enabled=(prec == "fp16"))

    log_path = out / "train_log.csv"
    best_cer, best_step, history = 1e9, 0, []
    best_dir = out / ("best_adapter" if a.method == "lora" else "best")

    def save_best():
        model.save_pretrained(str(best_dir))
        processor.save_pretrained(str(best_dir))

    def vram():
        return torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()   # 학습 구간의 최대 VRAM 만 기록(학습 전 채점 제외)
    feats = labels = loss = batch = None
    t_start = time.time()
    with open(log_path, "w", newline="", encoding="utf-8") as lf:
        lw = csv.writer(lf)
        lw.writerow(["step", "loss", "lr", "vram_peak_gb", "samples_per_s", "elapsed_s"])
        step, micro, run_loss, run_n, t_win, samples_win = 0, 0, 0.0, 0, time.time(), 0
        model.train()
        done = False
        while not done:
            for batch in dl:
                feats = batch["input_features"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.autocast(device_type=device, dtype=amp_dtype, enabled=(amp_dtype is not None and device == "cuda")):
                    loss = model(input_features=feats, labels=labels).loss / a.grad_accum
                scaler.scale(loss).backward()
                run_loss += loss.item() * a.grad_accum
                run_n += 1
                samples_win += feats.shape[0]
                micro += 1
                if micro % a.grad_accum:
                    continue
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % a.log_every == 0 or step == total_steps:
                    now = time.time()
                    sps = samples_win / max(1e-6, now - t_win)
                    lw.writerow([step, f"{run_loss / run_n:.4f}", f"{sched.get_last_lr()[0]:.2e}",
                                 f"{vram():.2f}", f"{sps:.1f}", f"{now - t_start:.0f}"])
                    lf.flush()
                    print(f"step {step}/{total_steps}  loss {run_loss / run_n:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                          f"VRAM최대 {vram():.2f}GB  {sps:.1f} samples/s")
                    run_loss, run_n, t_win, samples_win = 0.0, 0, now, 0
                if dev_items and (step % a.eval_every == 0 or step == total_steps):
                    r = evaluate(model, tokenizer, fe, dev_items, device, amp_dtype, a.eval_batch_size,
                                 a.num_workers, collate_eval)
                    print(f"  [dev @ step {step}] {fmt(r)}")
                    history.append(dict(step=step, dev_cer=r["cer"]))
                    if r["cer"] < best_cer:
                        best_cer, best_step = r["cer"], step
                        save_best()
                        print(f"  -> 최고 기록 갱신, 저장: {best_dir}")
                    model.train()
                if step >= total_steps:
                    done = True
                    break
    train_time = time.time() - t_start
    if best_step == 0:
        save_best()
    summary.update(steps=step, train_time_s=round(train_time), vram_peak_gb=round(vram(), 2),
                   dev_cer_history=history, best_dev_cer=(None if best_step == 0 else best_cer), best_step=best_step)
    if device == "cuda":
        summary["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)

    # ---------------- 저장본으로 최종 채점 (LoRA 는 병합본을 만들어 확인)
    feats = labels = loss = batch = None
    del model, opt, sched, params, dl, ds
    import gc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    if a.method == "lora":
        from peft import PeftModel
        base = WhisperForConditionalGeneration.from_pretrained(a.model)
        final = PeftModel.from_pretrained(base, str(best_dir)).merge_and_unload()
        merged_dir = out / "merged"
        final.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        print(f"병합본 저장: {merged_dir}  (CTranslate2 변환에 사용)")
    else:
        final = WhisperForConditionalGeneration.from_pretrained(str(best_dir))
    final.generation_config.language, final.generation_config.task = "ko", "transcribe"
    final.generation_config.forced_decoder_ids = None
    final.to(device)
    summary["after"] = run_eval(final, "학습 후(저장본)")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n요약: {out / 'summary.json'}")
    print(f"학습 최대 VRAM {summary['vram_peak_gb']} GB / 학습 시간 {summary['train_time_s']} 초")


if __name__ == "__main__":
    main()
