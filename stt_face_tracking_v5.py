#!/usr/bin/env python3
"""마이크 음성 인식과 웹캠 얼굴 추적을 같은 세션에서 실행합니다."""

import argparse
import asyncio
import json
import math
import os
import queue
import sys
from collections import Counter, deque
from contextlib import asynccontextmanager, nullcontext
from itertools import groupby
from pathlib import Path
from statistics import median
from threading import Condition
from time import monotonic_ns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOICE_RUNTIME = PROJECT_ROOT / "speechbrain-v2"
TARGET_LIP_FRAMES = 15
# The shared audio sync scorer gives missing evidence a neutral weight of 0.92.
MIN_SPEAKER_SYNC_WEIGHT = 0.94
MIN_SPEAKER_MOTION_CORRELATION = 0.60
MIN_SPEAKER_SYNC_ADVANTAGE = 0.10
MIN_SPEAKER_ACTIVITY_SEPARATION = 0.85
MIN_ACTIVITY_ADVANTAGE = 0.10
MIN_SPEAKER_APERTURE_RANGE = 0.018
LIP_FACE_SCAN_MS = 300


class CudaSFace:
    """Use OpenCV alignment with the same SFace model on the CUDA provider."""

    def __init__(self, recognizer, model_path, cv2):
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDA provider unavailable")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("SFace could not initialize CUDA")
        self.input_name = self.session.get_inputs()[0].name
        self.alignCrop = recognizer.alignCrop
        self.cv2 = cv2

    def feature(self, crop):
        blob = self.cv2.dnn.blobFromImage(crop, 1., (112, 112), swapRB=True)
        return self.session.run(None, {self.input_name: blob})[0]


def accelerate_sface(identity, vision):
    configured = os.getenv("FACE_REID_MODEL_PATH")
    name = vision.SFACE_MODEL_NAME
    candidates = ([Path(configured)] if configured else [
        PROJECT_ROOT / "data" / name,
        PROJECT_ROOT / "docker" / "models" / name,
        Path("/models") / name,
    ])
    model_path = next((path for path in candidates if path.is_file()), None)
    if model_path is None:
        return
    try:
        import numpy as np

        recognizer = CudaSFace(identity.recognizer, model_path, vision.cv2)
        recognizer.feature(np.zeros((112, 112, 3), dtype=np.uint8))
    except Exception as exc:
        vision.logger.warning("SFace CUDA unavailable. Using OpenCV CPU: %s", exc)
        return
    identity.recognizer = recognizer
    vision.logger.info("SFace CUDA acceleration enabled: %s", model_path)


class LipFaceLandmarker:
    """Track a lone face cheaply and periodically check for additional faces."""

    def __init__(self, full, single, logger):
        self.full = full
        self.single = single
        self.logger = logger
        self.track_single = False
        self.next_scan_ms = 0

    def detect_for_video(self, image, timestamp_ms):
        if self.single is not None and self.track_single and timestamp_ms < self.next_scan_ms:
            try:
                result = self.single.detect_for_video(image, timestamp_ms)
                if result.face_landmarks:
                    return result
            except Exception as exc:
                self.logger.warning("Single-face landmark tracking stopped: %s", exc)
                failed = self.single
                self.single = None
                try:
                    failed.close()
                except Exception as close_exc:
                    self.logger.warning("Could not close single-face landmark tracker: %s", close_exc)
        result = self.full.detect_for_video(image, timestamp_ms)
        self.track_single = len(result.face_landmarks) == 1
        self.next_scan_ms = timestamp_ms + LIP_FACE_SCAN_MS
        return result

    def close(self):
        try:
            if self.single is not None:
                self.single.close()
        finally:
            self.full.close()


def create_lip_landmarker(vision, create, *, video):
    full = create(video=video)
    if not video or vision.MAX_FACES == 1:
        return full
    mp = vision.mp
    for delegate in (mp.tasks.BaseOptions.Delegate.GPU, mp.tasks.BaseOptions.Delegate.CPU):
        try:
            single = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(vision.FACE_MODEL_PATH),
                                                      delegate=delegate),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=vision.FACE_DETECTION_CONFIDENCE,
                    min_face_presence_confidence=vision.FACE_PRESENCE_CONFIDENCE,
                ))
        except Exception as exc:
            vision.logger.warning("Single-face landmark tracking unavailable on %s: %s", delegate.name, exc)
        else:
            vision.logger.info("Single-face landmark tracking on %s", delegate.name)
            return LipFaceLandmarker(full, single, vision.logger)
    return full


class FaceEmbeddingTracker:
    """Match every detection against session-local SFace embeddings."""

    def __init__(self, *, identity, similarity, lost_seconds):
        if identity is None:
            raise RuntimeError("SFace 모델이 필요합니다. FACE_REID_MODEL_PATH를 확인하세요.")
        self.identity = identity
        self.similarity = similarity
        self.lost_ms = lost_seconds * 1000
        self.next_id = 1
        self.next_candidate = -1
        self.pending = {}
        self.last_seen = {}
        self.confirmed_boxes = {}
        self.visible = set()
        self.events = {}
        self.track_ids_by_detection = {}

    def update(self, boxes, timestamp_ms, *, frame, identity_points):
        from Vision.face_tracking import box_iou

        self.events = {event: [] for event in ("new", "lost", "recovered", "expired")}
        self.track_ids_by_detection.clear()
        for track_id, seen in list(self.last_seen.items()):
            if timestamp_ms - seen > self.lost_ms:
                del self.last_seen[track_id]
                self.confirmed_boxes.pop(track_id, None)
                self.events["expired"].append(track_id)
        self.pending = {key: sample for key, sample in self.pending.items()
                        if timestamp_ms - sample[1] <= 1000}

        candidates = []
        for index, (box, points) in enumerate(zip(boxes, identity_points)):
            # The shared vision tracker throttles embeddings globally. This tracker
            # requires a fresh embedding for every face before attaching an ID.
            self.identity.last_inference_ms = -math.inf
            vector = self.identity.feature(frame, box, points, timestamp_ms, detection_index=index)
            ranked = self.rank(vector) if vector is not None else []
            best = ranked[0][0] if ranked else -math.inf
            candidates.append((best, index, vector, ranked))

        occupied = set()
        assigned = {}
        confident = {}
        unresolved = []
        recent = {track_id: box for track_id, (box, seen) in self.confirmed_boxes.items()
                  if timestamp_ms - seen <= 400 and timestamp_ms - self.last_seen[track_id] <= 150}
        # Include all detections when deciding whether a position match is unique.
        position_matches = {
            track_id: [i for i, box in enumerate(boxes) if box_iou(previous, box) >= 0.40]
            for track_id, previous in recent.items()
        }

        def attach(index, track_id, vector):
            assigned[index] = track_id
            occupied.add(track_id)
            if vector is not None:
                self.confirmed_boxes[track_id] = (boxes[index].copy(), timestamp_ms)
                self.identity.remember(track_id, vector)

        # A confident embedding has priority over a short position-only recovery.
        for best, index, vector, ranked in candidates:
            if best >= self.similarity and (len(ranked) == 1 or best - ranked[1][0] >= 0.07):
                track_id = ranked[0][1]
                confident.setdefault(track_id, []).append((best, index, vector))
            else:
                unresolved.append((best, index, vector, ranked))

        for track_id, matches in confident.items():
            matches.sort(key=lambda candidate: candidate[0], reverse=True)
            best, index, vector = matches[0]
            if len(matches) > 1:
                # Two faces can both resemble one gallery entry. Use position
                # to resolve a close tie when it identifies just one of them.
                positions = position_matches.get(track_id, [])
                if len(positions) == 1:
                    position = positions[0]
                    corroborated = [match for match in matches if match[1] == position
                                    and best - match[0] < 0.07
                                    and box_iou(recent[track_id], boxes[position]) >= 0.55]
                    if not corroborated:
                        continue
                    _, index, vector = corroborated[0]
                elif positions or best - matches[1][0] < 0.07:
                    continue
            attach(index, track_id, vector)

        for best, index, vector, ranked in unresolved:
            nearby = [track_id for track_id, matches in position_matches.items() if index in matches]
            if nearby:
                if len(nearby) != 1:
                    continue
                track_id = nearby[0]
                if (track_id not in occupied and position_matches[track_id] == [index]
                        and box_iou(recent[track_id], boxes[index]) >= 0.55
                        and (vector is None or any(
                            candidate == track_id and best - score < 0.07 and score >= self.similarity - 0.10
                            for score, candidate in ranked))):
                    # Keep the mouth sample, but do not refresh the embedding or
                    # extend the position-only recovery window.
                    attach(index, track_id, None)
                continue
            if vector is not None and best < self.similarity:
                track_id = self.enroll(vector, timestamp_ms)
                if track_id is not None:
                    attach(index, track_id, vector)

        tracks = []
        for index, track_id in assigned.items():
            if track_id not in self.visible and track_id not in self.events["new"]:
                self.events["recovered"].append(track_id)
            self.last_seen[track_id] = timestamp_ms
            self.track_ids_by_detection[index] = track_id
            box = boxes[index]
            pixels = [int(value) for value in box]
            tracks.append({"timestamp_ms": timestamp_ms, "track_id": track_id,
                           "bbox_xyxy": pixels, "bbox_xyxy_raw": box.tolist(),
                           "face_bbox_xyxy": pixels.copy()})
        self.events["lost"] = sorted(self.visible - occupied)
        self.visible = occupied
        return sorted(tracks, key=lambda track: track["track_id"])

    def rank(self, vector):
        return sorted(((max(float(sample @ vector) for sample in samples), track_id)
                       for track_id, samples in self.identity.references.items()), reverse=True)

    def enroll(self, vector, timestamp_ms):
        score, candidate = max(((float(sample @ vector), key)
                                for key, (sample, _) in self.pending.items()), default=(-math.inf, None))
        if score >= self.similarity:
            sample, seen = self.pending[candidate]
            if seen == timestamp_ms:
                return None
            del self.pending[candidate]
            track_id = self.next_id
            self.next_id += 1
            self.identity.remember(track_id, sample)
            self.events["new"].append(track_id)
            return track_id

        self.pending[self.next_candidate] = (vector, timestamp_ms)
        self.next_candidate -= 1
        return None

    def lost_ids(self):
        return sorted(self.last_seen.keys() - self.visible)


def default_stt_model():
    configured = os.getenv("STT_MODEL_PATH")
    if configured:
        return configured
    cache = PROJECT_ROOT / "models/hf/hub/models--Systran--faster-whisper-small"
    ref = cache / "refs/main"
    candidates = [Path("/models/faster-whisper-small")]
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        candidates.append(cache / "snapshots" / revision)
    for model in candidates:
        if all((model / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json")):
            return str(model)
    return "small"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cuda", action="store_true",
                        help="CTranslate2의 CUDA 장치와 연산 모드를 확인하고 종료")
    parser.add_argument("--list-devices", action="store_true", help="마이크 장치 목록 표시")
    parser.add_argument("--mic-index", type=int, help="마이크 장치 번호")
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--model", default=default_stt_model(),
                        help="faster-whisper 모델 이름 또는 로컬 경로")
    parser.add_argument("--device", default="cuda", help="음성 인식 장치")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--offline", action="store_true", help="로컬 모델만 사용")
    parser.add_argument("--download-root")
    parser.add_argument("--no-vad-filter", action="store_true")
    parser.add_argument("--hotwords")
    parser.add_argument("--initial-prompt")
    parser.add_argument("--on-db", type=float, default=6.0, help="발화 시작 감도(dB)")
    parser.add_argument("--off-db", type=float, default=3.0, help="발화 지속 감도(dB)")
    parser.add_argument("--abs-min-db", type=float, default=-65.0, help="최소 발화 레벨(dBFS)")
    parser.add_argument("--min-silence", type=float, default=0.30,
                        help="발화 종료로 판단하는 침묵 시간(초, 기본값: %(default)s)")
    parser.add_argument("--partial-interval", type=float, default=1.2,
                        help="발화 중 임시 자막 갱신 간격(초, 0은 끄기)")
    parser.add_argument("--max-seg", type=float, default=15.0)
    parser.add_argument("--av-offset-ms", type=int, default=0,
                        help="카메라 영상이 오디오보다 늦으면 양수(밀리초)")
    parser.add_argument("--out", help="음성 인식 결과를 기록할 JSONL 경로")
    parser.add_argument("--voice-model-dir", type=Path,
                        default=VOICE_RUNTIME / "model",
                        help="로컬 SpeechBrain ECAPA 모델 폴더")
    parser.add_argument("--no-voice-match", action="store_true", help="음성 임베딩 화자 매칭 끄기")
    parser.add_argument("--check-voice-model", action="store_true",
                        help="카메라 없이 SpeechBrain 로드와 음성 임베딩 추출 확인")
    parser.add_argument("--host", default="0.0.0.0", help="웹 서버 주소 (기본값: %(default)s)")
    parser.add_argument("--port", type=int, help="웹 서버 포트 (기본값은 PORT 또는 8000)")
    parser.set_defaults(drop_caches=False)
    args = parser.parse_args()
    if not math.isfinite(args.partial_interval) or args.partial_interval < 0:
        parser.error("--partial-interval은 0 이상의 유한한 숫자여야 합니다.")
    return args


def check_cuda():
    try:
        import ctranslate2

        devices = ctranslate2.get_cuda_device_count()
        print(f"[CTranslate2] {ctranslate2.__version__} / CUDA 장치 {devices}개", flush=True)
        if not devices:
            return 1
        modes = ctranslate2.get_supported_compute_types("cuda")
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"[CUDA 확인 오류] {exc}", file=sys.stderr)
        return 1
    print(f"[CUDA 연산 모드] {', '.join(sorted(modes))}", flush=True)
    return 0


def synchronized_lip_frames(stream, start, end, offset_ms):
    from lip_speaker import AV_FRAME_PADDING_S

    offset = offset_ms / 1000
    frames = stream.lip_frames(start + offset - AV_FRAME_PADDING_S,
                               end + offset + AV_FRAME_PADDING_S)
    return [(timestamp - offset, (detected, mouths)) for timestamp, detected, mouths in frames]


def summarize_lip_frames(frames, start, end):
    samples = [(detected, mouths) for timestamp, (detected, mouths) in frames if start <= timestamp <= end]
    valid_by_id = Counter(track_id for _, mouths in samples for track_id, mouth in mouths.items()
                          if isinstance(mouth, tuple))
    if not samples:
        missing = "발화 구간에 처리된 카메라 프레임 없음"
    elif not any(detected for detected, _ in samples):
        missing = "발화 구간에 검출된 얼굴 없음"
    elif not any(mouths for _, mouths in samples):
        missing = "얼굴은 검출됐으나 발화 구간에 할당된 얼굴 ID 없음"
    elif not valid_by_id:
        missing = "얼굴 ID는 있으나 발화 구간에 유효한 입술 측정 없음"
    else:
        missing = None
    return {"camera_frames": len(samples),
            "face_detected_frames": sum(detected > 0 for detected, _ in samples),
            "face_id_frames": sum(bool(mouths) for _, mouths in samples),
            "unassigned_face_frames": sum(detected > len(mouths) for detected, mouths in samples),
            "valid_lip_frames_by_id": dict(valid_by_id),
            "missing": missing}


def transcript_alignment(segments, duration):
    """Use Whisper segment times if a segment lacks usable word times."""
    def valid_interval(start, end):
        return (start is not None and end is not None
                and math.isfinite(start) and math.isfinite(end)
                and max(0, start) < min(duration, end))

    intervals = []
    precise = True
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        words = [(word.start, word.end, word.word) for word in (getattr(segment, "words", None) or ())]
        valid_words = all(valid_interval(a, b) for a, b, _ in words)
        word_text = "".join(word for _, _, word in words)
        if words and valid_words and "".join(word_text.split()) == "".join(text.split()):
            intervals.extend(words)
            continue

        precise = False
        start = getattr(segment, "start", None)
        end = getattr(segment, "end", None)
        if valid_interval(start, end):
            intervals.append((max(0, start), min(duration, end), text))
        elif len(segments) == 1 and duration > 0:
            intervals.append((0, duration, text))
    return intervals, precise


class RecognitionJobs:
    """Prioritize completed utterances and retain at most one preview."""

    def __init__(self):
        self.condition = Condition()
        self.finals = deque()
        self.preview = None

    def put_final(self, item):
        with self.condition:
            self.preview = None
            self.finals.append(item)
            self.condition.notify()

    def put_preview(self, audio, noise_db, ready_ns):
        with self.condition:
            self.preview = (audio, noise_db, ready_ns)
            self.condition.notify()

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.finals or self.preview is not None)
            if self.finals:
                return True, self.finals.popleft()
            preview, self.preview = self.preview, None
            return False, preview

    def has_final(self):
        with self.condition:
            return bool(self.finals)


def capture_audio(args, stream, jobs, sd, stt):
    """마이크 수집과 VAD를 실행해 발화 구간을 STT 스레드에 전달한다."""
    blocks = queue.SimpleQueue()
    audio_start_s = None
    clock_origins_ns = deque(maxlen=7)
    last_preview_frame = 0

    def new_segmenter():
        return stt.make_segmenter(args, min_speech=0.18, tail_keep=0.20)

    def callback(indata, frames, timing, status):
        now_ns = monotonic_ns()
        # PortAudio 시계의 절대값 대신 콜백과 첫 샘플 사이의 시간차를 사용한다.
        adc_delay = timing.currentTime - timing.inputBufferAdcTime
        if timing.inputBufferAdcTime == 0 or not 0 <= adc_delay < 1:
            adc_delay = frames / stt.SR
        first_sample_ns = now_ns - round(adc_delay * 1_000_000_000)
        blocks.put((indata[:, 0].copy(), first_sample_ns, now_ns, status))

    def enqueue(items, ready_ns):
        for start, end, audio in items:
            start += audio_start_s
            end += audio_start_s
            mouths = synchronized_lip_frames(stream, start, end, args.av_offset_ms)
            jobs.put_final((start, end, audio, ready_ns, mouths, segmenter.nf))

    def feed(item):
        nonlocal audio_start_s, segmenter, last_preview_frame
        samples, first_sample_ns, ready_ns, status = item
        if status:
            print(f"[마이크] {status}", file=sys.stderr)
        if status.input_overflow and audio_start_s is not None:
            enqueue(segmenter.flush(), ready_ns)
            segmenter = new_segmenter()
            clock_origins_ns.clear()
            last_preview_frame = 0
        # Use recent ADC timestamps to keep the sample clock on the camera's
        # monotonic timeline. A fixed origin drifts during a long session.
        samples_seen = segmenter.idx * segmenter.fl + len(segmenter.rem)
        clock_origins_ns.append(first_sample_ns - round(samples_seen * 1e9 / stt.SR))
        audio_start_s = (median(clock_origins_ns) - stream.session_start_ns) / 1e9
        enqueue(segmenter.feed(stt.apply_gain(samples, args.gain_db)), ready_ns)
        if args.partial_interval:
            preview = segmenter.preview(args.partial_interval, last_preview_frame)
            if preview is not None:
                jobs.put_preview(preview, segmenter.nf, ready_ns)
                last_preview_frame = segmenter.idx

    try:
        segmenter = new_segmenter()
        with sd.InputStream(samplerate=stt.SR, channels=1, dtype="float32",
                            blocksize=stt.SR // 20, device=args.mic_index, callback=callback) as mic:
            calibration_s = segmenter.calib_frames * segmenter.frame_s
            print(f"[마이크] 처음 {calibration_s:.1f}초는 조용히 계세요.", file=sys.stderr)
            while not stream.stop_event.is_set():
                try:
                    item = blocks.get(timeout=0.1)
                except queue.Empty:
                    if not mic.active and not stream.stop_event.is_set():
                        raise RuntimeError("마이크 입력이 중단됐습니다.")
                else:
                    feed(item)
        while not blocks.empty():
            feed(blocks.get_nowait())
    finally:
        try:
            if audio_start_s is not None:
                enqueue(segmenter.flush(), monotonic_ns())
        finally:
            jobs.put_final(None)


def speech_motion_correlation(samples, envelope, trace):
    """Check whether changes in lip shape and acoustic energy recur together."""
    import numpy as np

    from lip_speaker import ALIGNMENT_OFFSETS_S

    if envelope is None:
        trace["gate"] = "no_audio_envelope"
        return 0.0
    times = samples[:, 0]
    intervals = np.diff(times)
    # A gap in face tracking is not an observed mouth movement.
    adjacent = (intervals >= 0.01) & (intervals <= 0.20)
    pairs = int(np.count_nonzero(adjacent))
    trace.update(pairs=pairs, minimum_pairs=10, minimum_span_s=0.55)
    if pairs < 10 or times[-1] - times[0] < 0.55:
        trace["gate"] = "insufficient_contiguous_samples"
        return 0.0
    opening, width = np.diff(samples[:, 1:], axis=0).T
    lip_change = np.hypot(opening, 0.45 * width)
    audio_times, levels = envelope
    references = np.interp(times - ALIGNMENT_OFFSETS_S[:, None], audio_times, levels,
                           left=np.nan, right=np.nan)

    def correlation(a, b):
        a = a - a.mean()
        b = b - b.mean()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float((a @ b) / norm) if norm > 1e-9 else 0.0

    best = 0.0
    peak = -math.inf
    trace["gate"] = "no_offset_with_sufficient_signal_variance"
    for reference in references:
        change = np.abs(np.diff(reference))
        valid = adjacent & np.isfinite(change)
        if np.count_nonzero(valid) < 10:
            continue
        elapsed = intervals[valid]
        lip_speed = lip_change[valid] / elapsed
        audio_speed = change[valid] / elapsed
        # Cap spikes so one noise transient or landmark jump cannot decide an utterance.
        lip_speed = np.minimum(lip_speed, np.percentile(lip_speed, 90))
        audio_speed = np.minimum(audio_speed, np.percentile(audio_speed, 90))
        if np.std(lip_speed) < 0.025 or np.std(audio_speed) < 8.0:
            continue
        score = correlation(lip_speed, audio_speed)
        required = 0.75 if len(lip_speed) < 16 else MIN_SPEAKER_MOTION_CORRELATION
        if score > peak:
            peak = score
            trace.update(peak=round(score, 3), minimum=required)
        if trace["gate"] == "no_offset_with_sufficient_signal_variance":
            trace["gate"] = "correlation_below_minimum"
        if score < required:
            continue
        midpoint = len(lip_speed) // 2
        halves = (correlation(lip_speed[:midpoint], audio_speed[:midpoint]),
                  correlation(lip_speed[midpoint:], audio_speed[midpoint:]))
        if min(halves) >= 0.25:
            best = max(best, score)
        if best == 0:
            trace.update(gate="correlation_not_repeated_in_both_halves",
                         half_correlations=[round(value, 3) for value in halves], minimum_half=0.25)
    if best > 0:
        trace.update(gate="passed", accepted=round(best, 3))
    return best


def speech_activity_separation(samples, envelope, trace):
    """Compare lip motion in speech-active and quiet parts of the same recording."""
    import numpy as np

    from lip_speaker import ALIGNMENT_OFFSETS_S

    # Measure motion only across nearby, distinct observations.
    intervals = np.diff(samples[:, 0])
    adjacent = (intervals >= 0.01) & (intervals <= 0.20)
    pairs = int(np.count_nonzero(adjacent))
    trace.update(pairs=pairs, minimum_pairs=6)
    if envelope is None or pairs < 6:
        trace["gate"] = "no_audio_envelope" if envelope is None else "insufficient_contiguous_samples"
        return 0.0
    audio_times, levels = envelope
    quiet, loud = np.percentile(levels, (20, 85))
    span = loud - quiet
    trace.update(audio_span_db=round(float(span), 2), minimum_span_db=8)
    if span < 8:
        trace["gate"] = "audio_span_below_minimum"
        return 0.0

    midpoints = ((samples[1:, 0] + samples[:-1, 0]) * 0.5)[adjacent]
    opening, width = np.diff(samples[:, 1:], axis=0)[adjacent].T
    speed = np.hypot(opening, 0.45 * width) / intervals[adjacent]
    references = np.interp(midpoints - ALIGNMENT_OFFSETS_S[:, None], audio_times, levels,
                           left=np.nan, right=np.nan)
    best = 0.0
    peak = -1.0
    stage = 0
    for reference in references:
        active = reference >= quiet + 0.65 * span
        inactive = reference <= quiet + 0.25 * span
        if np.count_nonzero(active) < 3 or np.count_nonzero(inactive) < 3:
            continue
        stage = max(stage, 1)
        voice_times, quiet_times = midpoints[active], midpoints[inactive]
        brackets = quiet_times[0] < voice_times[0] and voice_times[-1] < quiet_times[-1]
        pause = np.any((voice_times[0] < quiet_times) & (quiet_times < voice_times[-1]))
        sparse = min(len(voice_times), len(quiet_times)) < 5
        if not brackets and (sparse or not pause):
            continue
        stage = max(stage, 2)
        speaking, resting = speed[active], speed[inactive]
        if np.median(speaking) < 0.08 or np.median(speaking) - np.median(resting) < 0.06:
            continue
        stage = 3
        differences = speaking[:, None] - resting
        separation = np.mean((differences > 0) + 0.5 * (differences == 0))
        minimum = 1.0 if sparse else MIN_SPEAKER_ACTIVITY_SEPARATION
        if separation > peak:
            peak = separation
            trace.update(peak=round(float(separation), 3), minimum=minimum)
        if separation >= minimum:
            best = max(best, float(separation))
    trace["gate"] = ("passed" if best > 0 else (
        "insufficient_speech_or_quiet_samples", "no_usable_speech_pause",
        "motion_contrast_below_minimum", "separation_below_minimum")[stage])
    return best


def stabilized_aperture(observations):
    """Express mouth opening at a fixed lip width to cancel scale jitter."""
    import numpy as np

    samples = np.asarray(observations, dtype=np.float64).reshape(-1, 3)
    samples = samples[np.isfinite(samples).all(axis=1) & (samples[:, 2] > 0)]
    if len(samples):
        width = np.median(samples[:, 2])
        samples[:, 1] *= width / samples[:, 2]
    return samples


def has_speaker_mouth_motion(samples):
    import numpy as np

    if len(samples) < 3:
        return False
    low, high = np.percentile(samples[:, 1:], (10, 90), axis=0)
    opening_range, width_range = high - low
    return opening_range >= MIN_SPEAKER_APERTURE_RANGE or width_range >= 0.055


def speaker_aperture_correlation(samples, envelope, trace):
    """Rank accepted offsets by raw correlation before the sync weight saturates."""
    import numpy as np

    from lip_speaker import ALIGNMENT_OFFSETS_S, audio_sync_weights

    times = samples[:, 0]
    lip_area = samples[:, 1] * samples[:, 2]
    if envelope is None:
        trace["gate"] = "no_audio_envelope"
        return 0.0
    if times[-1] - times[0] < 0.35:
        trace.update(gate="sample_span_below_minimum", minimum_span_s=0.35)
        return 0.0
    weights = audio_sync_weights(times, samples[:, 1:], envelope)
    if weights is None:
        trace["gate"] = "no_reliable_offset"
        return 0.0
    trace.update(peak_weight=round(float(weights.max()), 3), minimum_weight=MIN_SPEAKER_SYNC_WEIGHT)
    audio_times, levels = envelope
    best = 0.0
    for offset in ALIGNMENT_OFFSETS_S[weights >= MIN_SPEAKER_SYNC_WEIGHT]:
        reference = np.interp(times - offset, audio_times, levels, left=np.nan, right=np.nan)
        valid = np.isfinite(reference)
        best = max(best, float(np.corrcoef(reference[valid], lip_area[valid])[0, 1]))
    trace["gate"] = "passed" if best > 0 else "weight_below_minimum"
    return best


def score_speaker(words, start, end, frames, envelope, *, decision=None):
    import numpy as np

    from lip_speaker import AV_FRAME_PADDING_S, MAX_AV_SHIFT_S, match_speaker

    visible = {track_id for timestamp, mouths in frames if start <= timestamp <= end
               for track_id in mouths}
    frames = [(timestamp, {track_id: mouth for track_id, mouth in mouths.items()
                           if track_id in visible})
              for timestamp, mouths in frames]
    match = match_speaker(words, start, end, frames, envelope=envelope)
    speech_start = max(start, start + min((a for a, _, _ in words), default=0))
    speech_end = min(end, start + max((b for _, b, _ in words), default=end - start))
    required_coverage = 0.5 * (speech_end - speech_start)
    # Keep nearby samples in the recorded audio span for short utterances and
    # the natural lead/lag between mouth motion and sound.
    sample_start = max(start, speech_start - MAX_AV_SHIFT_S)
    sample_end = min(end, speech_end + MAX_AV_SHIFT_S)
    padded_start = max(start, speech_start - AV_FRAME_PADDING_S)
    padded_end = min(end, speech_end + AV_FRAME_PADDING_S)
    if decision is None:
        decision = {}
    decision.update(word_count=len(words), speech_window_s=round(speech_end - speech_start, 3),
                    measurement_window_s=round(sample_end - sample_start, 3),
                    required_span_s=round(required_coverage, 3), minimum_samples=8,
                    target_samples=TARGET_LIP_FRAMES,
                    candidates={}, result="no_candidate")
    context = {}
    for timestamp, mouths in frames:
        if not start <= timestamp <= end:
            continue
        for track_id, mouth in mouths.items():
            if not isinstance(mouth, tuple):
                continue
            context.setdefault(track_id, []).append((timestamp, *mouth))

    reasons = dict(match.reasons)
    eligible = []
    activity_candidates = []
    for track_id in visible:
        observations = stabilized_aperture(context.get(track_id, ()))
        trace = {"total_samples": len(observations)}
        decision["candidates"][track_id] = trace
        if len(observations) >= 7 and not has_speaker_mouth_motion(observations):
            trace["gate"] = "mouth_motion_below_minimum"
            reasons[track_id] = "유효한 입술 움직임이 부족함"
            continue
        timestamps = observations[:, 0]
        in_window = (sample_start <= timestamps) & (timestamps <= sample_end)
        selected = np.flatnonzero(in_window)
        trace["base_window_samples"] = len(selected)
        if 0 < len(selected) < TARGET_LIP_FRAMES:
            # Use the nearest real observations within the same utterance.
            nearby = np.flatnonzero(~in_window & (padded_start <= timestamps) & (timestamps <= padded_end))
            distances = np.maximum(sample_start - timestamps[nearby], timestamps[nearby] - sample_end)
            closest = nearby[np.argsort(distances, kind="stable")[:TARGET_LIP_FRAMES - len(selected)]]
            selected = np.sort(np.concatenate((selected, closest)))
        measurements = observations[selected]
        measured_span = float(measurements[-1, 0] - measurements[0, 0]) if len(measurements) else 0.0
        enough = len(measurements) >= 8 and measured_span >= required_coverage
        trace.update(window_samples=len(measurements), window_span_s=round(measured_span, 3),
                     gate="window_sample_count_below_minimum" if len(measurements) < 8 else
                     "window_span_below_minimum" if not enough else "mouth_motion_below_minimum")
        if enough and has_speaker_mouth_motion(measurements):
            trace.update(gate="no_synchrony", aperture={}, motion={})
            sync = speaker_aperture_correlation(measurements, envelope, trace["aperture"])
            motion = speech_motion_correlation(measurements, envelope, trace["motion"])
            # Each method returns zero when it cannot establish synchrony.
            synchrony = max(sync, motion)
            if synchrony > 0:
                trace["gate"] = "synchrony_passed"
                score = match.scores.get(track_id)
                shape = score if score is not None and math.isfinite(score) else -1.0
                eligible.append((synchrony, shape, -track_id))
                reasons.pop(track_id, None)
                continue

        # This path uses speech and quiet observations from the entire captured
        # segment, including the context trimmed away from Whisper word times.
        if len(observations) >= 7:
            trace["activity"] = {}
            activity = speech_activity_separation(observations, envelope, trace["activity"])
            if activity >= MIN_SPEAKER_ACTIVITY_SEPARATION:
                trace["gate"] = "activity_passed"
                activity_candidates.append((activity, track_id))
                reasons[track_id] = "발화·침묵 구간 비교에서 입술 움직임이 일치함"
                continue
        failure = "음성과 입술 움직임이 맞지 않음" if enough else "발화 구간의 입술 영상이 부족함"
        reasons.setdefault(track_id, f"{failure} (유효 {len(measurements)}프레임)")

    if eligible:
        eligible.sort(reverse=True)
        best, _, winner = eligible[0]
        decision["synchrony_candidates"] = {-i: round(strength, 3) for strength, _, i in eligible}
        if len(eligible) == 1 or best - eligible[1][0] >= MIN_SPEAKER_SYNC_ADVANTAGE:
            decision["result"] = "synchrony"
            return -winner, match.scores, reasons
        decision.update(result="ambiguous_synchrony", minimum_margin=MIN_SPEAKER_SYNC_ADVANTAGE)
        reasons.update((-candidate, "음성과 입술의 동기화 근거가 비슷한 얼굴이 여러 명임")
                       for strength, _, candidate in eligible if best - strength < MIN_SPEAKER_SYNC_ADVANTAGE)
        return None, match.scores, reasons
    activity_candidates.sort(reverse=True)
    if activity_candidates:
        best, track_id = activity_candidates[0]
        decision["activity_candidates"] = {i: round(strength, 3) for strength, i in activity_candidates}
        if len(activity_candidates) == 1 or best - activity_candidates[1][0] >= MIN_ACTIVITY_ADVANTAGE:
            decision["result"] = "activity"
            return track_id, match.scores, reasons
        decision.update(result="ambiguous_activity", minimum_margin=MIN_ACTIVITY_ADVANTAGE)
        reasons.update((face_id, "발화 중 입술이 움직인 얼굴이 여러 명이라 구분하기 어려움")
                       for _, face_id in activity_candidates)
    return None, match.scores, reasons


def visually_supported_speaker(words, start, end, observations, envelope, trace=None):
    """Use timed mouth shapes when only one fully observed face is moving."""
    import numpy as np

    from lip_speaker import MAX_AV_SHIFT_S, expected_mouth_shapes, track_similarity

    if trace is None:
        trace = {}
    if not words or envelope is None:
        trace["gate"] = "no_word_timing_or_audio"
        return None
    audio_times, levels = envelope
    local_levels = levels[(audio_times >= start) & (audio_times <= end)]
    if len(local_levels) < 12 or np.ptp(np.percentile(local_levels, (10, 90))) < 6.0:
        trace["gate"] = "insufficient_audio_energy_variation"
        return None
    targets = list(expected_mouth_shapes(words, start, end))
    if sum(target.width is not None for target in targets) < 2:
        trace["gate"] = "insufficient_vowel_targets"
        return None

    speech_start = max(start, start + min(a for a, _, _ in words) - MAX_AV_SHIFT_S)
    speech_end = min(end, start + max(b for _, b, _ in words) + MAX_AV_SHIFT_S)
    window = [(t, count, mouths) for t, (count, mouths) in observations if speech_start <= t <= speech_end]
    trace["window_frames"] = len(window)
    if len(window) < 6 or sum(count > len(mouths) for _, count, mouths in window) > 0.15 * len(window):
        trace["gate"] = "too_few_frames_or_unassigned_faces"
        return None

    visible = {track_id for _, _, mouths in window for track_id in mouths}
    moving = []
    for track_id in visible:
        samples = stabilized_aperture([(t, *mouths[track_id]) for t, _, mouths in window
                                      if isinstance(mouths.get(track_id), tuple)])
        if (len(samples) < max(6, 0.65 * len(window))
                or samples[-1, 0] - samples[0, 0] < 0.65 * (speech_end - speech_start)):
            trace.update(gate="incomplete_candidate_coverage", track_id=track_id, samples=len(samples))
            return None
        if has_speaker_mouth_motion(samples):
            moving.append(track_id)
    if len(moving) != 1:
        trace.update(gate="no_unique_moving_face", moving_ids=moving)
        return None

    track_id = moving[0]
    measurements = np.asarray([(t, *mouths[track_id]) for t, _, mouths in window
                               if isinstance(mouths.get(track_id), tuple)])
    score, unavailable = track_similarity(measurements, targets, envelope, normalize_available=True)
    minimum = 0.76 if len(visible) == 1 else 0.64
    trace.update(track_id=track_id, score=round(score, 3) if score is not None else None, minimum=minimum,
                 gate="passed" if score is not None and score >= minimum else
                 "shape_score_below_minimum" if score is not None else "insufficient_target_coverage")
    if unavailable:
        trace["detail"] = unavailable
    return track_id if score is not None and score >= minimum else None


def speaker_with_repeated_synchrony(start, end, observations, envelope, trace):
    """Recover a speaker when separate audio intervals agree on the same face."""
    if envelope is None or end - start < 4.4:
        trace["gate"] = "no_envelope_or_utterance_too_short"
        return None

    count = max(2, math.ceil((end - start) / 2.8))
    length = (end - start) / count
    times, levels = envelope
    votes = Counter()
    ambiguous = False
    trace["windows"] = []
    trace["required_votes"] = max(2, math.ceil(2 * count / 3))
    for index in range(count):
        begin = start + index * length
        finish = start + (index + 1) * length if index + 1 < count else end
        # Use disjoint evidence. Keep all detections to check whether a
        # potential speaker was lost before lip scoring.
        window = [(t, detected, mouths) for t, (detected, mouths) in observations
                  if begin <= t < finish]
        detail = {"start_s": round(begin - start, 3), "end_s": round(finish - start, 3),
                  "camera_frames": len(window)}
        trace["windows"].append(detail)
        if len(window) < 8 or sum(detected > len(mouths) for _, detected, mouths in window) > 0.15 * len(window):
            detail["result"] = "too_few_frames_or_unassigned_faces"
            continue
        audio = (times >= begin) & (times < finish)
        if int(audio.sum()) < 12:
            detail["result"] = "insufficient_audio"
            continue
        frames = [(t, mouths) for t, _, mouths in window]
        # The acoustic segment times are independent of Whisper's word
        # estimates, which may cover only a small fraction of the utterance.
        window_decision = {}
        candidate, _, _ = score_speaker([], begin, finish, frames, (times[audio], levels[audio]),
                                         decision=window_decision)
        detail["result"] = window_decision["result"]
        if detail["result"].startswith("ambiguous"):
            ambiguous = True
        if candidate is not None:
            if window_decision["candidates"][candidate]["total_samples"] < 0.65 * len(window):
                detail["result"] = "incomplete_candidate_coverage"
                continue
            detail["speaker_id"] = candidate
            votes[candidate] += 1
    trace["votes"] = dict(votes)
    if ambiguous or len(votes) > 1:
        trace["gate"] = "conflicting_speakers"
        return None
    if not votes or next(iter(votes.values())) < trace["required_votes"]:
        trace["gate"] = "insufficient_agreeing_windows"
        return None
    trace["gate"] = "passed"
    return next(iter(votes))


def partially_confirmed_captions(full, text, words, start, end, observations, envelope):
    from lip_speaker import aligned_transcript_words, match_speaker

    if full["speaker_id"] is not None:
        return [full]
    decision = full["speaker_diagnostics"]["decision"]
    windows = decision.get("repeated_synchrony", {}).get("windows", ())
    confirmed = [(start + window["start_s"], start + window["end_s"], window["speaker_id"])
                 for window in windows if "speaker_id" in window]
    if not confirmed:
        return [full]
    aligned = aligned_transcript_words(text, words, start, end)
    if not aligned:
        return [full]

    labels = [next((track for left, right, track in confirmed
                    if left - 0.0005 <= a and b <= right + 0.0005), None)
              for a, b, _ in aligned]
    # Keep meaningful runs, and retain short or boundary-straddling tokens in
    # the unresolved text rather than assigning them to an adjacent speaker.
    parts = []
    for label, items in groupby(zip(labels, aligned), key=lambda item: item[0]):
        run = [word for _, word in items]
        if len(run) == 1 and run[0][1] - run[0][0] < 0.7:
            label = None
        if parts and parts[-1][0] == label:
            parts[-1][1].extend(run)
        else:
            parts.append((label, run))
    if not any(label is not None for label, _ in parts):
        return [full]

    results = []
    for label, run in parts:
        begin, finish = run[0][0], max(b for _, b, _ in run)
        diagnostics = summarize_lip_frames(observations, begin, finish)
        diagnostics["decision"] = {
            "selected_by": "confirmed_subinterval" if label is not None else "unconfirmed_subinterval",
            "whole_utterance_result": decision["result"],
            "source_utterance": [round(start, 3), round(end, 3)],
            "token_count": len(run),
        }
        if label is None:
            diagnostics["missing"] = diagnostics["missing"] or "이 자막 구간에서 화자를 확정할 동기화 근거가 부족함"
            scores, reasons = {}, {}
        else:
            tokens = [(a - begin, b - begin, word) for a, b, word in run]
            frames = [(t, mouths) for t, (_, mouths) in observations if begin <= t <= finish]
            scores = match_speaker(tokens, begin, finish, frames, envelope=envelope).scores
            reasons = {label: "이 자막을 포함한 영상·음성 구간에서 화자 ID를 확인함"}
        results.append({"start": round(begin, 3), "end": round(finish, 3),
                        "text": "".join(word for _, _, word in run).strip(),
                        "speaker_id": label, "scores": scores, "lip_reasons": reasons,
                        "speaker_diagnostics": diagnostics})
    return results


def identify_caption_turns(text, words, precise, start, end, observations, envelope):
    from lip_speaker import SpeakerMatch, speaker_turns

    frames = [(timestamp, mouths) for timestamp, (_, mouths) in observations if mouths]

    def identify(begin, finish, caption, aligned_words):
        diagnostics = summarize_lip_frames(observations, begin, finish)
        decision = diagnostics["decision"] = {}
        speaker_id, scores, reasons = score_speaker(aligned_words, begin, finish, frames, envelope,
                                                  decision=decision)
        if (speaker_id is None and diagnostics["valid_lip_frames_by_id"]
                and not decision["result"].startswith("ambiguous")):
            local = decision["repeated_synchrony"] = {}
            speaker_id = speaker_with_repeated_synchrony(begin, finish, observations, envelope, local)
            if speaker_id is not None:
                decision["selected_by"] = "repeated_synchrony"
                reasons[speaker_id] = "독립된 발화 구간들에서 같은 얼굴과 음성이 일치함"
        if speaker_id is None and precise and not decision["result"].startswith("ambiguous") and (
            decision.get("repeated_synchrony", {}).get("gate") != "conflicting_speakers"
        ):
            visual = decision["visual"] = {}
            speaker_id = visually_supported_speaker(aligned_words, begin, finish, observations, envelope, visual)
            if speaker_id is not None:
                decision["selected_by"] = "timed_mouth_shape"
                reasons[speaker_id] = "발음 시각과 일치하며 입술이 움직인 얼굴이 한 명임"
        return {"start": round(begin, 3), "end": round(finish, 3), "text": caption,
                "speaker_id": speaker_id, "scores": scores, "lip_reasons": reasons,
                "speaker_diagnostics": diagnostics}

    full = identify(start, end, text, words)

    def keep_confirmed_parts():
        return partially_confirmed_captions(full, text, words, start, end, observations, envelope)

    if not precise or sum(score is not None for score in full["scores"].values()) < 2:
        return keep_confirmed_parts()

    # Word-level mouth shapes suggest a boundary. Confirm each proposed speaker
    # with the same audio/video scorer used for an unsplit caption.
    match = SpeakerMatch(full["speaker_id"], full["scores"], full["lip_reasons"])
    proposals = speaker_turns(text, words, start, end, frames, envelope=envelope, full_match=match)
    if len(proposals) == 1:
        return keep_confirmed_parts()
    turns = []
    for begin, finish, caption, _ in proposals:
        aligned_words = [(max(0, start + a - begin), min(finish - begin, start + b - begin), word)
                         for a, b, word in words
                         if min(start + b, finish) > max(start + a, begin)]
        turns.append(identify(begin, finish, caption, aligned_words))
    ids = {turn["speaker_id"] for turn in turns}
    if len(ids - {None}) < 2:
        return keep_confirmed_parts()
    if None not in ids:
        return turns
    # The audio contains multiple speakers, but the proposed boundaries do
    # not account for every fragment. Avoid assigning the whole text to one.
    full["speaker_id"] = None
    full["speaker_diagnostics"]["decision"]["selected_by"] = "unresolved_turn_boundaries"
    full["speaker_diagnostics"]["missing"] = "여러 화자가 확인됐으나 자막 분할 경계가 불확실함"
    return keep_confirmed_parts()


def recognize(args, model, stream, jobs, stt, voice_matcher=None):
    from lip_speaker import speech_envelope

    output = open(args.out, "w", encoding="utf-8") if args.out else nullcontext()
    with output as out_file:
        while True:
            final, item = jobs.get()
            if item is None:
                stream.publish_partial("")
                break
            if not final:
                audio, noise_db, ready_ns = item
                if jobs.has_final() or (monotonic_ns() - ready_ns) / 1e9 > args.partial_interval:
                    continue
                speech = stt.normalize_speech(audio, args.abs_min_db, noise_db=noise_db)
                text = stt.transcribe_preview(model, speech, args)
                if text and not jobs.has_final():
                    stream.publish_partial(text)
                continue
            start, end, audio, ready_ns, mouths, noise_db = item
            started_ns = monotonic_ns()
            lip_frames = dict(mouths)
            speech = stt.normalize_speech(audio, args.abs_min_db, noise_db=noise_db)
            stt_started_ns = monotonic_ns()
            recognized = stt.transcribe_live(model, speech, args)
            stt_s = (monotonic_ns() - stt_started_ns) / 1e9
            text = " ".join(segment.text.strip() for segment in recognized).strip()
            if not text:
                stream.publish_partial("")
                continue
            words, precise = transcript_alignment(recognized, end - start)
            # Include any camera results that arrived during Whisper inference.
            lip_frames.update(synchronized_lip_frames(stream, start, end, args.av_offset_ms))
            has_mouths = any(mouths for _, mouths in lip_frames.values())
            envelope = speech_envelope(audio, start, stt.SR) if has_mouths else None
            entries = identify_caption_turns(text, words, precise, start, end, sorted(lip_frames.items()), envelope)
            if voice_matcher is not None:
                try:
                    voice_matcher.apply(entries, audio, start, words, noise_db, jobs.has_final)
                except Exception as exc:
                    print(f"[화자 음성] 추론 오류로 현재 세션의 음성 매칭을 중지합니다. {exc}", file=sys.stderr)
                    voice_matcher = None
            stream.publish_utterances(entries)
            done_ns = monotonic_ns()
            for entry in entries:
                speaker_id = entry["speaker_id"]
                score = entry["scores"].get(speaker_id)
                record = {
                    **entry, "session_start_ns": stream.session_start_ns,
                    "lip_similarity": round(score, 3) if score is not None else None,
                    "latency": round((done_ns - ready_ns) / 1e9, 2),
                    "end_to_publish_s": round((done_ns - stream.session_start_ns) / 1e9 - entry["end"], 2),
                    "proc": round((done_ns - started_ns) / 1e9, 2),
                    "stt_s": round(stt_s, 2),
                    "dur": round(entry["end"] - entry["start"], 2),
                }
                speaker = f"ID {speaker_id}" if speaker_id is not None else "화자 미확인"
                print(f"[{entry['start']:7.2f}-{entry['end']:7.2f}] [{speaker}] {entry['text']}   "
                      f"(STT {stt_s:.2f}s · 오디오 구간 끝→게시 {record['end_to_publish_s']:.2f}s)",
                      flush=True)
                if speaker_id is None or entry["speaker_diagnostics"]["decision"].get("selected_by"):
                    print(f"[화자 진단] {entry['start']:.3f}-{entry['end']:.3f} ID={speaker_id} "
                          f"{entry['speaker_diagnostics']} · {entry['lip_reasons']}", flush=True)
                if out_file:
                    out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_file.flush()


async def watch_workers(stream, workers, server):
    while not server.should_exit and not stream.stop_event.is_set():
        if any(worker.done() for worker in workers):
            break
        await asyncio.sleep(0.1)
    stream.stop()
    server.should_exit = True


def init_voice_matcher(args):
    if args.no_voice_match and not args.check_voice_model:
        return None
    dependencies = VOICE_RUNTIME / "deps"
    if dependencies.is_dir():
        sys.path.append(str(dependencies))
    try:
        from speaker_voice_v2 import VoiceMatcher, load_encoder
        encode = load_encoder(args.voice_model_dir)
        if args.check_voice_model:
            import numpy as np
            from speaker_voice_v2 import SAMPLE_RATE
            samples = np.random.default_rng(0).normal(0, 0.03, 2 * SAMPLE_RATE).astype(np.float32)
            vector = encode(samples)
            if vector.shape != (192,) or not np.isfinite(vector).all() or not np.any(vector):
                raise RuntimeError("유효한 192차원 임베딩을 얻지 못했습니다.")
            print("[화자 음성] SpeechBrain CPU에서 192차원 임베딩 추출 확인")
        else:
            print("[화자 음성] SpeechBrain ECAPA CPU 활성화", file=sys.stderr, flush=True)
        return VoiceMatcher(encode)
    except Exception as exc:
        if args.check_voice_model:
            print(f"[화자 음성] SpeechBrain 확인 실패. {exc}", file=sys.stderr)
        else:
            print(f"[화자 음성] 기존 입술 매칭으로 실행합니다. {exc}", file=sys.stderr)
        return None


def main():
    args = parse_args()
    if args.check_cuda:
        return check_cuda()
    if args.check_voice_model:
        return 0 if init_voice_matcher(args) is not None else 1
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise SystemExit(f"마이크에 sounddevice와 PortAudio가 필요합니다. {exc}") from exc
    if args.list_devices:
        print(sd.query_devices())
        return 0

    import stt_vad_stream as stt

    if not os.getenv("FACE_MODEL_PATH"):
        local_face_model = PROJECT_ROOT / "data/face_landmarker.task"
        if local_face_model.is_file():
            os.environ["FACE_MODEL_PATH"] = str(local_face_model)
    from Vision import face_tracking as vision

    model = stt.load_model(args)
    voice_matcher = init_voice_matcher(args)
    vision_lifespan = vision.app.router.lifespan_context
    vision_tracker = vision.FaceTracker
    vision_landmarker = vision.create_face_landmarker
    errors = []

    def make_landmarker(*, video=False):
        return create_lip_landmarker(vision, vision_landmarker, video=video)

    def make_face_tracker(*, identity):
        if identity is not None:
            accelerate_sface(identity, vision)
        return FaceEmbeddingTracker(identity=identity,
                                    similarity=vision.FACE_REID_MIN_SIMILARITY,
                                    lost_seconds=vision.TRACK_LOST_SECONDS)

    @asynccontextmanager
    async def lifespan(app):
        async with vision.lifespan(app, show_preview=False, lip_history_s=max(30, args.max_seg + 2)):
            stream = app.state.stream
            stream.publish_utterances([])
            jobs = RecognitionJobs()
            workers = (
                asyncio.create_task(asyncio.to_thread(capture_audio, args, stream, jobs, sd, stt)),
                asyncio.create_task(asyncio.to_thread(
                    recognize, args, model, stream, jobs, stt, voice_matcher)),
            )
            monitor = asyncio.create_task(watch_workers(stream, workers, server))
            try:
                yield
            finally:
                stream.stop()
                await monitor
                for result in await asyncio.gather(*workers, return_exceptions=True):
                    if isinstance(result, BaseException):
                        errors.append(str(result))
                _, _, _, vision_error = stream.snapshot()
                if vision_error:
                    errors.append(vision_error)

    try:
        # The vision worker constructs its tracker internally.
        vision.FaceTracker = make_face_tracker
        vision.create_face_landmarker = make_landmarker
        vision.app.router.lifespan_context = lifespan
        config = vision.uvicorn.Config(
            vision.app, host=args.host, port=args.port if args.port is not None else vision.PORT,
            workers=1, timeout_graceful_shutdown=5,
        )
        server = vision.uvicorn.Server(config)
        server.run()
    finally:
        vision.create_face_landmarker = vision_landmarker
        vision.FaceTracker = vision_tracker
        vision.app.router.lifespan_context = vision_lifespan
    for error in errors:
        print(f"[통합 실행 오류] {error}", file=sys.stderr)
    return 1 if errors or not server.started else 0


if __name__ == "__main__":
    raise SystemExit(main())
