#!/usr/bin/env python3
"""마이크 음성 인식과 웹캠 얼굴 추적을 같은 세션에서 실행합니다."""

import argparse
import asyncio
import json
import math
import os
import queue
import sys
from contextlib import asynccontextmanager, nullcontext
from time import monotonic_ns


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cuda", action="store_true",
                        help="CTranslate2의 CUDA 장치와 연산 모드를 확인하고 종료")
    parser.add_argument("--list-devices", action="store_true", help="마이크 장치 목록 표시")
    parser.add_argument("--mic-index", type=int, help="마이크 장치 번호")
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--model", default=os.getenv("STT_MODEL_PATH") or "small",
                        help="faster-whisper 모델 이름 또는 로컬 경로")
    parser.add_argument("--device", default="cuda", help="음성 인식 장치")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--offline", action="store_true", help="로컬 모델만 사용")
    parser.add_argument("--download-root")
    parser.add_argument("--no-vad-filter", action="store_true")
    parser.add_argument("--hotwords")
    parser.add_argument("--initial-prompt")
    parser.add_argument("--on-db", type=float, default=6.0, help="발화 시작 감도(dB)")
    parser.add_argument("--off-db", type=float, default=3.0, help="발화 지속 감도(dB)")
    parser.add_argument("--abs-min-db", type=float, default=-65.0, help="최소 발화 레벨(dBFS)")
    parser.add_argument("--min-silence", type=float, default=0.45,
                        help="발화 종료로 판단하는 침묵 시간(초, 기본값: %(default)s)")
    parser.add_argument("--max-seg", type=float, default=15.0)
    parser.add_argument("--av-offset-ms", type=int, default=0,
                        help="카메라 영상이 오디오보다 늦으면 양수(밀리초)")
    parser.add_argument("--out", help="음성 인식 결과를 기록할 JSONL 경로")
    parser.add_argument("--host", default="0.0.0.0", help="웹 서버 주소 (기본값: %(default)s)")
    parser.add_argument("--port", type=int, help="웹 서버 포트 (기본값은 PORT 또는 8000)")
    parser.set_defaults(drop_caches=False)
    return parser.parse_args()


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
    return [(timestamp - offset, mouths) for timestamp, mouths in frames]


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


def capture_audio(args, stream, segments, sd, stt):
    """마이크 수집과 VAD를 실행해 발화 구간을 STT 스레드에 전달한다."""
    blocks = queue.SimpleQueue()
    audio_start_s = None

    def new_segmenter():
        return stt.make_segmenter(args, min_speech=0.18, tail_keep=0.33)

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
            segments.put((start, end, audio, ready_ns, mouths, segmenter.nf))

    def feed(item):
        nonlocal audio_start_s, segmenter
        samples, first_sample_ns, ready_ns, status = item
        if status:
            print(f"[마이크] {status}", file=sys.stderr)
        if status.input_overflow and audio_start_s is not None:
            enqueue(segmenter.flush(), ready_ns)
            segmenter = new_segmenter()
            audio_start_s = None
        if audio_start_s is None:
            audio_start_s = max(0, first_sample_ns - stream.session_start_ns) / 1e9
        enqueue(segmenter.feed(stt.apply_gain(samples, args.gain_db)), ready_ns)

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
            segments.put(None)


def recognize(args, model, stream, segments, stt):
    from lip_speaker import speaker_turns, speech_envelope

    output = open(args.out, "w", encoding="utf-8") if args.out else nullcontext()
    with output as out_file:
        while (item := segments.get()) is not None:
            start, end, audio, ready_ns, mouths, noise_db = item
            started_ns = monotonic_ns()
            lip_frames = dict(mouths)
            speech = stt.normalize_speech(audio, args.abs_min_db, noise_db=noise_db)
            stt_started_ns = monotonic_ns()
            recognized = stt.transcribe_live(model, speech, args)
            stt_s = (monotonic_ns() - stt_started_ns) / 1e9
            text = " ".join(segment.text.strip() for segment in recognized).strip()
            if not text:
                continue
            words, precise = transcript_alignment(recognized, end - start)
            # Include any camera results that arrived during Whisper inference.
            lip_frames.update(synchronized_lip_frames(stream, start, end, args.av_offset_ms))
            envelope = speech_envelope(audio, start, stt.SR) if words and lip_frames else None
            turns = speaker_turns(text, words, start, end, sorted(lip_frames.items()),
                                  precise_timing=precise, envelope=envelope)
            entries = [{"start": round(a, 3), "end": round(b, 3), "text": turn_text,
                        "speaker_id": match.speaker_id, "scores": match.scores,
                        "lip_reasons": match.reasons}
                       for a, b, turn_text, match in turns]
            stream.publish_utterances(entries)
            done_ns = monotonic_ns()
            for (a, b, turn_text, match), entry in zip(turns, entries):
                speaker_id = match.speaker_id
                score = max((value for value in match.scores.values() if value is not None), default=None)
                record = {
                    **entry, "session_start_ns": stream.session_start_ns,
                    "lip_similarity": round(score, 3) if score is not None else None,
                    "latency": round((done_ns - ready_ns) / 1e9, 2),
                    "proc": round((done_ns - started_ns) / 1e9, 2),
                    "stt_s": round(stt_s, 2),
                    "dur": round(b - a, 2),
                }
                speaker = f"ID {speaker_id}" if speaker_id is not None else "화자 미확인"
                print(f"[{a:7.2f}-{b:7.2f}] [{speaker}] {turn_text}   "
                      f"(STT {stt_s:.2f}s · 지연 {record['latency']:.2f}s)",
                      flush=True)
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


def main():
    args = parse_args()
    if args.check_cuda:
        return check_cuda()
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise SystemExit(f"마이크에 sounddevice와 PortAudio가 필요합니다. {exc}") from exc
    if args.list_devices:
        print(sd.query_devices())
        return 0

    import stt_vad_stream as stt
    from Vision import face_tracking as vision

    model = stt.load_model(args)
    vision_lifespan = vision.app.router.lifespan_context
    errors = []

    @asynccontextmanager
    async def lifespan(app):
        async with vision.lifespan(app, show_preview=False, lip_history_s=max(30, args.max_seg + 2)):
            stream = app.state.stream
            stream.publish_utterances([])
            segments = queue.SimpleQueue()
            workers = (
                asyncio.create_task(asyncio.to_thread(capture_audio, args, stream, segments, sd, stt)),
                asyncio.create_task(asyncio.to_thread(
                    recognize, args, model, stream, segments, stt)),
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
        vision.app.router.lifespan_context = lifespan
        config = vision.uvicorn.Config(
            vision.app, host=args.host, port=args.port if args.port is not None else vision.PORT,
            workers=1, timeout_graceful_shutdown=5,
        )
        server = vision.uvicorn.Server(config)
        server.run()
    finally:
        vision.app.router.lifespan_context = vision_lifespan
    for error in errors:
        print(f"[통합 실행 오류] {error}", file=sys.stderr)
    return 1 if errors or not server.started else 0


if __name__ == "__main__":
    raise SystemExit(main())
