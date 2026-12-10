"""Match finalized STT segments to mouth motion on the shared session clock.

Run from the repository root:
    python speaker_matching.py docs/voice_focus_examples.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def match_speaker(vision_frames, segment, *, max_frame_ms=50):
    """Return {"person_id": int or None, "text": str} for a final stt.segment.

    A frame's mouth state covers the time from capture to the next frame,
    capped at max_frame_ms to avoid counting camera gaps as continuous motion.
    An isolated or last frame is held for at most max_frame_ms.
    """
    if max_frame_ms <= 0:
        raise ValueError("max_frame_ms must be positive")

    # 확정 발화의 시작·종료 시각을 읽고 유효한 시간 구간인지 확인합니다.
    start_ms = segment["start_ms"]
    end_ms = segment["end_ms"]
    if segment["is_final"] is not True or end_ms is None or end_ms <= start_ms:
        raise ValueError("Expected a finalized STT segment with a positive duration")

    session_id = segment["session_id"]
    # 같은 세션의 프레임을 촬영 순서로 정렬합니다. 발화 직전 프레임도
    # 입 움직임 상태가 발화 시작까지 이어질 수 있으므로 포함합니다.
    frames = sorted(
        (
            frame
            for frame in vision_frames
            if frame["session_id"] == session_id
            and start_ms - max_frame_ms < frame["capture_ms"] < end_ms
        ),
        key=lambda frame: frame["capture_ms"],
    )

    # 인물별로 발화와 입 움직임이 겹친 시간을 밀리초 단위로 누적합니다.
    overlap_by_person = defaultdict(int)
    for index, frame in enumerate(frames):
        capture_ms = frame["capture_ms"]
        # 프레임의 상태는 다음 프레임까지 적용합니다. 영상이 끊긴 경우를
        # 고려해 한 프레임의 상태를 최대 max_frame_ms(기본 50ms)까지만 적용합니다.
        frame_end_ms = capture_ms + max_frame_ms
        if index + 1 < len(frames):
            frame_end_ms = min(frame_end_ms, frames[index + 1]["capture_ms"])

        # 두 구간 중 더 늦은 시작 시각과 더 이른 종료 시각의 차이가 겹친 시간입니다.
        # 한 구간의 끝과 다른 구간의 시작이 같으면 겹친 시간은 0ms입니다.
        overlap_ms = min(end_ms, frame_end_ms) - max(start_ms, capture_ms)
        if overlap_ms <= 0:
            continue
        # true만 합산합니다. false는 움직임 없음, null은 판단 불가입니다.
        for person in frame["people"]:
            if person["mouth_moving"] is True:
                overlap_by_person[person["person_id"]] += overlap_ms

    # 최고 점수가 한 명에게만 있으면 그 ID를 반환합니다. 동률이거나
    # 집계된 움직임이 없으면 화자 ID를 None으로 반환합니다.
    best_overlap_ms = max(overlap_by_person.values(), default=0)
    winners = [
        person_id
        for person_id, overlap_ms in overlap_by_person.items()
        if overlap_ms == best_overlap_ms
    ]
    return {
        "person_id": winners[0] if len(winners) == 1 else None,
        "text": segment["text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="JSON array of Voice Focus messages")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig") as input_file:
        messages = json.load(input_file)
    # 전체 비전 프레임 이력을 뽑아 같은 세션의 확정 발화와 비교합니다.
    vision_frames = [message for message in messages if message["type"] == "vision.frame"]

    # 발화 한 건마다 인물 ID와 한글 텍스트를 JSON 한 줄로 출력합니다.
    for message in messages:
        if message["type"] == "stt.segment" and message["is_final"] is True:
            print(json.dumps(match_speaker(vision_frames, message), ensure_ascii=False))


if __name__ == "__main__":
    main()
