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

    start_ms = segment["start_ms"]
    end_ms = segment["end_ms"]
    if segment["is_final"] is not True or end_ms is None or end_ms <= start_ms:
        raise ValueError("Expected a finalized STT segment with a positive duration")

    session_id = segment["session_id"]
    frames = sorted(
        (
            frame
            for frame in vision_frames
            if frame["session_id"] == session_id
            and start_ms - max_frame_ms < frame["capture_ms"] < end_ms
        ),
        key=lambda frame: frame["capture_ms"],
    )

    overlap_by_person = defaultdict(int)
    for index, frame in enumerate(frames):
        capture_ms = frame["capture_ms"]
        frame_end_ms = capture_ms + max_frame_ms
        if index + 1 < len(frames):
            frame_end_ms = min(frame_end_ms, frames[index + 1]["capture_ms"])

        # Both time ranges are half-open, so touching boundaries add zero.
        overlap_ms = min(end_ms, frame_end_ms) - max(start_ms, capture_ms)
        if overlap_ms <= 0:
            continue
        for person in frame["people"]:
            if person["mouth_moving"] is True:
                overlap_by_person[person["person_id"]] += overlap_ms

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
    vision_frames = [message for message in messages if message["type"] == "vision.frame"]

    for message in messages:
        if message["type"] == "stt.segment" and message["is_final"] is True:
            print(json.dumps(match_speaker(vision_frames, message), ensure_ascii=False))


if __name__ == "__main__":
    main()
