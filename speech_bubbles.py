"""Draw Korean speech bubbles on OpenCV BGR frames and run a three-person demo."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_korean_font(font_path=None, size=26):
    """Load once and reuse the returned font across frames."""
    if font_path is None:
        windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        candidates = (
            windows_fonts / "malgunbd.ttf",
            windows_fonts / "malgun.ttf",
            Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
        )
        font_path = next((path for path in candidates if path.is_file()), None)
        if font_path is None:
            raise FileNotFoundError("Korean font required: pass --font or install fonts-nanum.")
    return ImageFont.truetype(str(font_path), size)


def _wrap_text(text, font, width):
    lines = []
    line = ""
    for word in text.split():
        combined = f"{line} {word}" if line else word
        if font.getlength(combined) <= width:
            line = combined
            continue
        if line:
            lines.append(line)
        line = ""
        # Korean text can contain long runs without spaces.
        for char in word:
            if line and font.getlength(line + char) > width:
                lines.append(line)
                line = ""
            line += char
    if line:
        lines.append(line)
    return lines


def _overlaps(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    return x1 < a2 and a1 < x2 and y1 < b2 and b1 < y2


def draw_speech_bubbles(frame, people, captions, font):
    """Draw boxes and captions in place and return the BGR frame.

    people: vision.frame["people"], with person_id and bbox_xyxy entries.
    captions: mapping from integer person_id to caption string.
    A bubble is skipped when no clear placement fits inside the frame.
    """
    height, width = frame.shape[:2]
    edge, gap, pad = 6, 16, 12
    background = (26, 23, 21)
    accent = (249, 205, 89)
    people = list(people)
    occupied = [person["bbox_xyxy"] for person in people]
    line_height = sum(font.getmetrics()) + 3
    max_text_width = min(340, width - 2 * (edge + pad) - 2)
    max_lines = min(3, (height - 2 * (edge + pad)) // line_height)

    for person in people:
        x1, y1, x2, y2 = person["bbox_xyxy"]
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), accent, 2)
        label = f'ID {person["person_id"]}'
        cv2.putText(frame, label, (x1 + 5, y1 + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, accent, 1, cv2.LINE_AA)

    if max_lines < 1 or max_text_width < font.size:
        return frame

    for person in people:
        text = captions.get(person["person_id"], "").strip()
        if not text:
            continue
        lines = _wrap_text(text, font, max_text_width)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last_line = lines[-1]
            while last_line and font.getlength(last_line + "…") > max_text_width:
                last_line = last_line[:-1]
            lines[-1] = last_line.rstrip() + "…"
        text_width = max(font.getlength(line) for line in lines)
        box_width = int(np.ceil(text_width)) + 2 * pad + 2
        box_height = len(lines) * line_height + 2 * pad
        x1, y1, x2, y2 = person["bbox_xyxy"]
        anchor_y = y1 + min(70, (y2 - y1) // 3)
        anchor_x = (x1 + x2) // 2
        side_y = max(edge, min(anchor_y - box_height // 2, height - edge - box_height))
        center_x = max(edge, min(anchor_x - box_width // 2, width - edge - box_width))
        candidates = (
            (x2 + gap, side_y, (x2 - 1, anchor_y)),
            (x1 - gap - box_width, side_y, (x1, anchor_y)),
            (center_x, y1 - gap - box_height, (anchor_x, y1)),
            (center_x, y2 + gap, (anchor_x, y2 - 1)),
        )
        for left, top, tip in candidates:
            right, bottom = left + box_width, top + box_height
            rect = (left, top, right, bottom)
            if not (edge <= left < right <= width - edge
                    and edge <= top < bottom <= height - edge):
                continue
            if any(_overlaps(rect, other) for other in occupied):
                continue

            tail_x = max(left + 8, min(tip[0], right - 9))
            tail_y = max(top + 8, min(tip[1], bottom - 9))
            if tip[0] < left or tip[0] >= right:
                side = left if tip[0] < left else right - 1
                tail = [tip, (side, tail_y - 6), (side, tail_y + 6)]
            else:
                side = top if tip[1] < top else bottom - 1
                tail = [tip, (tail_x - 6, side), (tail_x + 6, side)]
            cv2.fillConvexPoly(frame, np.array(tail, dtype=np.int32), background, cv2.LINE_AA)

            # Convert only the bubble patch between OpenCV and Pillow.
            patch = Image.new("RGB", (box_width, box_height), background[::-1])
            draw = ImageDraw.Draw(patch)
            for index, line in enumerate(lines):
                draw.text((pad, pad + index * line_height), line,
                          font=font, fill=(255, 255, 255))
            frame[top:bottom, left:right] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
            occupied.append(rect)
            break
    return frame


def make_demo_frame(font):
    """Render three synthetic tracks and three independent captions."""
    frame = np.full((720, 1280, 3), (63, 54, 48), dtype=np.uint8)
    people = [
        {"person_id": 1, "bbox_xyxy": [70, 185, 240, 415]},
        {"person_id": 2, "bbox_xyxy": [467, 265, 637, 495]},
        {"person_id": 3, "bbox_xyxy": [855, 345, 1025, 575]},
    ]
    captions = {
        1: "마이크 테스트",
        2: "안녕하세요",
        3: "지금부터 발표를 시작하겠습니다",
    }
    for person in people:
        x1, y1, x2, y2 = person["bbox_xyxy"]
        center = (x1 + x2) // 2
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (83, 72, 64), -1)
        cv2.ellipse(frame, (center, y1 + 150), (62, 44), 0, 0, 360,
                    (139, 118, 101), -1, cv2.LINE_AA)
        cv2.circle(frame, (center, y1 + 72), 36, (202, 187, 171), -1, cv2.LINE_AA)
    return draw_speech_bubbles(frame, people, captions, font)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Korean TTF or TTC font path")
    parser.add_argument("--output", type=Path, default=Path("speech_bubbles_demo.png"))
    parser.add_argument("--show", action="store_true", help="Also open an OpenCV window")
    args = parser.parse_args()

    font = load_korean_font(args.font)
    frame = make_demo_frame(font)
    ok, png = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("Could not encode the demo frame as PNG.")
    args.output.write_bytes(png.tobytes())
    print(f"{args.output} ({font.getname()[0]}, {font.size}px)")

    if args.show:
        cv2.imshow("Voice Focus", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
