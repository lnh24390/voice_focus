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
        # 폰트 경로를 생략하면 Windows의 맑은 고딕과 Ubuntu·Jetson의 나눔고딕을 순서대로 찾습니다.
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
    # 현재 줄에 단어를 붙인 뒤 픽셀 너비를 측정해 줄바꿈을 결정합니다.
    for word in text.split():
        combined = f"{line} {word}" if line else word
        if font.getlength(combined) <= width:
            line = combined
            continue
        if line:
            lines.append(line)
        line = ""
        # 단어 하나가 줄보다 길면 한 글자씩 나눠 담습니다.
        for char in word:
            if line and font.getlength(line + char) > width:
                lines.append(line)
                line = ""
            line += char
    if line:
        lines.append(line)
    return lines


def _overlaps(first, second):
    # 두 사각형의 내부가 겹치는지 확인합니다. 경계만 맞닿으면 겹침으로 처리하지 않습니다.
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
    # 화면 가장자리 여백, 인물 박스와 말풍선 사이 간격, 말풍선 내부 여백입니다.
    edge, gap, pad = 6, 16, 12
    background = (26, 23, 21)
    accent = (249, 205, 89)
    people = list(people)
    # 모든 인물 박스를 먼저 등록하고, 배치한 말풍선도 이 목록에 추가합니다.
    occupied = [person["bbox_xyxy"] for person in people]
    # 폰트의 상승부·하강부 높이에 줄 간격을 더합니다.
    line_height = sum(font.getmetrics()) + 3
    max_text_width = min(340, width - 2 * (edge + pad) - 2)
    max_lines = min(3, (height - 2 * (edge + pad)) // line_height)

    for person in people:
        x1, y1, x2, y2 = person["bbox_xyxy"]
        # bbox_xyxy의 오른쪽·아래 끝은 제외 좌표이며, OpenCV 사각형의 끝점은 포함됩니다.
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), accent, 2)
        label = f'ID {person["person_id"]}'
        cv2.putText(frame, label, (x1 + 5, y1 + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, accent, 1, cv2.LINE_AA)

    if max_lines < 1 or max_text_width < font.size:
        return frame

    for person in people:
        # 추적 ID로 자막을 찾고, 빈 문자열이나 공백뿐인 자막은 건너뜁니다.
        text = captions.get(person["person_id"], "").strip()
        if not text:
            continue
        lines = _wrap_text(text, font, max_text_width)
        # 최대 줄 수를 넘으면 마지막 줄에 말줄임표가 들어갈 너비를 확보합니다.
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
        # 좌우 배치의 꼬리를 인물 박스 상단 쪽에 연결하도록 기준점을 잡습니다.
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
        # 오른쪽, 왼쪽, 위, 아래 순으로 말풍선 좌상단과 꼬리 끝점을 확인합니다.
        for left, top, tip in candidates:
            right, bottom = left + box_width, top + box_height
            rect = (left, top, right, bottom)
            # 화면 밖으로 벗어나거나 인물 박스 또는 기존 말풍선 본문과 겹치는 후보는 건너뜁니다.
            if not (edge <= left < right <= width - edge
                    and edge <= top < bottom <= height - edge):
                continue
            if any(_overlaps(rect, other) for other in occupied):
                continue

            # 삼각형 꼬리의 밑변을 말풍선 방향에 맞춰 본문의 가로 또는 세로 테두리에 붙입니다.
            tail_x = max(left + 8, min(tip[0], right - 9))
            tail_y = max(top + 8, min(tip[1], bottom - 9))
            if tip[0] < left or tip[0] >= right:
                side = left if tip[0] < left else right - 1
                tail = [tip, (side, tail_y - 6), (side, tail_y + 6)]
            else:
                side = top if tip[1] < top else bottom - 1
                tail = [tip, (tail_x - 6, side), (tail_x + 6, side)]
            cv2.fillConvexPoly(frame, np.array(tail, dtype=np.int32), background, cv2.LINE_AA)

            # Pillow에서 말풍선 영역만 RGB로 만들어 한글을 그립니다.
            # 완성한 영역을 BGR로 변환한 뒤 OpenCV 프레임에 붙입니다.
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
    # 카메라 없이 재현할 수 있도록 720p 프레임에 가상의 추적 박스와 자막을 지정합니다.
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
    # 프레임을 PNG 바이트로 인코딩한 뒤 지정한 경로에 저장합니다.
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
