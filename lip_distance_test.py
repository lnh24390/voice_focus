import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'face_landmarker.task'
N = 5
SECONDS = 20
CAMERA = 0
LIPS = (0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415)


def append_rows(path, fields, rows):
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def valid_lips(face):
    return len(face) > max(LIPS) and all(
        math.isfinite(face[i].x) and math.isfinite(face[i].y)
        and 0 <= face[i].x <= 1 and 0 <= face[i].y <= 1
        for i in LIPS
    )


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f'Place face_landmarker.task next to this script: {MODEL}')
    distance = float(input('Distance in meters (e.g. 1.5): '))
    trial = int(input('Trial number (1-3): '))
    if not math.isfinite(distance) or distance <= 0 or trial < 1:
        raise ValueError('Enter a positive distance and trial number.')
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = ROOT / 'lip_results'
    out.mkdir(exist_ok=True)
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=N,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(CAMERA)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open camera. Close YOLO or other camera apps.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    start = None
    end = None
    complete = False
    last_ts = -1
    frames = []
    hits = [0] * N
    detected = [0] * N
    all_five = 0
    width = height = 0
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as model:
            while True:
                if start is not None and time.monotonic() - start >= SECONDS:
                    complete = True
                    end = time.monotonic()
                    break
                ok, frame = cap.read()
                if not ok:
                    print('Camera read failed.')
                    break
                h, w = frame.shape[:2]
                height, width = h, w
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                stamp = max(time.monotonic_ns() // 1_000_000, last_ts + 1)
                last_ts = stamp
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = model.detect_for_video(img, stamp)
                slots = [[] for _ in range(N)]
                for face in result.face_landmarks:
                    if len(face) > 1 and math.isfinite(face[1].x) and 0 <= face[1].x <= 1:
                        slot = min(N - 1, int(face[1].x * N))
                        slots[slot].append(face)
                statuses = []
                for i, faces in enumerate(slots):
                    if len(faces) == 0:
                        status = 'MISSING'
                    elif len(faces) > 1:
                        status = 'COLLISION'
                    elif not valid_lips(faces[0]):
                        status = 'INVALID'
                    else:
                        status = 'OK'
                        for j in LIPS:
                            p = faces[0][j]
                            cv2.circle(frame, (int(p.x * (w-1)), int(p.y * (h-1))), 2, (0,255,0), -1)
                    statuses.append(status)
                    x = int(i*w/N)
                    if i:
                        cv2.line(frame, (x,0), (x,h), (200,200,200), 1)
                    color = (0,255,0) if status == 'OK' else (0,0,255)
                    cv2.putText(frame, f'P{i+1}: {status}', (x+5, 62), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)
                now = time.monotonic()
                if start is not None and now - start < SECONDS:
                    elapsed = now - start
                    row = {'run_id': run_id, 'distance_m': distance, 'trial': trial,
                           'frame': len(frames)+1, 'elapsed_s': round(elapsed, 4),
                           'detected_faces': len(result.face_landmarks)}
                    for i, status in enumerate(statuses):
                        row[f'P{i+1}'] = status
                        hits[i] += int(status == 'OK')
                        detected[i] += int(status in ('OK', 'INVALID'))
                    simultaneous = int(all(s == 'OK' for s in statuses))
                    row['all_five_ok'] = simultaneous
                    all_five += simultaneous
                    frames.append(row)
                if start is None:
                    title = 'Align one face per column. S: start / Q: quit'
                else:
                    title = f'{distance:g}m | Trial {trial} | {max(0, SECONDS-(now-start)):.1f}s left | Frames: {len(frames)}'
                cv2.putText(frame, title, (10,27), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,255,255), 2)
                cv2.imshow('5-person lip distance test', frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('s') and start is None:
                    if all(s == 'OK' for s in statuses):
                        start = time.monotonic()
                    else:
                        print('Starting with missing/invalid slots. Check seating and record the reason.')
                        start = time.monotonic()
    finally:
        if end is None:
            end = time.monotonic()
        cap.release()
        cv2.destroyAllWindows()
        if start is not None:
            duration = min(SECONDS, max(0, end-start))
            total = len(frames)
            frame_fields = ['run_id','distance_m','trial','frame','elapsed_s','detected_faces'] + [f'P{i+1}' for i in range(N)] + ['all_five_ok']
            append_rows(out / f'frames_{run_id}.csv', frame_fields, frames)
            summary = []
            for i in range(N+1):
                count = hits[i] if i < N else all_five
                summary.append(dict(run_id=run_id, distance_m=distance, trial=trial,
                    participant=f'P{i+1}' if i < N else 'ALL_5', complete=int(complete),
                    duration_s=round(duration,3), width=width, height=height,
                    total_frames=total, valid_frames=count,
                    detected_frames=detected[i] if i < N else '',
                    retention_pct=round(100*count/total,2) if total else '',
                    processed_fps=round(total/duration,2) if duration else ''))
            append_rows(out/'summary.csv', list(summary[0]), summary)
            print('\nComplete:', complete, '| Processed frames:', total)
            for r in summary:
                print(r['participant'], 'retention:', r['retention_pct'], '%')
            print('CSV saved in:', out)


if __name__ == '__main__':
    main()

num_faces=5,
min_face_detection_confidence=0.5,
min_face_presence_confidence=0.5,
min_tracking_confidence=0.5

LIPS = [
    0, 13, 14, 17, 37, 39, 40, 61,
    78, 80, 81, 82, 84, 87, 88, 91,
    95, 146, 178, 181, 185, 191,
    267, 269, 270, 291, 308, 310,
    311, 312, 314, 317, 318, 321,
    324, 375, 402, 405, 409, 415
]