"""Five-person manual occlusion / endpoint ID test. No video is saved."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'yolo11s.pt'
TRACKER = 'bytetrack.yaml'  # Can be changed to a custom YAML path
CAMERA = 0
HEAD_FRACTION = 0.45
WINDOW = 'Occlusion Test'
FIELDS = ['timestamp', 'participant', 'target_seconds', 'trial',
          'actual_hidden_seconds', 'hidden_processed_frames',
          'old_id_absent_frames', 'before_id', 'after_id', 'result',
          'after_observation_seconds', 'tracker']


def result_label(before, after):
    return 'NOT_RECOVERED' if after is None else (
        'SAME_ID' if before == after else 'NEW_ID')


def save_row(path, row):
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f'Place yolo11s.pt here: {MODEL}')
    output = ROOT / 'occlusion_results'
    output.mkdir(exist_ok=True)
    csv_path = output / 'occlusion_results.csv'
    yolo = YOLO(str(MODEL))
    cap = cv2.VideoCapture(CAMERA)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open webcam. Close other camera programs.')

    participant, target, trial = 1, 1, 1
    state = 'BEFORE'
    before = None
    hidden_start = visible_start = 0.0
    hidden_seconds = 0.0
    hidden_frames = absent_frames = 0
    boxes_on_screen = []
    status = 'Select P1-P5, duration and trial; click target person.'

    def finish(after):
        nonlocal state, before, status
        row = dict(timestamp=datetime.now().isoformat(timespec='seconds'),
                   participant=f'P{participant}', target_seconds=target,
                   trial=trial, actual_hidden_seconds=round(hidden_seconds, 3),
                   hidden_processed_frames=hidden_frames,
                   old_id_absent_frames=absent_frames, before_id=before,
                   after_id='' if after is None else after,
                   result=result_label(before, after),
                   after_observation_seconds=round(time.monotonic()-visible_start, 3),
                   tracker=TRACKER)
        save_row(csv_path, row)
        status = f"Saved: P{participant} ID {before} -> {after} | {row['result']}"
        print(row, flush=True)
        state, before = 'BEFORE', None

    def on_mouse(event, x, y, flags, param):
        nonlocal state, before, status
        if event != cv2.EVENT_LBUTTONDOWN or state not in ('BEFORE', 'AFTER'):
            return
        hits = [tid for x1,y1,x2,y2,tid in boxes_on_screen
                if x1 <= x <= x2 and y1 <= y <= y2]
        if len(hits) != 1:
            status = 'Click inside ONE unambiguous person box.'
            return
        if state == 'BEFORE':
            before = hits[0]
            state = 'READY'
            status = f'Before ID={before}. Press H when fully hidden.'
        else:
            finish(hits[0])

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            ok, frame = cap.read()
            if not ok:
                print('Camera frame unavailable. Unfinished trial is not saved.')
                break
            h, w = frame.shape[:2]
            result = yolo.track(frame, persist=True, tracker=TRACKER,
                                classes=[0], conf=0.1, imgsz=640,
                                verbose=False)[0]
            boxes = result.boxes
            display = frame.copy()
            boxes_on_screen = []
            crops = {}
            if boxes is not None and boxes.id is not None:
                coords = boxes.xyxy.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist()
                for (x1,y1,x2,y2), tid in zip(coords, ids):
                    x1,y1 = max(0,x1),max(0,y1)
                    x2,y2 = min(w,x2),min(h,y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes_on_screen.append((x1,y1,x2,y2,tid))
                    hy = min(y2, y1 + max(1,int((y2-y1)*HEAD_FRACTION)))
                    crops[tid] = frame[y1:hy,x1:x2].copy()
                    color = (0,220,255) if tid == before else (255,170,70)
                    cv2.rectangle(display,(x1,y1),(x2,y2),color,2)
                    cv2.rectangle(display,(x1,y1),(x2,hy),(0,255,0),2)
                    cv2.putText(display,f'ID {tid}',(x1,max(18,y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)
            if state == 'HIDDEN':
                hidden_frames += 1
                absent_frames += int(before not in {b[4] for b in boxes_on_screen})
            elapsed = time.monotonic()-hidden_start if state == 'HIDDEN' else hidden_seconds
            lines = [f'P{participant} | target {target}s | trial {trial} | {state} | tracked {len(boxes_on_screen)}',
                     f'Old ID: {before} | hidden: {elapsed:.1f}s | frames: {hidden_frames}',
                     status,
                     '1-5: person | A/B/C/D: 1/3/5/10s | T: trial | H: hidden | R: visible',
                     'Click target before/after | N: no ID after 3s | X: cancel | Q: quit']
            for i,line in enumerate(lines):
                pos=(8,22+i*23)
                cv2.putText(display,line,pos,cv2.FONT_HERSHEY_SIMPLEX,0.53,(0,0,0),3)
                cv2.putText(display,line,pos,cv2.FONT_HERSHEY_SIMPLEX,0.53,(255,255,255),1)
            panel = np.zeros((170, 5*160, 3), dtype=np.uint8)
            for i,(tid,crop) in enumerate(sorted(crops.items())[:5]):
                ch,cw=crop.shape[:2]
                scale=min(150/cw,140/ch)
                resized=cv2.resize(crop,(max(1,int(cw*scale)),max(1,int(ch*scale))))
                rh,rw=resized.shape[:2]
                px=i*160+(160-rw)//2
                py=25+(140-rh)//2
                panel[py:py+rh,px:px+rw]=resized
                cv2.putText(panel,f'ID {tid}',(i*160+8,18),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),1)
            cv2.imshow(WINDOW,display)
            cv2.imshow('Tracked Face Crops',panel)
            key=cv2.waitKey(1)&0xFF
            if key in (ord('q'),27):
                break
            if key == ord('x'):
                state,before='BEFORE',None
                status='Trial canceled; click target to begin again.'
            elif state == 'BEFORE':
                if ord('1') <= key <= ord('5'):
                    participant=key-ord('0')
                elif key in (ord('a'),ord('b'),ord('c'),ord('d')):
                    target={ord('a'):1,ord('b'):3,ord('c'):5,ord('d'):10}[key]
                elif key == ord('t'):
                    trial=trial%3+1
            elif state == 'READY' and key == ord('h'):
                hidden_start=time.monotonic()
                hidden_frames=absent_frames=0
                hidden_seconds=0.0
                state='HIDDEN'
                status='Keep target hidden; press R when fully visible again.'
            elif state == 'HIDDEN' and key == ord('r'):
                visible_start=time.monotonic()
                hidden_seconds=visible_start-hidden_start
                state='AFTER'
                status='Click SAME person as soon as ID appears; N after 3s if none.'
            elif state == 'AFTER' and key == ord('n'):
                if time.monotonic()-visible_start >= 3:
                    finish(None)
                else:
                    status='Wait at least 3 seconds after R before using N.'
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f'CSV: {csv_path}')


if __name__ == '__main__':
    main()

