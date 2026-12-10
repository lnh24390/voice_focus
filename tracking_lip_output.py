"""5-person tracking / crop / nullable lip data integration test.
Left click a person: mouth visible (operator label).
Right click: mouth blocked. Middle click: unknown. U: reset all labels.
This is NOT an automatic mouth-occlusion classifier.
"""
import json

data = {
    "track_id": 3,
    "person_xyxy": [400, 100, 650, 700],
    "face_xyxy": [380, 80, 670, 390],
    "mouth_visible": False,
    "lip_landmarks": None,
    "mar": None
}

print(json.dumps(data))

import argparse
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIPS = (0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87,
        88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
        308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415)


def crop_face(frame, box, head_ratio=0.45, padding=0.08):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None, None
    pad = (x2 - x1) * padding
    fx1 = max(0, math.floor(x1 - pad))
    fy1 = max(0, math.floor(y1 - pad))
    fx2 = min(w, math.ceil(x2 + pad))
    fy2 = min(h, math.ceil(y1 + (y2-y1)*head_ratio + pad))
    if fx2 <= fx1 or fy2 <= fy1:
        return None, None
    return frame[fy1:fy2, fx1:fx2].copy(), [fx1, fy1, fx2, fy2]


def make_record(track_id, person_xyxy=None, face_xyxy=None,
                mouth_visible=None, landmarks=None):
    record = dict(track_id=int(track_id), person_xyxy=person_xyxy,
                  face_xyxy=face_xyxy, mouth_visible=mouth_visible,
                  lip_landmarks=None, mar=None, status='visibility_unknown')
    if person_xyxy is None:
        record.update(mouth_visible=None, status='track_missing')
    elif face_xyxy is None:
        record.update(mouth_visible=None, status='invalid_crop')
    elif mouth_visible is False:
        record['status'] = 'mouth_occluded_manual'
    elif landmarks is None:
        record['status'] = 'landmarks_unavailable'
    elif mouth_visible is True:
        width = math.dist(landmarks[61], landmarks[291])
        if width < 2:
            record['status'] = 'landmarks_unavailable'
        else:
            record.update(lip_landmarks={str(k): list(v) for k,v in landmarks.items()},
                          mar=math.dist(landmarks[13], landmarks[14])/width,
                          status='ok_manual_visible')
    return record


def lip_points(result, crop_box):
    if len(result.face_landmarks) != 1:
        return None
    face = result.face_landmarks[0]
    if len(face) <= max(LIPS):
        return None
    x1,y1,x2,y2 = crop_box
    points = {}
    for i in LIPS:
        p = face[i]
        if not (math.isfinite(p.x) and math.isfinite(p.y)
                and 0 <= p.x < 1 and 0 <= p.y < 1):
            return None
        points[i] = (x1 + p.x*(x2-x1), y1 + p.y*(y2-y1))
    return points


def main():
    import cv2
    import mediapipe as mp
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-jsonl', action='store_true')
    args = parser.parse_args()
    for name in ('yolo11s.pt', 'face_landmarker.task'):
        if not (ROOT/name).is_file():
            raise FileNotFoundError(f'Place {name} next to this script: {ROOT}')
    yolo = YOLO(str(ROOT/'yolo11s.pt'))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'face_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=2,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    labels = {}
    known = set()
    displayed_boxes = {}
    window = 'Tracking and nullable lip test'
    def on_mouse(event,x,y,flags,param):
        if event not in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN,cv2.EVENT_MBUTTONDOWN):
            return
        hits = [i for i,b in displayed_boxes.items() if b[0]<=x<b[2] and b[1]<=y<b[3]]
        if len(hits)==1:
            labels[hits[0]] = {cv2.EVENT_LBUTTONDOWN:True, cv2.EVENT_RBUTTONDOWN:False,
                              cv2.EVENT_MBUTTONDOWN:None}[event]
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    log = None
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam')
        if args.save_jsonl:
            log = (ROOT/f'lip_output_{time.time_ns()}.jsonl').open('w',encoding='utf-8')
            print('Saving:', log.name)
        cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window,on_mouse)
        frame_id=0
        last_print=0.0
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                capture_ns = time.monotonic_ns()
                capture_unix_ms = time.time_ns()//1_000_000
                frame_id += 1
                h,w = frame.shape[:2]
                display = frame.copy()
                result = yolo.track(frame,persist=True,tracker='bytetrack.yaml',classes=[0],
                                    conf=0.1,imgsz=640,verbose=False)[0]
                boxes = result.boxes
                people = {}
                if boxes is not None and boxes.id is not None:
                    for i,b in zip(boxes.id.int().cpu().tolist(),boxes.xyxy.cpu().tolist()):
                        people[int(i)] = [float(x) for x in b]
                for i in known-people.keys():
                    labels.pop(i,None)  # require new confirmation on return
                known.update(people)
                records=[]
                displayed_boxes.clear()
                for i,box in sorted(people.items()):
                    crop, roi = crop_face(frame,box)
                    displayed_boxes[i]=box
                    label = labels.get(i)
                    points=None
                    if crop is not None and label is not False and min(crop.shape[:2])>=32:
                        rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
                        image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                        points=lip_points(landmarker.detect(image),roi)
                        if points is None:
                            labels.pop(i,None)
                            label=None
                    row=make_record(i,box,roi,label,points)
                    records.append(row)
                    color=(0,200,0) if row['status']=='ok_manual_visible' else (0,180,255)
                    x1,y1,x2,y2=map(int,box)
                    cv2.rectangle(display,(x1,y1),(x2,y2),color,2)
                    if roi:
                        a,b,c,d=roi
                        cv2.rectangle(display,(a,b),(c-1,d-1),(255,180,0),1)
                    cv2.putText(display,f"ID {i}: {row['status']}",(max(0,x1),max(22,y1-7)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.48,color,2)
                    if row['lip_landmarks'] is not None:
                        for x,y in row['lip_landmarks'].values():
                            cv2.circle(display,(int(x),int(y)),2,color,-1)
                for i in sorted(known-people.keys()):
                    records.append(make_record(i))
                packet=dict(frame_id=frame_id,timestamp_monotonic_ns=capture_ns,
                            timestamp_unix_ms=capture_unix_ms,frame_width=w,frame_height=h,
                            people=records)
                line=json.dumps(packet,allow_nan=False,separators=(',',':'))
                if log:
                    log.write(line+'\n')
                if time.monotonic()-last_print>=1:
                    print(line,flush=True)
                    last_print=time.monotonic()
                cv2.putText(display,f'Tracked: {len(people)}/5 | Left=visible Right=blocked U=reset Q=quit',
                            (8, min(h-5,22)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2)
                cv2.imshow(window,display)
                key=cv2.waitKey(1)&0xFF
                if key in (ord('q'),27): break
                if key==ord('u'): labels.clear()
    finally:
        if log: log.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()