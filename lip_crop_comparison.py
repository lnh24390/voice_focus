"""Paired five-person full-frame vs YOLO head-ROI lip landmark experiment.
No images/video or landmark coordinates are written to disk.
Run with python lip_crop_comparison.py from the existing PyCharm project.
"""
import csv
import math
import time
from pathlib import Path
from datetime import datetime
from contextlib import ExitStack
import cv2
import mediapipe as mp
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
N = 5
SECONDS = 20
CAMERA = 0
WIDTH, HEIGHT = 1280, 720
HEAD_FRACTION = 0.45
PADDING = 0.08
LIPS = (0,13,14,17,37,39,40,61,78,80,81,82,84,87,88,91,95,146,178,181,185,191,267,269,270,291,308,310,311,312,314,317,318,321,324,375,402,405,409,415)


def slot_of(x):
    return min(N-1, int(x*N)) if math.isfinite(x) and 0 <= x <= 1 else None


def valid_lips(face):
    return len(face) > max(LIPS) and all(
        math.isfinite(face[i].x) and math.isfinite(face[i].y)
        and 0 <= face[i].x <= 1 and 0 <= face[i].y <= 1 for i in LIPS)


def create_landmarker(n):
    v = mp.tasks.vision
    return v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'face_landmarker.task')),
        running_mode=v.RunningMode.IMAGE, num_faces=n,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5))


def infer(model, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks


def full_method(frame, model):
    h,w = frame.shape[:2]
    slots = [[] for _ in range(N)]
    for face in infer(model, frame):
        s = slot_of(face[1].x) if len(face)>1 else None
        if s is not None: slots[s].append(face)
    states, points = [], []
    for faces in slots:
        if len(faces)!=1:
            states.append('COLLISION' if faces else 'MISSING'); continue
        face = faces[0]
        if not valid_lips(face): states.append('INVALID'); continue
        states.append('OK')
        points.extend((min(w-1,int(face[j].x*w)),min(h-1,int(face[j].y*h))) for j in LIPS)
    return states, points, []


def head_roi(box, w, h):
    x1,y1,x2,y2 = box
    bw,bh = x2-x1,y2-y1
    if bw<=0 or bh<=0: return None
    a=max(0,int(x1-bw*PADDING)); b=max(0,int(y1-bh*PADDING))
    c=min(w,math.ceil(x2+bw*PADDING)); d=min(h,math.ceil(y1+bh*HEAD_FRACTION))
    return (a,b,c,d) if c-a>=8 and d-b>=8 else None


def crop_method(frame, yolo, model):
    h,w = frame.shape[:2]
    res = yolo.predict(frame, classes=[0], conf=0.25, imgsz=640, verbose=False, max_det=15)[0]
    slots=[[] for _ in range(N)]
    for box in res.boxes.xyxy.cpu().tolist():
        s=slot_of((box[0]+box[2])/(2*w))
        roi=head_roi(box,w,h)
        if s is not None and roi is not None: slots[s].append(roi)
    states,points,rects=[],[],[]
    for s, candidates in enumerate(slots):
        rects.extend(candidates)
        if len(candidates)!=1:
            states.append('COLLISION' if candidates else 'NO_PERSON'); continue
        a,b,c,d=candidates[0]
        faces=infer(model,frame[b:d,a:c])
        if not faces: states.append('MISSING'); continue
        face=faces[0]
        if not valid_lips(face) or not math.isfinite(face[1].x):
            states.append('INVALID'); continue
        # Transform crop-local normalized coordinates back to the full frame.
        if slot_of((a+face[1].x*(c-a))/w)!=s:
            states.append('SLOT_MISMATCH'); continue
        states.append('OK')
        points.extend((min(c-1,a+int(face[j].x*(c-a))),min(d-1,b+int(face[j].y*(d-b)))) for j in LIPS)
    return states,points,rects


def timed(fn,*args):
    start=time.perf_counter()
    result=fn(*args)
    return result,(time.perf_counter()-start)*1000


def draw(frame,result,title):
    image=frame.copy(); h,w=image.shape[:2]
    states,points,rects=result
    for a,b,c,d in rects: cv2.rectangle(image,(a,b),(c-1,d-1),(255,160,0),1)
    for p in points: cv2.circle(image,p,2,(0,255,0),-1)
    for i,s in enumerate(states):
        x=int(i*w/N)
        if i: cv2.line(image,(x,0),(x,h),(190,190,190),1)
        cv2.putText(image,f'P{i+1}: {s}',(x+4,60),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0) if s=='OK' else (0,0,255),1)
    cv2.putText(image,title,(10,27),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
    return image


def write_csv(path, rows, append=False):
    if not rows: return
    new=not append or not path.exists() or path.stat().st_size==0
    with path.open('a' if append else 'w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        if new: wr.writeheader()
        wr.writerows(rows)


def summarize(rows, meta, duration, complete):
    output=[]; total=len(rows)
    for p in [f'P{i+1}' for i in range(N)]+['ALL_5']:
        def good(r,m):
            return all(r[f'{m}_P{i+1}']=='OK' for i in range(N)) if p=='ALL_5' else r[f'{m}_{p}']=='OK'
        a=sum(good(r,'A') for r in rows); b=sum(good(r,'B') for r in rows)
        am=sum(r['A_ms'] for r in rows)/total if total else 0
        bm=sum(r['B_ms'] for r in rows)/total if total else 0
        output.append(dict(**meta, participant=p, complete=int(complete),duration_s=round(duration,3),total_frames=total,
            A_valid_frames=a,B_valid_frames=b,A_retention_pct=round(100*a/total,2) if total else '',
            B_retention_pct=round(100*b/total,2) if total else '',delta_pp=round(100*(b-a)/total,2) if total else '',
            A_mean_ms=round(am,2) if total else '', B_mean_ms=round(bm,2) if total else '',
            A_est_processing_fps=round(1000/am,2) if am else '',B_est_processing_fps=round(1000/bm,2) if bm else '',
            paired_actual_fps=round(total/duration,2) if duration else ''))
    return output


def main():
    for name in ['face_landmarker.task','yolo11s.pt']:
        if not (ROOT/name).is_file(): raise FileNotFoundError(f'Place {name} next to this script.')
    distance=float(input('Distance (m): ')); trial=int(input('Trial number (1-3): '))
    if not math.isfinite(distance) or distance<=0 or trial<1: raise ValueError('Invalid distance or trial.')
    yolo=YOLO(str(ROOT/'yolo11s.pt'))
    cap=cv2.VideoCapture(CAMERA)
    rows=[]; start=None; end=None; complete=False; w=h=0
    run_id=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open webcam. Close other camera programs.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,WIDTH); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,HEIGHT)
        with ExitStack() as stack:
            full=stack.enter_context(create_landmarker(N)); crop=stack.enter_context(create_landmarker(1))
            print('Align one person per column. S starts; Q quits. Both methods run on each frame.')
            while True:
                if start is not None and time.perf_counter()-start>=SECONDS:
                    complete=True; end=time.perf_counter(); break
                ok,frame=cap.read()
                if not ok: print('Camera read failed.'); break
                frame=cv2.flip(frame,1); h,w=frame.shape[:2]
                captured=time.perf_counter()
                # Alternate execution order to reduce systematic timing bias.
                if len(rows)%2==0:
                    A,ams=timed(full_method,frame,full); B,bms=timed(crop_method,frame,yolo,crop)
                else:
                    B,bms=timed(crop_method,frame,yolo,crop); A,ams=timed(full_method,frame,full)
                now=time.perf_counter()
                if start is not None and captured-start<SECONDS:
                    row=dict(run_id=run_id,distance_m=distance,trial=trial,frame=len(rows)+1,elapsed_s=round(captured-start,4),A_ms=round(ams,4),B_ms=round(bms,4))
                    for m,r in [('A',A),('B',B)]:
                        row.update({f'{m}_P{i+1}':s for i,s in enumerate(r[0])})
                        row[f'{m}_all5']=int(all(s=='OK' for s in r[0]))
                    rows.append(row)
                label='S: Start | Q: Quit' if start is None else f'{distance:g}m T{trial} | {max(0,SECONDS-(now-start)):.1f}s | {len(rows)} pairs'
                aa=draw(frame,A,'A: FULL FRAME'); bb=draw(frame,B,'B: YOLO HEAD ROI')
                for view,ms in [(aa,ams),(bb,bms)]:
                    cv2.putText(view,f'{ms:.0f} ms | {label}',(10,h-15),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
                scale=min(1,1400/(2*w)); size=(max(1,int(w*scale)),max(1,int(h*scale)))
                cv2.imshow('5-person paired lip comparison',cv2.hconcat([cv2.resize(aa,size),cv2.resize(bb,size)]))
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('s') and start is None: start=time.perf_counter()
    finally:
        if end is None: end=time.perf_counter()
        cap.release(); cv2.destroyAllWindows()
        if start is not None:
            duration=max(0,end-start)
            out=ROOT/'lip_compare_results'; out.mkdir(exist_ok=True)
            meta=dict(run_id=run_id,distance_m=distance,trial=trial,width=w,height=h,mode='IMAGE',head_fraction=HEAD_FRACTION)
            write_csv(out/f'frames_{run_id}.csv',rows)
            summary=summarize(rows,meta,duration,complete)
            write_csv(out/'comparison_summary.csv',summary,append=True)
            for r in summary: print(r['participant'], 'A:',r['A_retention_pct'],'B:',r['B_retention_pct'],'delta pp:',r['delta_pp'])
            print('Complete:',complete,'Paired frames:',len(rows),'Results:',out)


if __name__=='__main__': main()


import cv2
from ultralytics import YOLO

# YOLO11 소형 모델 불러오기
yolo = YOLO("yolo11s.pt")

# 웹캠 연결
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while cap.isOpened():

    # 웹캠 영상 가져오기
    ret, frame = cap.read()

    if not ret:
        break

    # YOLO 사람 탐지
    results = yolo.predict(
        frame,
        classes=[0],
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    # 탐지된 사람별 영역 추출
    for box in results[0].boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # 사람 영역의 상단 45% 추출
        head_y2 = y1 + int((y2 - y1) * 0.45)

        # 영상 범위 제한
        h, w = frame.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, head_y2 = max(0, y1), min(h, head_y2)

        # 얼굴 후보 영역 표시
        if x2 > x1 and head_y2 > y1:
            face_crop = frame[y1:head_y2, x1:x2]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, head_y2),
                (0, 255, 0),
                2
            )

    cv2.imshow("YOLO Face Crop Test", frame)

    # Q 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

HEAD_FRACTION = 0.45
PADDING = 0.08