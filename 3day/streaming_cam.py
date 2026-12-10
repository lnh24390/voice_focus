
import cv2
import time
import threading
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

# ==========================================
# Configuration
# ==========================================

CAMERA_ID = 0
WIDTH = 1280
HEIGHT = 720
FPS = 30
JPEG_QUALITY = 80

HOST = "0.0.0.0"
PORT = 8765

# ==========================================
# Camera initialization
# ==========================================

cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("[INFO] Camera connected")
print("[INFO] Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("[INFO] Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("[INFO] Camera FPS:", cap.get(cv2.CAP_PROP_FPS))

latest_frame = None
frame_id = 0

condition = threading.Condition()
stop_event = threading.Event()

# ==========================================
# Camera capture thread
# ==========================================

def capture_frames():
    global latest_frame, frame_id

    frame_count = 0
    measured_fps = 0.0
    start_time = time.monotonic()

    while not stop_event.is_set():

        ret, frame = cap.read()

        if not ret:
            print("[WARNING] Frame capture failed")
            time.sleep(0.1)
            continue

        frame_count += 1
        elapsed = time.monotonic() - start_time

        if elapsed >= 1.0:
            measured_fps = frame_count / elapsed

            print(f"[INFO] FPS: {measured_fps:.2f}")

            frame_count = 0
            start_time = time.monotonic()

        height, width = frame.shape[:2]

        cv2.putText(
            frame,
            "Jetson Webcam Streaming Test",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {measured_fps:.2f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Resolution: {width} x {height}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if not success:
            continue

        with condition:
            latest_frame = encoded.tobytes()
            frame_id += 1
            condition.notify_all()


# ==========================================
# HTTP streaming server
# ==========================================

class StreamingHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/":

            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <meta name="viewport"
                      content="width=device-width, initial-scale=1">
                <title>Jetson Webcam Test</title>
                <style>
                    body {
                        background: #111827;
                        color: white;
                        font-family: Arial, sans-serif;
                        text-align: center;
                        margin: 20px;
                    }
                    img {
                        width: 95%;
                        max-width: 1280px;
                        border: 2px solid #76b900;
                        border-radius: 8px;
                    }
                    h1 {
                        color: #76b900;
                    }
                </style>
            </head>
            <body>
                <h1>Jetson Orin Nano</h1>
                <h2>Real-time Webcam Streaming</h2>
                <img src="/stream">
                <p>OpenCV | V4L2 | MJPEG</p>
            </body>
            </html>
            """

            data = html.encode("utf-8")

            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/stream":

            self.send_response(200)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            last_frame_id = -1

            try:
                while not stop_event.is_set():

                    with condition:
                        condition.wait_for(
                            lambda: (
                                stop_event.is_set()
                                or (
                                    latest_frame is not None
                                    and frame_id != last_frame_id
                                )
                            )
                        )

                        if stop_event.is_set():
                            break

                        frame = latest_frame
                        last_frame_id = frame_id

                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(
                        b"Content-Type: image/jpeg\r\n"
                    )
                    self.wfile.write(
                        f"Content-Length: {len(frame)}\r\n\r\n"
                        .encode()
                    )
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()

            except (
                BrokenPipeError,
                ConnectionResetError,
                OSError
            ):
                print("[INFO] Client disconnected")

        else:
            self.send_error(404)


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    server = None

    camera_thread = threading.Thread(
        target=capture_frames,
        daemon=True
    )

    try:
        server = ThreadingHTTPServer(
            (HOST, PORT),
            StreamingHandler
        )

        camera_thread.start()

        print(f"[INFO] Server started: {HOST}:{PORT}")
        print(f"[INFO] Local URL: http://localhost:{PORT}")
        print("[INFO] Press Ctrl+C to stop")

        server.serve_forever()

    except KeyboardInterrupt:
        print("\n[INFO] Stopping server")

    finally:
        stop_event.set()

        with condition:
            condition.notify_all()

        if server is not None:
            server.server_close()

        if camera_thread.is_alive():
            camera_thread.join()

        cap.release()

        print("[INFO] Camera released")
        print("[INFO] Server terminated")
