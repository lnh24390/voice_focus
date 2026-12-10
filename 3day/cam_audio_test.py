
import cv2
import numpy as np
import sounddevice as sd
import threading
import queue
import socket
import time
import json

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

# ==========================================
# Configuration
# ==========================================

HOST = "0.0.0.0"
PORT = 8765

CAMERA_ID = 0
WIDTH = 1280
HEIGHT = 720
FPS = 30
JPEG_QUALITY = 75

AUDIO_DEVICE = None
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 160
AUDIO_QUEUE_SIZE = 4
AUDIO_LATENCY = "low"

# ==========================================
# Shared resources
# ==========================================

stop_event = threading.Event()
video_condition = threading.Condition()
audio_lock = threading.Lock()

latest_frame = None
frame_id = 0
audio_clients = set()

stats = {
    "fps": 0.0,
    "width": 0,
    "height": 0,
    "video_frames": 0,
    "video_errors": 0,
    "audio_dbfs": -90.0,
    "audio_peak": 0.0,
    "audio_blocks": 0,
    "audio_overflows": 0,
    "audio_dropped": 0,
    "input_latency_ms": 0.0,
    "sample_rate": SAMPLE_RATE
}


# ==========================================
# Camera initialization
# ==========================================

def initialize_camera():

    cap = cv2.VideoCapture(
        CAMERA_ID,
        cv2.CAP_V4L2
    )

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera")

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("[OK] Camera connected")

    return cap


# ==========================================
# Camera capture
# ==========================================

def video_worker(cap):

    global latest_frame, frame_id

    count = 0
    start = time.monotonic()

    try:

        while not stop_event.is_set():

            ret, frame = cap.read()

            if not ret:
                stats["video_errors"] += 1
                time.sleep(0.05)
                continue

            height, width = frame.shape[:2]

            stats["width"] = width
            stats["height"] = height
            stats["video_frames"] += 1

            count += 1

            elapsed = time.monotonic() - start

            if elapsed >= 1.0:
                stats["fps"] = count / elapsed
                count = 0
                start = time.monotonic()

            labels = [
                "Jetson Orin Nano - LIVE",
                f"FPS: {stats['fps']:.1f}",
                f"Resolution: {width}x{height}",
                f"MIC: {stats['audio_dbfs']:.1f} dBFS"
            ]

            for i, label in enumerate(labels):

                cv2.putText(
                    frame,
                    label,
                    (20, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if not success:
                continue

            with video_condition:

                latest_frame = encoded.tobytes()
                frame_id += 1

                video_condition.notify_all()

    finally:

        cap.release()

        print("[OK] Camera released")


# ==========================================
# Low latency microphone capture
# ==========================================

def audio_callback(indata, frames, time_info, status):

    if status.input_overflow:
        stats["audio_overflows"] += 1

    samples = indata.astype(np.float32) / 32768.0

    rms = float(np.sqrt(np.mean(samples ** 2)))

    stats["audio_dbfs"] = float(
        20 * np.log10(max(rms, 1e-9))
    )

    stats["audio_peak"] = float(
        np.max(np.abs(samples))
    )

    stats["audio_blocks"] += 1

    pcm = indata.astype(
        "<i2",
        copy=False
    ).tobytes()

    if not audio_lock.acquire(blocking=False):

        stats["audio_dropped"] += 1
        return

    try:

        for client in audio_clients:

            try:

                client.put_nowait(pcm)

            except queue.Full:

                try:

                    client.get_nowait()
                    stats["audio_dropped"] += 1

                except queue.Empty:
                    pass

                try:

                    client.put_nowait(pcm)

                except queue.Full:

                    stats["audio_dropped"] += 1

    finally:

        audio_lock.release()


# ==========================================
# Web UI
# ==========================================

HTML = """
<!DOCTYPE html>
<html lang="ko">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>Jetson AV Monitor</title>

<style>

* {
    box-sizing: border-box;
}

body {
    background: #111827;
    color: white;
    font-family: Arial, sans-serif;
    text-align: center;
    margin: 20px;
}

h1 {
    color: #76b900;
}

.container {
    max-width: 1280px;
    margin: auto;
}

.camera {
    display: block;
    width: 100%;
    min-height: 180px;
    background: black;
    border: 2px solid #76b900;
    border-radius: 10px;
}

.panel {
    background: #1f2937;
    padding: 20px;
    margin-top: 20px;
    border-radius: 10px;
}

button {
    background: #76b900;
    color: black;
    border: none;
    border-radius: 6px;
    padding: 12px 18px;
    margin: 4px;
    cursor: pointer;
    font-size: 15px;
}

.stop {
    background: #dc2626;
    color: white;
}

input[type=range] {
    width: 90%;
    max-width: 600px;
}

.meter {
    background: #374151;
    height: 20px;
    border-radius: 5px;
    overflow: hidden;
}

#level {
    background: #76b900;
    height: 100%;
    width: 0%;
}

.stats {
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-top: 20px;
}

.stat {
    background: #111827;
    padding: 15px;
    border-radius: 8px;
}

.value {
    color: #76b900;
    font-size: 24px;
    margin-top: 8px;
}

hr {
    border: 0;
    border-top: 1px solid #374151;
    margin: 20px 0;
}

</style>

</head>

<body>

<div class="container">

    <h1>Jetson Orin Nano</h1>

    <h2>Real-time Camera & Microphone</h2>

    <img
        id="camera"
        class="camera"
        src="/video"
        alt="Camera streaming"
    >

    <p id="cameraStatus">Connecting camera...</p>

    <button onclick="reloadCamera()">
        Reload Camera
    </button>

    <div class="panel">

        <h2>Microphone Control</h2>

        <button onclick="startAudio()">
            Start Audio
        </button>

        <button class="stop" onclick="stopAudio()">
            Stop Audio
        </button>

        <p id="audioStatus">Audio stopped</p>

        <hr>

        <h3>Audio Delay</h3>

        <h2 id="delayValue">30 ms</h2>

        <input
            id="delaySlider"
            type="range"
            min="10"
            max="300"
            step="10"
            value="30"
            oninput="changeDelay(this.value)"
        >

        <div>
            <button onclick="setDelay(10)">10ms</button>
            <button onclick="setDelay(30)">30ms</button>
            <button onclick="setDelay(50)">50ms</button>
            <button onclick="setDelay(100)">100ms</button>
        </div>

        <hr>

        <h3>Volume</h3>

        <p id="volumeValue">70%</p>

        <input
            type="range"
            min="0"
            max="100"
            value="70"
            oninput="changeVolume(this.value)"
        >

        <h3 id="dbfs">-90 dBFS</h3>

        <div class="meter">
            <div id="level"></div>
        </div>

        <div class="stats">

            <div class="stat">
                Video FPS
                <div class="value" id="fps">0</div>
            </div>

            <div class="stat">
                Resolution
                <div class="value" id="resolution">--</div>
            </div>

            <div class="stat">
                Audio Buffer
                <div class="value" id="buffer">0 ms</div>
            </div>

            <div class="stat">
                Input Latency
                <div class="value" id="latency">0 ms</div>
            </div>

            <div class="stat">
                Audio Overflow
                <div class="value" id="overflow">0</div>
            </div>

            <div class="stat">
                Dropped Blocks
                <div class="value" id="dropped">0</div>
            </div>

            <div class="stat">
                Buffer Resets
                <div class="value" id="resets">0</div>
            </div>

            <div class="stat">
                Underruns
                <div class="value" id="underruns">0</div>
            </div>

        </div>

    </div>

</div>

<script>

const SAMPLE_RATE = 16000;
const BLOCK_SIZE = 160;
const BLOCK_BYTES = BLOCK_SIZE * 2;
const BLOCK_DURATION = BLOCK_SIZE / SAMPLE_RATE;

let audioContext = null;
let gainNode = null;
let controller = null;

let running = false;
let sessionId = 0;

let targetDelay = 0.030;
let volume = 0.7;
let nextPlayTime = 0;

let resetCount = 0;
let underrunCount = 0;

let pending = new Uint8Array(0);

const sources = new Set();

const camera = document.getElementById("camera");

camera.onload = () => {
    document.getElementById("cameraStatus").innerText =
        "Camera connected";
};

camera.onerror = () => {
    document.getElementById("cameraStatus").innerText =
        "Camera connection failed";
};

function reloadCamera() {

    document.getElementById("cameraStatus").innerText =
        "Reconnecting camera...";

    camera.src = "/video?t=" + Date.now();
}


// ==========================================
// Audio delay
// ==========================================

function changeDelay(value) {

    targetDelay = Number(value) / 1000;

    document.getElementById("delayValue").innerText =
        value + " ms";

    if (running && audioContext) {
        resetPlayback();
    }
}

function setDelay(value) {

    document.getElementById("delaySlider").value =
        value;

    changeDelay(value);
}


// ==========================================
// Volume
// ==========================================

function changeVolume(value) {

    volume = Number(value) / 100;

    document.getElementById("volumeValue").innerText =
        value + "%";

    if (gainNode && audioContext) {

        gainNode.gain.setTargetAtTime(
            volume,
            audioContext.currentTime,
            0.01
        );
    }
}


// ==========================================
// Playback reset
// ==========================================

function clearSources() {

    for (const source of sources) {

        try {
            source.stop();
        } catch (error) {}

        source.disconnect();
    }

    sources.clear();
}

function resetPlayback() {

    clearSources();

    if (audioContext) {

        nextPlayTime =
            audioContext.currentTime + targetDelay;
    }

    resetCount++;
}


// ==========================================
// PCM playback
// ==========================================

function playPCM(bytes) {

    if (!running || !audioContext) {
        return;
    }

    const view = new DataView(
        bytes.buffer,
        bytes.byteOffset,
        bytes.byteLength
    );

    const sampleCount = bytes.byteLength / 2;

    const buffer = audioContext.createBuffer(
        1,
        sampleCount,
        SAMPLE_RATE
    );

    const samples = buffer.getChannelData(0);

    for (let i = 0; i < sampleCount; i++) {

        samples[i] =
            view.getInt16(i * 2, true) / 32768;
    }

    const now = audioContext.currentTime;

    if (nextPlayTime < now) {

        underrunCount++;

        nextPlayTime = now + targetDelay;
    }

    const maxBuffer = targetDelay + 0.060;

    if (
        nextPlayTime + buffer.duration - now >
        maxBuffer
    ) {
        resetPlayback();
    }

    const source = audioContext.createBufferSource();

    source.buffer = buffer;

    source.connect(gainNode);

    sources.add(source);

    source.onended = () => {

        sources.delete(source);
        source.disconnect();
    };

    source.start(nextPlayTime);

    nextPlayTime += buffer.duration;
}


// ==========================================
// HTTP PCM chunk processing
// ==========================================

function processBytes(chunk) {

    const data = new Uint8Array(
        pending.length + chunk.length
    );

    data.set(pending, 0);
    data.set(chunk, pending.length);

    const complete =
        data.length - data.length % BLOCK_BYTES;

    const maxBlocks = Math.max(
        1,
        Math.ceil(
            (targetDelay + 0.020) / BLOCK_DURATION
        )
    );

    const maxBytes = maxBlocks * BLOCK_BYTES;

    const start = Math.max(
        0,
        complete - maxBytes
    );

    if (start > 0) {
        resetPlayback();
    }

    for (
        let offset = start;
        offset < complete;
        offset += BLOCK_BYTES
    ) {

        playPCM(
            data.subarray(
                offset,
                offset + BLOCK_BYTES
            )
        );
    }

    pending = data.slice(complete);
}


// ==========================================
// Start audio
// ==========================================

async function startAudio() {

    if (running) {
        return;
    }

    const currentSession = ++sessionId;

    running = true;

    pending = new Uint8Array(0);

    resetCount = 0;
    underrunCount = 0;

    let finalStatus = "Audio disconnected";

    const status =
        document.getElementById("audioStatus");

    status.innerText = "Connecting audio...";

    try {

        const AudioContextClass =
            window.AudioContext ||
            window.webkitAudioContext;

        audioContext = new AudioContextClass({
            latencyHint: "interactive"
        });

        gainNode = audioContext.createGain();

        gainNode.gain.value = volume;

        gainNode.connect(audioContext.destination);

        await audioContext.resume();

        if (currentSession !== sessionId) {
            return;
        }

        nextPlayTime =
            audioContext.currentTime + targetDelay;

        controller = new AbortController();

        const response = await fetch(
            "/audio?t=" + Date.now(),
            {
                cache: "no-store",
                signal: controller.signal
            }
        );

        if (!response.ok || !response.body) {
            throw new Error("Audio connection failed");
        }

        const reader = response.body.getReader();

        status.innerText = "Audio streaming - LIVE";

        try {

            while (
                running &&
                currentSession === sessionId
            ) {

                const result = await reader.read();

                if (result.done) {
                    break;
                }

                if (
                    !running ||
                    currentSession !== sessionId
                ) {
                    break;
                }

                processBytes(result.value);
            }

        } finally {

            reader.releaseLock();
        }

    } catch (error) {

        if (error.name !== "AbortError") {

            console.error(error);

            finalStatus =
                "Audio error: " + error.message;
        }

    } finally {

        if (currentSession === sessionId) {

            stopAudio(finalStatus);
        }
    }
}


// ==========================================
// Stop audio
// ==========================================

function stopAudio(message = "Audio stopped") {

    running = false;
    sessionId++;

    if (controller) {

        controller.abort();
        controller = null;
    }

    clearSources();

    const oldContext = audioContext;

    audioContext = null;
    gainNode = null;

    nextPlayTime = 0;

    pending = new Uint8Array(0);

    document.getElementById("audioStatus").innerText =
        message;

    if (oldContext) {
        oldContext.close().catch(console.error);
    }
}


// ==========================================
// Playback monitor
// ==========================================

setInterval(() => {

    let bufferMs = 0;

    if (running && audioContext) {

        bufferMs = Math.max(
            0,
            (nextPlayTime - audioContext.currentTime)
            * 1000
        );
    }

    document.getElementById("buffer").innerText =
        bufferMs.toFixed(1) + " ms";

    document.getElementById("resets").innerText =
        resetCount;

    document.getElementById("underruns").innerText =
        underrunCount;

}, 100);


// ==========================================
// Server statistics
// ==========================================

async function updateStats() {

    try {

        const response = await fetch(
            "/stats",
            {cache: "no-store"}
        );

        const data = await response.json();

        document.getElementById("fps").innerText =
            data.fps.toFixed(1);

        document.getElementById("resolution").innerText =
            data.width + "x" + data.height;

        document.getElementById("dbfs").innerText =
            data.audio_dbfs.toFixed(1) + " dBFS";

        document.getElementById("latency").innerText =
            data.input_latency_ms.toFixed(1) + " ms";

        document.getElementById("overflow").innerText =
            data.audio_overflows;

        document.getElementById("dropped").innerText =
            data.audio_dropped;

        const level = Math.max(
            0,
            Math.min(
                100,
                (data.audio_dbfs + 60) / 60 * 100
            )
        );

        document.getElementById("level").style.width =
            level + "%";

    } catch (error) {

        console.error(error);
    }

    setTimeout(updateStats, 500);
}

updateStats();

window.addEventListener(
    "pagehide",
    () => stopAudio()
);

</script>

</body>
</html>
"""


# ==========================================
# HTTP server
# ==========================================

class StreamingHandler(BaseHTTPRequestHandler):

    def setup(self):

        super().setup()

        self.connection.setsockopt(
            socket.IPPROTO_TCP,
            socket.TCP_NODELAY,
            1
        )

        self.connection.settimeout(5)

    def log_message(self, format, *args):
        pass

    def send_data(self, data, content_type):

        self.send_response(200)

        self.send_header(
            "Content-Type",
            content_type
        )

        self.send_header(
            "Content-Length",
            str(len(data))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(data)

    def do_GET(self):

        path = self.path.split("?")[0]

        try:

            if path == "/":

                self.send_data(
                    HTML.encode("utf-8"),
                    "text/html; charset=utf-8"
                )

            elif path == "/video":

                self.stream_video()

            elif path == "/audio":

                self.stream_audio()

            elif path == "/stats":

                self.send_data(
                    json.dumps(stats.copy()).encode(),
                    "application/json"
                )

            else:

                self.send_error(404)

        except OSError:
            pass


    # ======================================
    # FIXED: MJPEG video streaming
    # ======================================

    def stream_video(self):

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )

        self.send_header(
            "Cache-Control",
            "no-store, no-cache"
        )

        self.send_header(
            "X-Accel-Buffering",
            "no"
        )

        self.end_headers()

        last_id = -1

        while not stop_event.is_set():

            with video_condition:

                video_condition.wait_for(
                    lambda: (
                        stop_event.is_set()
                        or (
                            latest_frame is not None
                            and frame_id != last_id
                        )
                    ),
                    timeout=1
                )

                if stop_event.is_set():
                    break

                if (
                    latest_frame is None
                    or frame_id == last_id
                ):
                    continue

                frame = latest_frame
                last_id = frame_id

            # Correct MJPEG CRLF headers

            header = (
                "--frame\r\n"
                "Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(frame)}\r\n"
                "\r\n"
            ).encode("ascii")

            self.wfile.write(header)
            self.wfile.write(frame)
            self.wfile.write(b"\r\n")

            self.wfile.flush()


    # ======================================
    # Low latency audio streaming
    # ======================================

    def stream_audio(self):

        client = queue.Queue(
            maxsize=AUDIO_QUEUE_SIZE
        )

        self.connection.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_SNDBUF,
            4096
        )

        self.connection.settimeout(0.5)

        with audio_lock:

            audio_clients.add(client)

        try:

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "application/octet-stream"
            )

            self.send_header(
                "Cache-Control",
                "no-store, no-cache"
            )

            self.send_header(
                "X-Accel-Buffering",
                "no"
            )

            self.send_header(
                "Connection",
                "close"
            )

            self.end_headers()

            self.close_connection = True

            while not stop_event.is_set():

                try:

                    pcm = client.get(timeout=0.2)

                except queue.Empty:

                    continue

                self.wfile.write(pcm)
                self.wfile.flush()

        finally:

            with audio_lock:

                audio_clients.discard(client)


# ==========================================
# Main
# ==========================================

def main():

    cap = None
    server = None
    audio_stream = None
    camera_thread = None

    try:

        print("=" * 50)
        print("Jetson Camera + Low Latency Audio")
        print("=" * 50)

        print("\n[Audio Devices]")
        print(sd.query_devices())

        cap = initialize_camera()

        sd.check_input_settings(
            device=AUDIO_DEVICE,
            channels=CHANNELS,
            dtype="int16",
            samplerate=SAMPLE_RATE
        )

        audio_stream = sd.InputStream(
            device=AUDIO_DEVICE,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            latency=AUDIO_LATENCY,
            callback=audio_callback
        )

        audio_stream.start()

        stats["input_latency_ms"] = (
            float(audio_stream.latency) * 1000
        )

        print("[OK] Microphone connected")

        server = ThreadingHTTPServer(
            (HOST, PORT),
            StreamingHandler
        )

        server.daemon_threads = True

        camera_thread = threading.Thread(
            target=video_worker,
            args=(cap,),
            daemon=True
        )

        camera_thread.start()

        print("[OK] Camera streaming started")
        print("[OK] Audio streaming started")
        print("[OK] Server started")

        print(f"\nLocal: http://localhost:{PORT}")
        print(f"LAN: http://192.168.64.27:{PORT}")
        print("\nPress Ctrl+C to stop")

        server.serve_forever(
            poll_interval=0.1
        )

    except KeyboardInterrupt:

        print("\n[INFO] Stopping server")

    finally:

        stop_event.set()

        with video_condition:

            video_condition.notify_all()

        if audio_stream is not None:

            audio_stream.stop()
            audio_stream.close()

        if server is not None:

            server.server_close()

        if camera_thread is not None:

            camera_thread.join(timeout=3)

            if camera_thread.is_alive():
                print("[WARNING] Camera read blocked")

        elif cap is not None:

            cap.release()

        print("[OK] Server terminated")


if __name__ == "__main__":

    main()
