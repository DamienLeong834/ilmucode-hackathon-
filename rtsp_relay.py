"""RTSP -> MJPEG relay server for TuAI Watch.

Reads the Tapo camera's RTSP stream (only the machine at home can speak
RTSP) and re-serves it as an MJPEG HTTP stream, which any browser displays
in a plain <img> tag. Point the web edition's CCTV panel at this endpoint
and anyone can watch the real camera feed from anywhere — with the
body-tracking AI running on it in their browser.

Usage:  python rtsp_relay.py [--url rtsp://...] [--port 8090]
Endpoints:  /stream (MJPEG)   /snapshot (single JPEG)   /health
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

latest_jpeg = None
lock = threading.Lock()
running = True


def grabber(url):
    global latest_jpeg
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    while running:
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            time.sleep(2)
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue
        ok2, buf = cv2.imencode(".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok2:
            with lock:
                latest_jpeg = buf.tobytes()
    cap.release()


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        """Allow the web edition (any origin) to fetch the relay cross-origin."""
        self.send_header("Access-Control-Allow-Origin", "*")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/snapshot":
            with lock:
                data = latest_jpeg
            if data:
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(503)
            return
        if self.path == "/health":
            self.send_response(200)
            self._cors()
            self.end_headers()
            self.wfile.write(b"ok")
            return
        # default: MJPEG stream
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while running:
                with lock:
                    data = latest_jpeg
                if data:
                    frame_break = b"--frame\r\n"
                    headers = b"Content-Type: image/jpeg\r\n\r\n"
                    self.wfile.write(frame_break + headers + data + b"\r\n")
                time.sleep(0.05)
        except Exception:
            pass

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url",
                    default="")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    threading.Thread(target=grabber, args=(args.url,), daemon=True).start()
    print(f"TuAI RTSP relay: http://0.0.0.0:{args.port}/stream (MJPEG), "
          f"/snapshot, /health")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
