"""AIoT waste counter: YOLO + tracking, count each object once when it crosses a line,
then push the cumulative per-class totals to ThingSpeak.

Settings come from environment variables (.env):
  THINGSPEAK_API_KEY   required
  VIDEO_PATH           required when SIMULATE=true
  RTSP_URL             required when SIMULATE=false
  SIMULATE             true = video file, false = RTSP camera (default true)
  MODEL_PATH           default runs/detect/waste_yolo26m/weights/best.pt
  CONF                 confidence threshold (default 0.30)
  LINE                 counting line as relative x1,y1,x2,y2 (default 0,0.5,1,0.5 = horizontal, mid-height)
  DIRECTION            any | forward | backward (default any); forward = crossing from one side to the other
  SHOW                 show the live window (default true)
"""
import os

# Windows + conda: avoids the duplicate OpenMP runtime crash (OMP Error #15)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import threading
import time
from collections import Counter

import cv2
import numpy as np
import requests
import torch
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

# ---------------- Configuration ----------------
MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")
API_KEY = os.getenv("THINGSPEAK_API_KEY")
VIDEO_PATH = os.getenv("VIDEO_PATH")
RTSP_URL = os.getenv("RTSP_URL")
SIMULATE = os.getenv("SIMULATE", "true").lower() == "true"
CONF = float(os.getenv("CONF", "0.30"))
LINE_REL = [float(v) for v in os.getenv("LINE", "0,0.5,1,0.5").split(",")]
DIRECTION = os.getenv("DIRECTION", "any").lower()
SHOW = os.getenv("SHOW", "true").lower() == "true"

IMGSZ = 640
MIN_SEND_INTERVAL = 16      # ThingSpeak free tier: at least 15 s between updates
THINGSPEAK_URL = "https://api.thingspeak.com/update"
MAX_RECONNECTS = 5          # RTSP only
DEVICE = 0 if torch.cuda.is_available() else "cpu"

SOURCE = VIDEO_PATH if SIMULATE else RTSP_URL
if not API_KEY or not SOURCE:
    raise ValueError("Missing THINGSPEAK_API_KEY or video source (VIDEO_PATH / RTSP_URL) in .env")
if len(LINE_REL) != 4 or DIRECTION not in ("any", "forward", "backward"):
    raise ValueError("LINE must be x1,y1,x2,y2 and DIRECTION must be any/forward/backward")


# --- LineCounter start ---
class LineCounter:
    """Counts each tracked object once, the first time its center crosses the line segment."""

    def __init__(self, p1, p2, direction="any"):
        self.p1, self.p2, self.direction = p1, p2, direction
        self.prev_side = {}     # track id -> sign of the side it was on
        self.votes = {}         # track id -> Counter of class ids (majority vote, classes can flicker)
        self.counted = set()
        self.last_seen = {}
        self.frame_no = 0

    def _side(self, pt):
        (x1, y1), (x2, y2) = self.p1, self.p2
        return (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1)

    def _on_segment(self, pt):
        (x1, y1), (x2, y2) = self.p1, self.p2
        dx, dy = x2 - x1, y2 - y1
        t = ((pt[0] - x1) * dx + (pt[1] - y1) * dy) / float(dx * dx + dy * dy)
        return 0.0 <= t <= 1.0

    def update(self, track_id, class_id, pt):
        """Returns the voted class id if this object just crossed the line, else None."""
        self.last_seen[track_id] = self.frame_no
        self.votes.setdefault(track_id, Counter())[class_id] += 1

        side = self._side(pt)
        sign = 1 if side > 0 else (-1 if side < 0 else 0)
        prev = self.prev_side.get(track_id)
        if sign != 0:
            self.prev_side[track_id] = sign

        if track_id in self.counted or prev is None or sign == 0 or sign == prev:
            return None
        if not self._on_segment(pt):
            return None
        if self.direction == "forward" and not (prev < 0 < sign):
            return None
        if self.direction == "backward" and not (prev > 0 > sign):
            return None

        self.counted.add(track_id)
        return self.votes[track_id].most_common(1)[0][0]

    def end_frame(self, max_age=300):
        """Forget tracks not seen for a while so memory stays bounded."""
        self.frame_no += 1
        if self.frame_no % 100:
            return
        old = [i for i, f in self.last_seen.items() if self.frame_no - f > max_age]
        for i in old:
            for d in (self.last_seen, self.prev_side, self.votes):
                d.pop(i, None)
            self.counted.discard(i)
# --- LineCounter end ---


# ---------------- Model ----------------
model = YOLO(MODEL_PATH)
NAMES = [model.names[i] for i in range(len(model.names))]
NC = len(NAMES)
if NC != 8:
    raise ValueError(f"Expected 8 classes (ThingSpeak fields), model has {NC}: {NAMES}")
print(f"Model: {MODEL_PATH} | device: {DEVICE} | conf: {CONF} | line: {LINE_REL} | direction: {DIRECTION}")


# ---------------- Helpers ----------------
def open_source():
    cap = cv2.VideoCapture(SOURCE)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {SOURCE}")
    return cap


def send_to_thingspeak(totals):
    payload = {"api_key": API_KEY}
    payload.update({f"field{i + 1}": int(v) for i, v in enumerate(totals)})
    try:
        r = requests.post(THINGSPEAK_URL, data=payload, timeout=10)
        ok = r.text.strip() not in ("0", "")  # "0" = rejected (rate limit)
        print(f"ThingSpeak {'OK' if ok else 'REJECTED'}: {r.text.strip()} | totals: {list(map(int, totals))}")
    except requests.RequestException as e:
        print("ThingSpeak error:", e)


# ---------------- Main loop ----------------
camera = open_source()
W = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
p1 = (int(LINE_REL[0] * W), int(LINE_REL[1] * H))
p2 = (int(LINE_REL[2] * W), int(LINE_REL[3] * H))
counter = LineCounter(p1, p2, DIRECTION)

totals = np.zeros(NC, dtype=int)   # cumulative objects that crossed the line, per class
dirty = False                      # new crossings not yet pushed
last_sent = 0.0
flash_until = 0.0
reconnects = 0

try:
    while True:
        success, frame = camera.read()

        if not success:
            if SIMULATE:
                print("Video finished")
                break
            reconnects += 1
            if reconnects > MAX_RECONNECTS:
                print("Camera connection failed, giving up")
                break
            print(f"Camera connection lost, reconnecting ({reconnects}/{MAX_RECONNECTS})...")
            camera.release()
            time.sleep(2)
            camera = open_source()
            continue
        reconnects = 0

        result = model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            imgsz=IMGSZ, conf=CONF, device=DEVICE, verbose=False,
        )[0]

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            clss = boxes.cls.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            for tid, cls, (x1, y1, x2, y2) in zip(ids, clss, xyxy):
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                crossed = counter.update(tid, cls, center)
                if crossed is not None:
                    totals[crossed] += 1
                    dirty = True
                    flash_until = time.monotonic() + 0.3
                    print(f"CROSSED: {NAMES[crossed]} (id {tid}) | totals: {totals.tolist()}")
        counter.end_frame()

        # push when something new was counted, respecting ThingSpeak's rate limit
        now = time.monotonic()
        if dirty and now - last_sent >= MIN_SEND_INTERVAL:
            threading.Thread(target=send_to_thingspeak, args=(totals.copy(),), daemon=True).start()
            dirty = False
            last_sent = now

        if SHOW:
            annotated = result.plot()
            color = (0, 255, 255) if time.monotonic() < flash_until else (0, 0, 255)
            cv2.line(annotated, p1, p2, color, 3)
            for i, (name, n) in enumerate(zip(NAMES, totals)):
                cv2.putText(annotated, f"{name}: {n}", (10, 30 + 28 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("AIoT Waste Counter", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()
    if dirty:  # push the last crossings, waiting out the rate limit if needed
        wait = MIN_SEND_INTERVAL - (time.monotonic() - last_sent)
        if wait > 0:
            print(f"Waiting {wait:.0f}s to push the final totals...")
            time.sleep(wait)
        send_to_thingspeak(totals)