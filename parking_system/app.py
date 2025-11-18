from flask import (
    Flask,
    render_template,
    Response,
    jsonify,
    redirect,
    url_for,
    request,
    session,
)
import cv2
import time
import pickle
import numpy as np
from collections import deque
from ultralytics import YOLO
import atexit

app = Flask(__name__)
app.secret_key = "supersecretkey"

# --- Load parking polygons ---
with open("parking_slots.pkl", "rb") as f:
    polygons = pickle.load(f)

# --- YOLO setup (more sensitive detection) ---
model = YOLO("yolov8n.pt")
device = "cpu"

# --- Camera setup ---
CAMERA_INDEX = 1
print(f"Initializing camera index {CAMERA_INDEX} using CAP_ANY backend...")
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_ANY)

if not cap.isOpened():
    raise RuntimeError(f"❌ Cannot open camera index {CAMERA_INDEX}. Please check USB connection.")

print(f"✅ Camera {CAMERA_INDEX} initialized successfully.")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print(
    "Camera resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
)
print("Camera FPS:", cap.get(cv2.CAP_PROP_FPS))

# --- Clean up on exit ---
def _cleanup_capture():
    global cap
    try:
        if cap and cap.isOpened():
            cap.release()
            print("Camera released.")
    except Exception:
        pass

atexit.register(_cleanup_capture)

# --- Tracking variables ---
SLOT_HISTORY = [deque(maxlen=10) for _ in polygons]
STATS = {
    "free": 0,
    "occupied": 0,
    "total": len(polygons),
    "timestamp": time.time(),
    "predicted": 0,
    "peak_hour": "--:--",
    "pred_next_hour": 0,
    "trend": "Stable",
}
last_detections = []
frame_counter = 0
HOUR_HISTORY = []

# --- Image enhancements ---
def enhance_image(frame):
    frame = cv2.convertScaleAbs(frame, alpha=1.4, beta=45)
    sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(frame, -1, sharpen)

# --- YOLO detection ---
def detect_anything(frame):
    try:
        results = model.predict(frame, device=device, conf=0.15, iou=0.4, verbose=False)[0]
    except Exception as e:
        print("YOLO error:", e)
        return []

    detections = []
    boxes = getattr(results.boxes, "xyxy", None)
    if boxes is None:
        return []

    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        detections.append((cx, cy))
    return detections

# --- Polygon detection ---
def is_inside_polygon(point, polygon):
    return cv2.pointPolygonTest(np.array(polygon, np.int32), point, False) >= 0

# --- Frame generation ---
def gen_frames():
    global cap, frame_counter, last_detections, STATS, HOUR_HISTORY

    while True:
        success, frame = cap.read()
        if not success:
            print("⚠️ Frame grab failed, retrying...")
            time.sleep(0.5)
            continue

        frame = enhance_image(frame)
        frame_counter += 1

        if frame_counter % 2 == 0:
            last_detections = detect_anything(frame)

        occupied = 0
        for i, poly in enumerate(polygons):
            detected_now = any(is_inside_polygon(det, poly) for det in last_detections)
            SLOT_HISTORY[i].append(detected_now)
            occupied_flag = sum(SLOT_HISTORY[i]) >= 5  # more sensitive
            color = (0, 0, 255) if occupied_flag else (0, 255, 0)
            pts = np.array(poly, np.int32)
            cv2.polylines(frame, [pts], True, color, 2)
            if occupied_flag:
                occupied += 1

        free = len(polygons) - occupied

        # Stats
        HOUR_HISTORY.append(occupied)
        if len(HOUR_HISTORY) > 60:
            HOUR_HISTORY.pop(0)
        peak_hour_idx = int(np.argmax(HOUR_HISTORY)) if HOUR_HISTORY else None
        peak_hour = f"{peak_hour_idx}:00" if peak_hour_idx is not None else "--:--"
        pred_next_hour = int(np.mean(HOUR_HISTORY[-10:])) if len(HOUR_HISTORY) > 1 else occupied
        trend = "Rising" if pred_next_hour > occupied else "Falling" if pred_next_hour < occupied else "Stable"

        STATS.update(
            {
                "free": int(free),
                "occupied": int(occupied),
                "predicted": int(free),
                "timestamp": time.time(),
                "peak_hour": peak_hour,
                "pred_next_hour": int(pred_next_hour),
                "trend": trend,
            }
        )

        # Overlay info
        cv2.rectangle(frame, (10, 10), (430, 60), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Free: {free} | Occupied: {occupied}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        # Draw detection points
        for (cx, cy) in last_detections:
            cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

# --- Flask routes ---
@app.route("/")
def home():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == "admin" and password == "1234":
            session["user"] = username
            return redirect(url_for("loading"))
        return render_template("login.html", error="Invalid credentials!")
    return render_template("login.html")

@app.route("/loading")
def loading():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("loading.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("video.html")

@app.route("/video_feed")
def video_feed():
    if "user" not in session:
        return redirect(url_for("login"))
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/stats")
def stats():
    return jsonify(STATS)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=True)
    finally:
        _cleanup_capture()
