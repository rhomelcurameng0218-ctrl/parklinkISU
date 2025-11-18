import cv2
import pickle
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Polygon, box
import time

SLOTS_FILE = "parking_slots.pkl"
MODEL_PATH = "models/yolov8m.pt"
CAM_INDEX = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

try:
    with open(SLOTS_FILE, "rb") as f:
        parking_slots = pickle.load(f)
except:
    parking_slots = []

model = YOLO(MODEL_PATH)

vehicle_labels = {
    "car",
    "truck",
    "bus",
    "van",
    "motorcycle",
    "motorbike",
    "bicycle",
    "tricycle",
    "autorickshaw",
}

latest_stats = {
    "free": 0,
    "occupied": 0,
    "total": len(parking_slots),
    "timestamp": None,
}


def slot_to_polygon(slot):
    return Polygon(slot)


slot_polygons = [slot_to_polygon(s) for s in parking_slots]


def detect_vehicles_on_frame(frame):
    results = model(frame, device="cpu")[0]
    boxes = []
    for det in results.boxes.data.tolist():
        x1, y1, x2, y2, score, cls = det
        cls = int(cls)
        label = model.names[cls] if cls in model.names else str(cls)
        if label.lower() in vehicle_labels:
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def check_slots(boxes):
    occupied_flags = [False] * len(slot_polygons)
    for bx in boxes:
        x1, y1, x2, y2 = bx
        car_poly = box(x1, y1, x2, y2)
        for i, slot_poly in enumerate(slot_polygons):
            if slot_poly.intersects(car_poly):
                occupied_flags[i] = True
    occupied = sum(1 for f in occupied_flags if f)
    free = len(occupied_flags) - occupied
    return occupied_flags, free, occupied


def draw_overlays(frame, occupied_flags):
    for i, poly_pts in enumerate(parking_slots):
        pts = np.array(poly_pts, np.int32)
        color = (0, 255, 0) if not occupied_flags[i] else (0, 0, 255)
        cv2.polylines(frame, [pts], True, color, 2)
        cx, cy = np.mean(pts, axis=0).astype(int)
        label = f"#{i+1}"
        cv2.putText(
            frame,
            label,
            (cx - 10, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )


def generate_frames():
    global latest_stats
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAM_INDEX}")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        boxes = detect_vehicles_on_frame(frame)
        occupied_flags, free, occupied = check_slots(boxes)
        latest_stats = {
            "free": free,
            "occupied": occupied,
            "total": len(parking_slots),
            "timestamp": time.time(),
        }

        draw_overlays(frame, occupied_flags)
        cv2.putText(
            frame,
            f"Free: {free}  Occupied: {occupied}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (200, 200, 0),
            2,
        )

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
