import cv2
import pickle
import numpy as np
import os

SLOTS_FILE = "parking_slots.pkl"

if os.path.exists(SLOTS_FILE):
    with open(SLOTS_FILE, "rb") as f:
        polygons = pickle.load(f)
        print(f"Loaded {len(polygons)} saved slots.")
else:
    polygons = []
    print("No saved slots found. Start drawing new ones.")

current_points = []


def click_event(event, x, y, flags, param):
    global current_points, polygons
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(current_points) > 2:
            polygons.append(current_points.copy())
            print(f"Saved slot #{len(polygons)}")
            current_points = []


def draw_polygons(frame):
    for i, poly in enumerate(polygons):
        pts = np.array(poly, np.int32)
        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
        cx, cy = np.mean(pts, axis=0).astype(int)
        cv2.putText(
            frame,
            f"#{i + 1}",
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
    if len(current_points) > 1:
        pts = np.array(current_points, np.int32)
        cv2.polylines(frame, [pts], False, (0, 0, 255), 2)


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow("Live Parking Slot Marker")
cv2.setMouseCallback("Live Parking Slot Marker", click_event)

print(
    """
Controls:
 - Left click: add a point
 - Right click: close & save polygon
 - S: save all slots
 - R: remove last slot
 - Q: quit
"""
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("No camera feed detected.")
        break

    frame = cv2.flip(frame, 1)
    draw_polygons(frame)

    cv2.putText(
        frame,
        "L-click=add | R-click=save | S=save | R=remove | Q=quit",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Live Parking Slot Marker", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        with open(SLOTS_FILE, "wb") as f:
            pickle.dump(polygons, f)
        print(f"Saved {len(polygons)} parking slots to '{SLOTS_FILE}'")

    elif key == ord("r"):
        if polygons:
            removed = polygons.pop()
            print("Removed last slot.")
        else:
            print("No slots to remove.")

    elif key == ord("q"):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
