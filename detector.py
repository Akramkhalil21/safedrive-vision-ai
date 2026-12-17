import time
import math
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO


class DriverMonitor:
    def __init__(self, ear_thresh=0.22, mar_thresh=0.58, sleep_seconds=1.8, yawn_seconds=1.4):
        self.ear_thresh = ear_thresh
        self.mar_thresh = mar_thresh
        self.sleep_seconds = sleep_seconds
        self.yawn_seconds = yawn_seconds

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.yolo = YOLO("yolov8n.pt")

        self.left_eye_idx = [362, 385, 387, 263, 373, 380]
        self.right_eye_idx = [33, 160, 158, 133, 153, 144]
        self.mouth_idx = [78, 81, 13, 311, 308, 402, 14, 178]

        self.eyes_closed_start = None
        self.yawn_start = None
        self.phone_frames = 0
        self.frame_count = 0
        self.last_phone_box = None

    def _euclidean(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _compute_ear(self, landmarks, indices, w, h):
        pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
        v1 = self._euclidean(pts[1], pts[5])
        v2 = self._euclidean(pts[2], pts[4])
        horiz = self._euclidean(pts[0], pts[3])
        ear = (v1 + v2) / (2.0 * horiz + 1e-6)
        return ear, pts

    def _compute_mar(self, landmarks, indices, w, h):
        pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
        v1 = self._euclidean(pts[1], pts[7])
        v2 = self._euclidean(pts[2], pts[6])
        v3 = self._euclidean(pts[3], pts[5])
        horiz = self._euclidean(pts[0], pts[4])
        mar = (v1 + v2 + v3) / (2.0 * horiz + 1e-6)
        return mar, pts

    def _detect_phone(self, frame):
        self.frame_count += 1
        if self.frame_count % 3 == 0:
            results = self.yolo.predict(frame, classes=[67], conf=0.42, verbose=False)
            self.last_phone_box = None
            for r in results:
                if len(r.boxes) > 0:
                    box = r.boxes[0].xyxy[0].cpu().numpy().astype(int)
                    self.last_phone_box = tuple(box)
                    break

        if self.last_phone_box is not None:
            self.phone_frames = min(self.phone_frames + 1, 15)
        else:
            self.phone_frames = max(self.phone_frames - 1, 0)

        return self.phone_frames >= 4, self.last_phone_box

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        ear = 0.0
        mar = 0.0
        state = "ALERT"
        sleep_progress = 0.0
        yawn_progress = 0.0

        phone_detected, phone_box = self._detect_phone(frame)

        if phone_box is not None:
            x1, y1, x2, y2 = phone_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (245, 158, 11), 2)
            cv2.putText(frame, "PHONE DETECTED", (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 158, 11), 2)

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0].landmark
            left_ear, left_pts = self._compute_ear(face, self.left_eye_idx, w, h)
            right_ear, right_pts = self._compute_ear(face, self.right_eye_idx, w, h)
            ear = (left_ear + right_ear) / 2.0
            mar, mouth_pts = self._compute_mar(face, self.mouth_idx, w, h)

            eye_color = (16, 185, 129) if ear >= self.ear_thresh else (239, 68, 68)
            mouth_color = (56, 189, 248) if mar <= self.mar_thresh else (245, 158, 11)

            cv2.polylines(frame, [np.array(left_pts)], True, eye_color, 1, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(right_pts)], True, eye_color, 1, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(mouth_pts)], True, mouth_color, 1, cv2.LINE_AA)

            now = time.time()

            if ear < self.ear_thresh:
                if self.eyes_closed_start is None:
                    self.eyes_closed_start = now
                elapsed = now - self.eyes_closed_start
                sleep_progress = min(elapsed / self.sleep_seconds, 1.0)
            else:
                self.eyes_closed_start = None
                sleep_progress = 0.0

            if mar > self.mar_thresh:
                if self.yawn_start is None:
                    self.yawn_start = now
                elapsed = now - self.yawn_start
                yawn_progress = min(elapsed / self.yawn_seconds, 1.0)
            else:
                self.yawn_start = None
                yawn_progress = 0.0

            if sleep_progress >= 1.0:
                state = "FALLING ASLEEP"
            elif phone_detected:
                state = "TEXTING"
            elif yawn_progress >= 1.0:
                state = "YAWNING"
            else:
                state = "ALERT"

        return frame, {
            "state": state,
            "ear": round(ear, 3),
            "mar": round(mar, 3),
            "sleep_progress": sleep_progress,
            "yawn_progress": yawn_progress,
            "phone": phone_detected
        }