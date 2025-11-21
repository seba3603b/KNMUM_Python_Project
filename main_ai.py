import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque
import joblib
import math

# Wczytanie modelu
model = joblib.load("model.pkl")

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)  # Śledzenie dwóch rąk
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

screen_w, screen_h = pyautogui.size()

SMOOTHING = 0.1
buffer_x = deque(maxlen=5)
buffer_y = deque(maxlen=5)
prev_x, prev_y = 0, 0

volume_anchor_x = None
pinch_start_time = None
IN_VOLUME_MODE = False
CLICK_DONE = False


def dist(a, b):
    return math.dist((a.x, a.y), (b.x, b.y))


def lerp(prev, new, f):
    return prev + (new - prev) * f


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        # Prawa ręka – pierwsza ręka w multi_hand_landmarks
        right_hand = results.multi_hand_landmarks[0]
        right_gesture = None

        # Lewa ręka – druga ręka w multi_hand_landmarks
        left_hand = results.multi_hand_landmarks[1] if len(results.multi_hand_landmarks) > 1 else None
        left_gesture = None

        # ============================
        # Rozpoznanie gestów
        # ============================

        # Prawa ręka - sterowanie myszką i kliknięcia
        right_points = []
        if right_hand:
            for lm in right_hand.landmark:
                right_points.extend([lm.x, lm.y, lm.z])
            right_gesture = model.predict([right_points])[0]

        # Lewa ręka - volume
        left_points = []
        if left_hand:
            for lm in left_hand.landmark:
                left_points.extend([lm.x, lm.y, lm.z])
            left_gesture = model.predict([left_points])[0]

        # ============================
        # PRAWA RĘKA – MYSZKA I KLIK
        # ============================
        if right_gesture == "MOUSE":
            volume_anchor_x = None
            idx = right_hand.landmark[8]  # Wskazujący
            x, y = int(idx.x * w), int(idx.y * h)
            target_x = np.interp(x, [0, w], [0, screen_w])
            target_y = np.interp(y, [0, h], [0, screen_h])

            buffer_x.append(target_x)
            buffer_y.append(target_y)

            median_x = np.median(buffer_x)
            median_y = np.median(buffer_y)

            curr_x = lerp(prev_x, median_x, SMOOTHING)
            curr_y = lerp(prev_y, median_y, SMOOTHING)

            prev_x, prev_y = curr_x, curr_y

            pyautogui.moveTo(curr_x, curr_y)

            # Klik lewy (krótki pinch)
            thumb = right_hand.landmark[4]  # Kciuk
            if dist(thumb, idx) < 0.03:
                pyautogui.click()

            # Prawy klik (kciuk do środkowego)
            mid = right_hand.landmark[12]  # Środkowy
            if dist(thumb, mid) < 0.03:
                pyautogui.click(button="right")

        # ============================
        # LEWA RĘKA – GŁOŚNOŚĆ
        # ============================
        if left_gesture == "VOLUME":
            if left_hand:
                idx = left_hand.landmark[8]  # Wskazujący (lewa ręka)
                if volume_anchor_x is None:
                    volume_anchor_x = idx.x

                dx = idx.x - volume_anchor_x  # Ruch w poziomie (lewa/prawa ręka)

                sensitivity = 0.015

                if dx > sensitivity:
                    pyautogui.press("volumeup")
                    volume_anchor_x = idx.x
                elif dx < -sensitivity:
                    pyautogui.press("volumedown")
                    volume_anchor_x = idx.x

            cv2.putText(frame, "MODE: VOLUME", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)

        # ============================
        # WYPISANIE TRYBU
        # ============================
        if right_gesture:
            cv2.putText(frame, f"Right Hand Gesture: {right_gesture}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if left_gesture:
            cv2.putText(frame, f"Left Hand Gesture: {left_gesture}", (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
