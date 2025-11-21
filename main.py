import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque
import math
import time

pyautogui.FAILSAFE = False

# --- MediaPipe ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# --- Kamera ---
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# --- Ekran ---
screen_w, screen_h = pyautogui.size()

# --- Parametry myszy ---
SMOOTHING = 0.1
buffer_x = deque(maxlen=5)
buffer_y = deque(maxlen=5)
prev_x, prev_y = 0, 0

# --- Volume i klik ---
volume_anchor_x = None
pinch_start_time = None
IN_VOLUME_MODE = False
CLICK_DONE = False


def dist(a, b):
    return math.dist((a.x, a.y), (b.x, b.y))


def lerp(prev, new, f):
    return prev + (new - prev) * f


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        idx = hand.landmark[8]    # wskazujący
        thumb = hand.landmark[4]  # kciuk
        mid = hand.landmark[12]   # środkowy

        pinch_distance = dist(idx, thumb)

        # ------------------------------------------------
        # WYKRYWANIE PINCH → klik czy volume?
        # ------------------------------------------------

        PINCH_ENTER = 0.025     # dystans pinch
        PINCH_EXIT = 0.045      # wyjście z volume mode
        CLICK_TIME = 0.07       # max czas „tap”
        HOLD_TIME = 0.15        # min czas „hold” → volume

        # Jeśli pinch zaczyna się:
        if pinch_distance < PINCH_ENTER:
            if pinch_start_time is None:
                pinch_start_time = time.time()
                CLICK_DONE = False

            pinch_duration = time.time() - pinch_start_time

            # Krótki pinch = klik
            if pinch_duration < CLICK_TIME and not CLICK_DONE:
                pyautogui.click()
                CLICK_DONE = True

            # Długi pinch = wejdź w volume mode
            if pinch_duration > HOLD_TIME:
                IN_VOLUME_MODE = True

        else:
            # Reset pinch
            pinch_start_time = None
            CLICK_DONE = False

            if pinch_distance > PINCH_EXIT:
                IN_VOLUME_MODE = False
                volume_anchor_x = None

        # ------------------------------------------------
        # TRYB: VOLUME
        # ------------------------------------------------
        if IN_VOLUME_MODE:

            cv2.putText(frame, "MODE: VOLUME", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 200, 0), 2)

            if volume_anchor_x is None:
                volume_anchor_x = idx.x

            dx = idx.x - volume_anchor_x
            sensitivity = 0.015

            if dx > sensitivity:
                pyautogui.press("volumeup")
                volume_anchor_x = idx.x
            elif dx < -sensitivity:
                pyautogui.press("volumedown")
                volume_anchor_x = idx.x

        else:
            # ------------------------------------------------
            # TRYB: MOUSE
            # ------------------------------------------------
            cv2.putText(frame, "MODE: MOUSE", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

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

            # Prawy klik → kciuk do środkowego
            if dist(thumb, mid) < 0.03:
                pyautogui.click(button="right")

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
