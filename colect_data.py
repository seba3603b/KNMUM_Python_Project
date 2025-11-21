import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time

GESTURES = ["MOUSE", "CLICK", "RIGHT_CLICK", "VOLUME"]

SAVE_DIR = "gesture_data"
os.makedirs(SAVE_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils


def collect_gesture(gesture_name):
    print(f"Przygotuj gest: {gesture_name}")
    time.sleep(2)
    print("Nagrywam... 3 sekundy")

    data = []
    start = time.time()

    cap = cv2.VideoCapture(0)
    while time.time() - start < 3:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            frame_points = []
            for lm in hand.landmark:
                frame_points.extend([lm.x, lm.y, lm.z])
            data.append(frame_points)

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Recording", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # zapis danych
    with open(os.path.join(SAVE_DIR, f"{gesture_name}.json"), "w") as f:
        json.dump(data, f)

    print(f"Zapisano gest: {gesture_name}")


if __name__ == "__main__":
    while True:
        print("\nWybierz gest do nagrania:")
        for i, g in enumerate(GESTURES):
            print(f"{i+1}. {g}")
        print("0. Koniec")

        choice = input("Wybór: ")

        if choice == "0":
            break

        try:
            idx = int(choice) - 1
            if idx in range(len(GESTURES)):
                collect_gesture(GESTURES[idx])
            else:
                print("Zły wybór")
        except:
            print("Podaj liczbę")