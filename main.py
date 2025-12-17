import cv2
import numpy as np
import mediapipe as mp

# Setup
cap = cv2.VideoCapture(0)
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# Blank canvas
canvas = None
prev_x, prev_y = 0, 0
drawing = False  # Track if user is currently drawing

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = handLms.landmark

            # Get index finger tip and thumb tip
            x1 = int(lmList[8].x * frame.shape[1])  # Index tip
            y1 = int(lmList[8].y * frame.shape[0])
            x2 = int(lmList[4].x * frame.shape[1])  # Thumb tip
            y2 = int(lmList[4].y * frame.shape[0])

            distance = np.hypot(x2 - x1, y2 - y1)

            if distance < 40:
                # Pen mode ON
                if not drawing:
                    prev_x, prev_y = x1, y1  # Start new stroke
                drawing = True
                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), cv2.FILLED)
                cv2.line(canvas, (prev_x, prev_y), (x1, y1), (255, 0, 0), 5)
                prev_x, prev_y = x1, y1
            else:
                drawing = False
                prev_x, prev_y = 0, 0  # Reset when not drawing

            mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

    combo = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
    cv2.imshow("Air Draw", combo)

    key = cv2.waitKey(1)
    if key == ord('c'):
        canvas = np.zeros_like(frame)
        print("Canvas cleared!")
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
