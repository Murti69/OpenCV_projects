import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def is_finger_extended(hand_landmarks, tip_id, pip_id):
    tip_y = hand_landmarks.landmark[tip_id].y
    pip_y = hand_landmarks.landmark[pip_id].y
    return tip_y < pip_y

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture = "NO HAND"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            index_up = is_finger_extended(hand_landmarks, 8, 6)
            middle_up = is_finger_extended(hand_landmarks, 12, 10)
            ring_up = is_finger_extended(hand_landmarks, 16, 14)
            pinky_up = is_finger_extended(hand_landmarks, 20, 18)

            if index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "DRAW"
            elif not index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "IDLE"
            else:
                gesture = "UNKNOWN"

    # Show the current gesture as text on screen so you can SEE the logic working
    cv2.putText(frame, gesture, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imshow("Dome - gesture test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()