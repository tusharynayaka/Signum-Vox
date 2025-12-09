import cv2
import mediapipe as mp
import math

# Set up MediaPipe Hands
mp_hands = mp.solutions.hands

# -------------------------------------------------------------
# SIMPLE HELPER FUNCTIONS
# -------------------------------------------------------------

def distance(point1, point2):
    """Finds the distance between two hand points."""
    return math.sqrt((point1.x - point2.x)**2 +
                     (point1.y - point2.y)**2 +
                     (point1.z - point2.z)**2)

def finger_is_open(hand_points, tip, bend_point, wrist=0):
    """Checks if a finger is straight (open)."""
    tip_to_wrist = distance(hand_points[tip], hand_points[wrist])
    bend_to_wrist = distance(hand_points[bend_point], hand_points[wrist])
    return tip_to_wrist > bend_to_wrist * 1.1

def thumb_is_open(hand_points, wrist=0, thumb_knuckle=2):
    """Checks if the thumb is straight (open)."""
    tip_to_wrist = distance(hand_points[4], hand_points[wrist])
    knuckle_to_wrist = distance(hand_points[thumb_knuckle], hand_points[wrist])
    return tip_to_wrist > knuckle_to_wrist * 1.1

# -------------------------------------------------------------
# DETECT GESTURES FOR ONE HAND
# -------------------------------------------------------------

def get_hand_gesture(hand_points):

    # Check each finger
    thumb = thumb_is_open(hand_points)
    index = finger_is_open(hand_points, 8, 6)
    middle = finger_is_open(hand_points, 12, 10)
    ring = finger_is_open(hand_points, 16, 14)
    pinky = finger_is_open(hand_points, 20, 18)

    fingers_open = [thumb, index, middle, ring, pinky]
    open_count = sum(fingers_open)

    # --- Gesture Rules ---

    if open_count == 0:
        return "STANDBY"

    if index and pinky and thumb and not middle and not ring:
        return "I Love You"

    if open_count == 5:
        return "Hi"

    if open_count == 1 and thumb and not index and not middle and not ring and not pinky:
        if hand_points[4].y > hand_points[0].y:
            return "Sad"

    if open_count == 1 and index:
        return "1"

    return "Unknown"

# -------------------------------------------------------------
# MAIN CAMERA PROGRAM
# -------------------------------------------------------------

camera = cv2.VideoCapture(0)

# Detect up to 2 hands
with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5) as hand_detector:
    while True:

        ok, frame = camera.read()
        if not ok:
            break

        height, width, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame.flags.writeable = False
        results = hand_detector.process(frame_rgb)
        frame.flags.writeable = True

        hand_count = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        gesture_text = "No Hand Detected"

        # ---------------------------------------------------------
        # TWO HANDS = HAPPY
        # ---------------------------------------------------------
        if hand_count >= 2:
            gesture_text = "HAPPY"

            first_hand = results.multi_hand_landmarks[0]
            points = first_hand.landmark

            xs = [p.x for p in points]
            ys = [p.y for p in points]

            x_min = int(min(xs) * width) - 15
            y_min = int(min(ys) * height) - 15

            # Draw text box
            cv2.rectangle(frame, (x_min, y_min),
                          (x_min + 150, y_min - 40),
                          (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, gesture_text, (x_min + 5, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Draw green box around BOTH hands
            for one_hand in results.multi_hand_landmarks:
                pts = one_hand.landmark
                xs = [p.x for p in pts]
                ys = [p.y for p in pts]

                x1 = max(0, int(min(xs) * width) - 15)
                y1 = max(0, int(min(ys) * height) - 15)
                x2 = min(width - 1, int(max(xs) * width) + 15)
                y2 = min(height - 1, int(max(ys) * height) + 15)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # ---------------------------------------------------------
        # ONE HAND = CHECK GESTURES
        # ---------------------------------------------------------
        elif hand_count == 1:
            hand = results.multi_hand_landmarks[0]
            points = hand.landmark

            gesture = get_hand_gesture(points)

            if gesture == "Sad (Thumbs Down)":
                gesture_text = "SAD"
            else:
                gesture_text = gesture

            xs = [p.x for p in points]
            ys = [p.y for p in points]

            x1 = int(min(xs) * width) - 15
            y1 = int(min(ys) * height) - 15
            x2 = int(max(xs) * width) + 15
            y2 = int(max(ys) * height) + 15

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width - 1, x2)
            y2 = min(height - 1, y2)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Draw gesture text
            cv2.rectangle(frame, (x1, y1),
                          (x1 + 200, y1 - 40),
                          (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, gesture_text, (x1 + 5, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # ---------------------------------------------------------
        # SHOW FRAME
        # ---------------------------------------------------------
        cv2.imshow("Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

camera.release()
cv2.destroyAllWindows()