import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path= "hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options = base_options,
    num_hands = 2,
    min_hand_detection_confidence = 0.7,
    min_hand_presence_confidence = 0.7,
    min_tracking_confidence = 0.7
)

landmarker = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index Finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle Finger
    (9, 10), (10, 11), (11, 12),
    # Ring Finger
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm Base connections
    (5, 9), (9, 13), (13, 17)
]



cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb)

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            h,w,_ = frame.shape
            #Draw Landmarks
            pixel_landmarks = []
            for lm in hand_landmarks:
                cx, cy = int(lm.x*w), int(lm.y*h)
                pixel_landmarks.append((cx, cy))
                

            for connection in HAND_CONNECTIONS:
                start_idx = connection[0]
                end_idx = connection[1]
                cv2.line(frame, pixel_landmarks[start_idx], pixel_landmarks[end_idx], (0, 255, 0), 2)
            
            for point in pixel_landmarks:
                cv2.circle(frame, point , 5, (0,0,255), -1 )


    cv2.imshow("Finger Counter(Task API)", frame)
    if cv2.waitKey(1)& 0xff == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()