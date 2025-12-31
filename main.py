import cv2
import dlib
import time
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils
from tensorflow.keras.models import load_model
import winsound

# ==============================
# CONFIGURATION
# ==============================
CNN_MODEL_PATH = "cnn_eye_state.h5"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

IMG_SIZE = 64
CNN_THRESHOLD = 0.6
CNN_TIME = 2.0      # detik

EAR_THRESHOLD = 0.25
EAR_TIME = 2.0      # detik

MAR_THRESHOLD = 0.6
MAR_TIME = 1.5      # detik

# Alarm configuration
ALARM_FREQ = 2500      # Hz
ALARM_DURATION = 800   # ms
alarm_on = False

# ==============================
# LOAD MODELS
# ==============================
cnn_model = load_model(CNN_MODEL_PATH)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# ==============================
# HELPER FUNCTIONS
# ==============================
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[2], mouth[10])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

def extract_eye_roi(frame, eye_points):
    x, y, w, h = cv2.boundingRect(eye_points)
    pad = 5
    return frame[y-pad:y+h+pad, x-pad:x+w+pad]

def preprocess_eye(eye_img):
    eye_img = cv2.resize(eye_img, (IMG_SIZE, IMG_SIZE))
    eye_img = eye_img / 255.0
    return np.expand_dims(eye_img, axis=0)

# ==============================
# VIDEO STREAM
# ==============================
cap = cv2.VideoCapture(0)

cnn_start = None
ear_start = None
mar_start = None
status = "ALERT"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        # =======================
        # EAR & MAR
        # =======================
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # =======================
        # CNN EYE STATE
        # =======================
        eye_roi = extract_eye_roi(frame, leftEye)

        if eye_roi.size != 0:
            eye_input = preprocess_eye(eye_roi)
            prob_sleepy = cnn_model.predict(eye_input, verbose=0)[0][0]
            eye_state = "SLEEPY" if prob_sleepy >= CNN_THRESHOLD else "AWAKE"
        else:
            eye_state = "UNKNOWN"
            prob_sleepy = 0.0

        # =======================
        # TEMPORAL LOGIC
        # =======================
        status = "ALERT"

        # CNN-based
        if eye_state == "SLEEPY":
            cnn_start = cnn_start or time.time()
            if time.time() - cnn_start >= CNN_TIME:
                status = "DROWSY"
        else:
            cnn_start = None

        # EAR-based
        if ear < EAR_THRESHOLD:
            ear_start = ear_start or time.time()
            if time.time() - ear_start >= EAR_TIME:
                status = "DROWSY"
        else:
            ear_start = None

        # MAR-based
        if mar > MAR_THRESHOLD:
            mar_start = mar_start or time.time()
            if time.time() - mar_start >= MAR_TIME:
                status = "DROWSY"
        else:
            mar_start = None

        # =======================
        # ALARM LOGIC (EVENT-BASED)
        # =======================
        if status == "DROWSY" and not alarm_on:
            winsound.Beep(ALARM_FREQ, ALARM_DURATION)
            alarm_on = True

        if status == "ALERT":
            alarm_on = False

        # =======================
        # VISUALIZATION
        # =======================
        cv2.putText(frame, f"CNN: {eye_state} ({prob_sleepy:.2f})", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        cv2.putText(frame, f"EAR: {ear:.2f}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"MAR: {mar:.2f}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

        cv2.putText(frame, f"STATUS: {status}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0,0,255) if status == "DROWSY" else (0,255,0), 3)

        if alarm_on:
            cv2.putText(frame, "!!! WARNING !!!", (350, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (0,200,255), 1)

    cv2.imshow("Hybrid Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
