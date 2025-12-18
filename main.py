import cv2
import dlib
import time
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist
from tensorflow.keras.models import load_model

# =========================
# CONFIGURATION
# =========================
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.8
CNN_THRESHOLD = 0.6

EAR_TIME = 2.0     # seconds
MAR_TIME = 2.0
CNN_TIME = 2.0

IMG_SIZE = 64

# =========================
# LOAD CNN MODEL
# =========================
cnn_model = load_model("cnn_eye_state.h5")
cnn_model.compile()  # suppress warning

# =========================
# DLIB MODELS
# =========================
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# =========================
# HELPER FUNCTIONS
# =========================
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

def preprocess_eye(eye_img):
    eye_img = cv2.resize(eye_img, (IMG_SIZE, IMG_SIZE))
    eye_img = eye_img / 255.0
    return np.expand_dims(eye_img, axis=0)

# =========================
# VIDEO STREAM
# =========================
cap = cv2.VideoCapture(0)

ear_start = None
mar_start = None
cnn_start = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    status = "ALERT"   # 🔴 RESET SETIAP FRAME

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # =========================
        # CNN EYE CLASSIFICATION
        # =========================
        (x, y, w, h) = face_utils.rect_to_bb(face)
        eye_crop = frame[y:y+h, x:x+w]

        eye_crop = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
        eye_input = preprocess_eye(eye_crop)

        prob = cnn_model.predict(eye_input, verbose=0)[0][0]
        eye_state = "OPEN" if prob >= CNN_THRESHOLD else "CLOSED"

        # =========================
        # DROWSINESS FLAGS
        # =========================
        drowsy_ear = False
        drowsy_mar = False
        drowsy_cnn = False

        # EAR
        if ear < EAR_THRESHOLD:
            if ear_start is None:
                ear_start = time.time()
            elif time.time() - ear_start >= EAR_TIME:
                drowsy_ear = True
        else:
            ear_start = None

        # MAR
        if mar > MAR_THRESHOLD:
            if mar_start is None:
                mar_start = time.time()
            elif time.time() - mar_start >= MAR_TIME:
                drowsy_mar = True
        else:
            mar_start = None

        # CNN
        if eye_state == "CLOSED":
            if cnn_start is None:
                cnn_start = time.time()
            elif time.time() - cnn_start >= CNN_TIME:
                drowsy_cnn = True
        else:
            cnn_start = None

        # =========================
        # FINAL DECISION
        # =========================
        if drowsy_ear or drowsy_mar or drowsy_cnn:
            status = "DROWSY"

        # =========================
        # VISUALIZATION
        # =========================
        cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        cv2.putText(frame, f"CNN Eye: {eye_state} ({prob:.2f})", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(frame, f"STATUS: {status}", (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0,0,255) if status=="DROWSY" else (0,255,0), 3)

        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (255,0,0), 1)

    cv2.imshow("Driver Drowsiness Detection - Hybrid CNN", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
