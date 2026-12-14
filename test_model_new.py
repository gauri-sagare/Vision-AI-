import cv2
import mediapipe as mp
import numpy as np
import joblib
import os
import glob

# ---------------- LOAD MODEL ----------------
model = joblib.load("activity_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

SAFE_ACTIVITIES = ["walking", "jogging", "cycling", "yoga"]

# ---------------- MEDIAPIPE ----------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle

# ---------------- VIDEO PATH ----------------
test_folder = os.path.join(os.getcwd(), "videos", "test")

video_paths = []
for root, dirs, files in os.walk(test_folder):
    for file in files:
        if file.lower().endswith(".mp4"):
            video_paths.append(os.path.join(root, file))

print("Total test videos found:", len(video_paths))

# ---------------- PROCESS VIDEOS ----------------
for video_path in video_paths:

    print("Processing:", video_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_path)
        continue

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        label = "Detecting..."
        status = "Detecting..."
        color = (0, 255, 255)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

            def get_point(p):
                return [lm[p.value].x, lm[p.value].y]

            try:
                left_elbow = calculate_angle(
                    get_point(mp_pose.PoseLandmark.LEFT_SHOULDER),
                    get_point(mp_pose.PoseLandmark.LEFT_ELBOW),
                    get_point(mp_pose.PoseLandmark.LEFT_WRIST)
                )

                right_elbow = calculate_angle(
                    get_point(mp_pose.PoseLandmark.RIGHT_SHOULDER),
                    get_point(mp_pose.PoseLandmark.RIGHT_ELBOW),
                    get_point(mp_pose.PoseLandmark.RIGHT_WRIST)
                )

                left_knee = calculate_angle(
                    get_point(mp_pose.PoseLandmark.LEFT_HIP),
                    get_point(mp_pose.PoseLandmark.LEFT_KNEE),
                    get_point(mp_pose.PoseLandmark.LEFT_ANKLE)
                )

                right_knee = calculate_angle(
                    get_point(mp_pose.PoseLandmark.RIGHT_HIP),
                    get_point(mp_pose.PoseLandmark.RIGHT_KNEE),
                    get_point(mp_pose.PoseLandmark.RIGHT_ANKLE)
                )

                left_shoulder = calculate_angle(
                    get_point(mp_pose.PoseLandmark.LEFT_ELBOW),
                    get_point(mp_pose.PoseLandmark.LEFT_SHOULDER),
                    get_point(mp_pose.PoseLandmark.LEFT_HIP)
                )

                right_shoulder = calculate_angle(
                    get_point(mp_pose.PoseLandmark.RIGHT_ELBOW),
                    get_point(mp_pose.PoseLandmark.RIGHT_SHOULDER),
                    get_point(mp_pose.PoseLandmark.RIGHT_HIP)
                )

                features = np.array([[
                    left_elbow,
                    right_elbow,
                    left_knee,
                    right_knee,
                    left_shoulder,
                    right_shoulder
                ]])

                prediction = model.predict(features)
                label = label_encoder.inverse_transform(prediction)[0]

                if label.lower() in SAFE_ACTIVITIES:
                    status = "SAFE"
                    color = (0, 255, 0)
                else:
                    status = "UNSAFE"
                    color = (0, 0, 255)

            except:
                pass

        # -------- DISPLAY SAFE / UNSAFE --------
        if status == "SAFE":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.rectangle(frame, (15, 15), (300, 100), color, -1)

        cv2.putText(frame,
                    status,
                    (60, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    3)

        cv2.imshow("AI Surveillance System", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()

cv2.destroyAllWindows()
print("All videos processed successfully.")