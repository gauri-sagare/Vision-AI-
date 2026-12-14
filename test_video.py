import cv2
import numpy as np
import mediapipe as mp
import joblib
import os

# ---------------------------
# Load model
# ---------------------------
model = joblib.load("pose_model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

# ---------------------------
# Angle function
# ---------------------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle

# ---------------------------
# Initialize MediaPipe
# ---------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# ---------------------------
# Test Folder Path
# ---------------------------
test_folder = "videos/test"

# Loop through each activity
for activity in os.listdir(test_folder):

    activity_path = os.path.join(test_folder, activity)

    if not os.path.isdir(activity_path):
        continue

    print("\nTesting Activity:", activity)

    for video_file in os.listdir(activity_path):

        video_path = os.path.join(activity_path, video_file)

        print("Processing:", video_file)

        cap = cv2.VideoCapture(video_path)

        correct = 0
        total = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(image)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks.landmark

                left_elbow = calculate_angle(
                    [landmarks[11].x, landmarks[11].y],
                    [landmarks[13].x, landmarks[13].y],
                    [landmarks[15].x, landmarks[15].y]
                )

                right_elbow = calculate_angle(
                    [landmarks[12].x, landmarks[12].y],
                    [landmarks[14].x, landmarks[14].y],
                    [landmarks[16].x, landmarks[16].y]
                )

                left_knee = calculate_angle(
                    [landmarks[23].x, landmarks[23].y],
                    [landmarks[25].x, landmarks[25].y],
                    [landmarks[27].x, landmarks[27].y]
                )

                right_knee = calculate_angle(
                    [landmarks[24].x, landmarks[24].y],
                    [landmarks[26].x, landmarks[26].y],
                    [landmarks[28].x, landmarks[28].y]
                )
                left_shoulder = calculate_angle(
                [landmarks[13].x, landmarks[13].y],
                [landmarks[11].x, landmarks[11].y],
                [landmarks[23].x, landmarks[23].y]
                )

                right_shoulder = calculate_angle(
                [landmarks[14].x, landmarks[14].y],
                [landmarks[12].x, landmarks[12].y],
                [landmarks[24].x, landmarks[24].y]
                )

                features = np.array([[left_elbow, right_elbow, left_knee, right_knee,left_shoulder,right_shoulder]])
                features = scaler.transform(features)

                prediction = model.predict(features)
                label = le.inverse_transform(prediction)[0]

                total += 1
                if label == activity:
                    correct += 1

        cap.release()

        if total > 0:
            accuracy = (correct / total) * 100
            print(f"Video Accuracy: {accuracy:.2f}%")
        else:
            print("No pose detected.")

print("\nTesting Completed.")