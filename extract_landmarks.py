import cv2
import mediapipe as mp
import os
import pandas as pd
import numpy as np

# ===============================
# FUNCTION TO CALCULATE ANGLE
# ===============================
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle

# ===============================
# PATH TO TRAINING VIDEOS
# ===============================
base_path = "videos/training"  # Make sure this folder exists with subfolders for each activity

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

all_data = []

# ===============================
# PROCESS EACH ACTIVITY FOLDER
# ===============================
for activity in os.listdir(base_path):
    activity_path = os.path.join(base_path, activity)
    if not os.path.isdir(activity_path):
        continue

    for video_file in os.listdir(activity_path):
        video_path = os.path.join(activity_path, video_file)
        cap = cv2.VideoCapture(video_path)

        frame_skip = 5  # process every 5th frame
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % frame_skip == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb_frame)

                if result.pose_landmarks:
                    l = result.pose_landmarks.landmark

                    # Calculate multiple angles (matching training features)
                    left_elbow = calculate_angle(
                        [l[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, l[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, l[mp_pose.PoseLandmark.LEFT_ELBOW.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_WRIST.value].x, l[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                    )

                    right_elbow = calculate_angle(
                        [l[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, l[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, l[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, l[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                    )

                    left_knee = calculate_angle(
                        [l[mp_pose.PoseLandmark.LEFT_HIP.value].x, l[mp_pose.PoseLandmark.LEFT_HIP.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_KNEE.value].x, l[mp_pose.PoseLandmark.LEFT_KNEE.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, l[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                    )

                    right_knee = calculate_angle(
                        [l[mp_pose.PoseLandmark.RIGHT_HIP.value].x, l[mp_pose.PoseLandmark.RIGHT_HIP.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, l[mp_pose.PoseLandmark.RIGHT_KNEE.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, l[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                    )

                    left_shoulder = calculate_angle(
                        [l[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, l[mp_pose.PoseLandmark.LEFT_ELBOW.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, l[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y],
                        [l[mp_pose.PoseLandmark.LEFT_HIP.value].x, l[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                    )

                    right_shoulder = calculate_angle(
                        [l[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, l[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, l[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y],
                        [l[mp_pose.PoseLandmark.RIGHT_HIP.value].x, l[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                    )

                    features = [left_elbow, right_elbow, left_knee, right_knee, left_shoulder, right_shoulder, activity]
                    all_data.append(features)

            count += 1

        cap.release()
        print(f"Processed video: {video_file}")

# ===============================
# SAVE CSV FILE
# ===============================
columns = ['left_elbow', 'right_elbow', 'left_knee', 'right_knee', 'left_shoulder', 'right_shoulder', 'label']
df = pd.DataFrame(all_data, columns=columns)
df.to_csv("training_data.csv", index=False)

print("training_data.csv created successfully with angle features!")