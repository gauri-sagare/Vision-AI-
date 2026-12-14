import mediapipe as mp

# Check if 'solutions' exists
if hasattr(mp, "solutions"):
    print("MediaPipe is installed correctly and 'solutions' exists ")
else:
    print("MediaPipe not installed correctly ")