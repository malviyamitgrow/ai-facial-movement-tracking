import cv2
import time

def draw_landmarks(frame, landmarks):
    h, w, _ = frame.shape
    for landmark in landmarks.landmark:
        x, y = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(frame, (x, y), 1, (255, 0, 0), -1)

def calculate_fps(prev_time):
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    return fps, curr_time
