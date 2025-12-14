import cv2
import math as m
import mediapipe as mp
import warnings
from gtts import gTTS
from playsound import playsound
import os
import tempfile
import threading

warnings.filterwarnings("ignore")

mp_pose = mp.solutions.pose
mp_holistic = mp.solutions.holistic


def findDistance(x1, y1, x2, y2):
    dist = m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return dist


def findAngle(x1, y1, x2, y2):
    theta = m.acos((y2 - y1) * (-y1) / (m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) * y1))
    degree = int(180 / m.pi) * theta
    return degree


_warning_audio_path = os.path.join(tempfile.gettempdir(), "posture_warning.mp3")

if not os.path.exists(_warning_audio_path):
    tts_obj = gTTS("You have been not sitting properly over a long period of time")
    tts_obj.save(_warning_audio_path)


def sendWarning():
    def _play():
        playsound(_warning_audio_path)

    threading.Thread(target=_play, daemon=True).start()


good_frames = 0
bad_frames = 0

warning_already_spoken = False
BAD_FRAMES_THRESHOLD = 900 # ~30 seconds at 30fps
current_state = "good"

font = cv2.FONT_HERSHEY_SIMPLEX

blue = (255, 127, 0)
red = (50, 50, 255)
green = (127, 255, 0)
dark_blue = (127, 20, 0)
light_green = (127, 233, 100)
yellow = (0, 255, 255)
pink = (255, 0, 255)

pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

fps_cap = int(cap.get(cv2.CAP_PROP_FPS))
if fps_cap <= 0:
    fps_cap = 30
fps = float(fps_cap)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_size = (width, height)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_output = cv2.VideoWriter("output.mp4", fourcc, fps_cap, frame_size)

print("Processing..")
while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Null.Frames")
        break

    h, w = image.shape[:2]

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    keypoints = pose.process(image_rgb)
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    lm = keypoints.pose_landmarks
    if lm is None:
        cv2.putText(image, "No Pose Detected", (30, 30), font, 0.9, (0, 0, 255), 2)
        video_output.write(image)
        cv2.imshow("Posture corrector", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    lmPose = mp_pose.PoseLandmark

    l_shldr_x = int(lm.landmark[lmPose.LEFT_SHOULDER].x * w)
    l_shldr_y = int(lm.landmark[lmPose.LEFT_SHOULDER].y * h)
    r_shldr_x = int(lm.landmark[lmPose.RIGHT_SHOULDER].x * w)
    r_shldr_y = int(lm.landmark[lmPose.RIGHT_SHOULDER].y * h)
    l_ear_x = int(lm.landmark[lmPose.LEFT_EAR].x * w)
    l_ear_y = int(lm.landmark[lmPose.LEFT_EAR].y * h)
    l_hip_x = int(lm.landmark[lmPose.LEFT_HIP].x * w)
    l_hip_y = int(lm.landmark[lmPose.LEFT_HIP].y * h)

    offset = findDistance(l_shldr_x, l_shldr_y, r_shldr_x, r_shldr_y)

    if offset < 100:
        cv2.putText(image, f"{int(offset)} Aligned", (w - 150, 30), font, 0.9, green, 2)
    else:
        cv2.putText(image, f"{int(offset)} Not Aligned", (w - 260, 30), font, 0.9, red, 2)

    neck_inclination = findAngle(l_shldr_x, l_shldr_y, l_ear_x, l_ear_y)
    torso_inclination = findAngle(l_hip_x, l_hip_y, l_shldr_x, l_shldr_y)

    cv2.circle(image, (l_shldr_x, l_shldr_y), 7, yellow, -1)
    cv2.circle(image, (l_ear_x, l_ear_y), 7, yellow, -1)
    cv2.circle(image, (l_shldr_x, l_shldr_y - 100), 7, yellow, -1)
    cv2.circle(image, (r_shldr_x, r_shldr_y), 7, pink, -1)
    cv2.circle(image, (l_hip_x, l_hip_y), 7, yellow, -1)
    cv2.circle(image, (l_hip_x, l_hip_y - 100), 7, yellow, -1)

    angle_text_string = f"Neck : {int(neck_inclination)}  Torso : {int(torso_inclination)}"

    posture_good = (neck_inclination < 40 and torso_inclination < 10)

    if posture_good:
        if current_state != "good":
            bad_frames = 0
            warning_already_spoken = False
        current_state = "good"
        good_frames += 1

        cv2.putText(image, angle_text_string, (10, 30), font, 0.9, light_green, 2)
        cv2.putText(image, str(int(neck_inclination)), (l_shldr_x + 10, l_shldr_y), font, 0.9, light_green, 2)
        cv2.putText(image, str(int(torso_inclination)), (l_hip_x + 10, l_hip_y), font, 0.9, light_green, 2)

        cv2.line(image, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), green, 4)
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), green, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), green, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), green, 4)

    else:
        if current_state != "bad":
            bad_frames = 0
        current_state = "bad"
        bad_frames += 1
        good_frames = 0

        cv2.putText(image, angle_text_string, (10, 30), font, 0.9, red, 2)
        cv2.putText(image, str(int(neck_inclination)), (l_shldr_x + 10, l_shldr_y), font, 0.9, red, 2)
        cv2.putText(image, str(int(torso_inclination)), (l_hip_x + 10, l_hip_y), font, 0.9, red, 2)

        cv2.line(image, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), red, 4)
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), red, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), red, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), red, 4)

    good_time = (1 / fps) * good_frames if fps > 0 else 0
    bad_time = (1 / fps) * bad_frames if fps > 0 else 0

    if good_time > 0:
        time_string_good = f"Good Posture Time : {round(good_time, 1)}s"
        cv2.putText(image, time_string_good, (10, h - 20), font, 0.9, green, 2)
    else:
        time_string_bad = f"Bad Posture Time : {round(bad_time, 1)}s"
        cv2.putText(image, time_string_bad, (10, h - 20), font, 0.9, red, 2)

    if current_state == "bad" and bad_frames >= BAD_FRAMES_THRESHOLD and not warning_already_spoken:
        sendWarning()
        warning_already_spoken = True

    video_output.write(image)

    cv2.imshow("Posture corrector", image)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

print("Finished.")

cap.release()
video_output.release()
cv2.destroyAllWindows()
