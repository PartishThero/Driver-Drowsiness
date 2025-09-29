#!/usr/bin/env python3

import cv2
import numpy as np
import mediapipe as mp
import time
import sys
import platform
 
def beep():
    if platform.system() == "Windows":
        try:
            import winsound
            winsound.Beep(2500, 300)  
        except Exception:
            pass
    else:
        
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass

EAR_THRESHOLD = 0.24       
CONSEC_FRAMES = 15         
SMOOTHING_ALPHA = 0.3      
MAX_FPS_DRAW = 60          


LEFT_EYE = {"left":33, "right":133, "top":159, "bottom":145}
RIGHT_EYE = {"left":362, "right":263, "top":386, "bottom":374}

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio_like(landmarks, eye, w, h):
    
    def pix(idx):
        lm = landmarks[idx]
        return (lm.x * w, lm.y * h)
    left = pix(eye["left"])
    right = pix(eye["right"])
    top = pix(eye["top"])
    bottom = pix(eye["bottom"])
    
    horiz = euclidean(left, right) + 1e-6
    vert = euclidean(top, bottom)
    return float(vert / horiz)

def draw_alert_border(frame, on=True):
    if not on: return
    h, w = frame.shape[:2]
    thickness = int(min(h, w) * 0.02)
    cv2.rectangle(frame, (0,0), (w-1, h-1), (0,0,255), thickness)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Exiting.")
        sys.exit(1)


    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ear_smooth = None
    closed_counter = 0
    last_draw_time = 0.0
    alert = False

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False, 
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed. Exiting.")
                break

            frame = cv2.flip(frame, 1)  
            h, w = frame.shape[:2]

           
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = face_mesh.process(rgb)
            rgb.flags.writeable = True

            ear = None
            if res.multi_face_landmarks:
                face_landmarks = res.multi_face_landmarks[0]
                lmk = face_landmarks.landmark

                left_ear = eye_aspect_ratio_like(lmk, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio_like(lmk, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0

                if ear_smooth is None:
                    ear_smooth = ear
                else:
                    ear_smooth = SMOOTHING_ALPHA * ear + (1 - SMOOTHING_ALPHA) * ear_smooth

                if ear_smooth < EAR_THRESHOLD:
                    closed_counter += 1
                else:
                    closed_counter = 0

                alert = closed_counter >= CONSEC_FRAMES

                for idx in [LEFT_EYE["left"], LEFT_EYE["right"], LEFT_EYE["top"], LEFT_EYE["bottom"],
                            RIGHT_EYE["left"], RIGHT_EYE["right"], RIGHT_EYE["top"], RIGHT_EYE["bottom"]]:
                    pt = lmk[idx]
                    cv2.circle(frame, (int(pt.x*w), int(pt.y*h)), 2, (0,255,0), -1)
            else:
                ear_smooth = ear_smooth if ear_smooth is not None else None
                closed_counter = 0
                alert = False

         
            now = time.time()
            if now - last_draw_time > 1.0 / MAX_FPS_DRAW:
                status_text = "WAKE THE FUCK UP MAN" if alert else "You good"
                color = (0,0,255) if alert else (0,200,0)
                cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
                if ear_smooth is not None:
                    cv2.putText(frame, f"EAR~: {ear_smooth:.3f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Thresh: {EAR_THRESHOLD:.2f}  ClosedFrames: {closed_counter}/{CONSEC_FRAMES}", (20, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
                last_draw_time = now

            if alert:
                draw_alert_border(frame, on=True)
                beep()

            cv2.imshow("Driver Drowsiness Detection (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
