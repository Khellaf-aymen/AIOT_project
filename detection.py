
import cv2
import requests
import time
from ultralytics import YOLO
import os
from dotenv import load_dotenv
# Configuration
model = YOLO("models/best.pt")


load_dotenv()

rtsp_url = os.getenv("RTSP_URL")
api_key = os.getenv("THINGSPEAK_API_KEY")
video_path = os.getenv("VIDEO_PATH")

if not rtsp_url or not api_key or not video_path:
    raise ValueError("Missing required environment variables")

simulate = True  # True = MP4, False = RTSP

camera = cv2.VideoCapture(video_path if simulate else rtsp_url)

if not camera.isOpened():
    raise RuntimeError("Could not open video source")

last_sent = time.monotonic()
send_interval = 20

while camera.isOpened():

    success, frame = camera.read()

    if not success:
        if simulate:
            print("Video finished")
        else:
            print("Camera connection failed")
        break

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.5,
        verbose=False
    )

    counts = [0] * 8

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            if 0 <= class_id < 8:
                counts[class_id] += 1

        cv2.imshow("AIoT Waste Detection", result.plot())

    if time.monotonic() - last_sent >= send_interval:

        data = {
            "api_key": api_key,
            "field1": counts[0],  # PET
            "field2": counts[1],  # HDPE
            "field3": counts[2],  # Mixed Soft Plastic
            "field4": counts[3],  # ECAL
            "field5": counts[4],  # Metal
            "field6": counts[5],  # Cardboard
            "field7": counts[6],  # Mixed Rigid Plastic
            "field8": counts[7]   # PET Oil
        }

        response = requests.post(
            "https://api.thingspeak.com/update",
            data=data,
            timeout=10
        )

        print("ThingSpeak response:", response.text)
        print("Current detections:", counts)

        last_sent = time.monotonic()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
