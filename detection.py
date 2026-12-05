import cv2
from datetime import datetime
from ultralytics import YOLO

model = YOLO("models/best.pt")

# 0 = webcam
# camera = cv2.VideoCapture(0)

# RTSP URL for an IP camera
rtsp_url = "rtsp://aiot:123456789@IP:8080/h264.sdp"

video_path = "dataset/waste_video.mp4"
camera = cv2.VideoCapture(rtsp_url)


while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.5,
        verbose=False
    )

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            detection = {
            "device_id": "camera_01",
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(confidence, 2),
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds")
        }
            print(detection)

        annotated_frame = result.plot()

    cv2.imshow("AIoT Waste Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
