import cv2
from ultralytics import YOLO

print("📥 Initializing pre-trained object tracking model...")
model = YOLO('yolov8n.pt') 

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not access webcam stream.")
    exit()

print("🎥 Live stream started. Press 'q' on your keyboard to close the video window.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model.track(frame, persist=True, verbose=False)

    annotated_frame = results[0].plot()

    cv2.imshow("CodeAlpha AI Task 4 - Real-Time Object Detection & Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Webcam session terminated successfully.")