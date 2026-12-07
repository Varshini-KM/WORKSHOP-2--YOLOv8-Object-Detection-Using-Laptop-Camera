# YOLOv8 Object Detection Using Laptop Camera
## NAME :  VARSHINI K M
## REG NO : 212225240179
## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## CODE
```PYTHON
import time
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # downloads automatically the first time

def show(image, title):
    plt.figure(figsize=(10, 7))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # OpenCV is BGR
    plt.title(title)
    plt.axis("off")
    plt.show()

def capture(filename, wait=5):
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError("Camera not opened. Close other camera apps and check permissions.")
    frame = None
    start = time.time()
    try:
        while time.time() - start < wait:
            ok, img = cam.read()
            if not ok:
                continue
            frame = img
            left = int(wait - (time.time() - start)) + 1
            preview = img.copy()
            cv2.putText(preview, str(left), (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            cv2.imshow("Preview", preview)
            cv2.waitKey(1)
    finally:
        cam.release()
        cv2.destroyAllWindows()
    if frame is None:
        raise RuntimeError("No image captured.")
    cv2.imwrite(filename, frame)
    return frame

def detect(image, filename):
    result = model(image, verbose=False)[0]
    output = result.plot()            # boxes + labels
    cv2.imwrite(filename, output)
    show(output, "YOLOv8 Detection")
    if len(result.boxes) == 0:
        print("No objects detected.")
    for box in result.boxes:
        print(f"{model.names[int(box.cls[0])]} : {float(box.conf[0]):.2f}")

def run_scene(n):
    image = capture(f"original_{n}.jpg")
    show(image, f"Captured Image - Scene {n}")
    detect(image, f"output_{n}.jpg")

# Scene 1
run_scene(1)

# Scene 2
run_scene(2)

# Scene 3
run_scene(3)
```

## OUTPUT:
<img width="490" height="755" alt="image" src="https://github.com/user-attachments/assets/0e265a6a-1954-46d2-9fae-ab9fc27bb839" />
<img width="503" height="758" alt="image" src="https://github.com/user-attachments/assets/a33344f5-15be-4d6a-add2-86f03ce34b46" />
<img width="492" height="747" alt="image" src="https://github.com/user-attachments/assets/7000a838-d22f-4457-8fbc-d91a025e3d33" />

## RESULT:

THUS,To access the **laptop camera**, capture an image, and detect objects using **YOLOv8** IS DONE SUCCESSFULLY.
