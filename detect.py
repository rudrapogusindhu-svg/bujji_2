from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("best.pt")

# Input image
image_path = "test.jpg"

# Prediction
results = model(image_path)

# Show result
for result in results:
    result.show()

print("Detection completed")