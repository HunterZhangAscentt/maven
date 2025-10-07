
from ultralytics import YOLO
import os

DATA_YAML = r"C:\Users\570444\source\repos\MAVEN\configs\test.yaml"
VAL_IMAGES = r"C:\Users\570444\source\repos\MAVEN\data\images\val"
RESULTS_DIR = r"C:\Users\570444\source\repos\MAVEN\results"

# Load a pretrained YOLO11n model
model = YOLO("yolo11n.pt")

# Train the model on the COCO8 dataset for 100 epochs
train_results = model.train(
    data="./configs/test.yaml",  # Path to dataset configuration file
    epochs=10,  # Number of training epochs
    imgsz=640,  # Image size for training
    device="cpu",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
)

# Evaluate the model's performance on the validation set
metrics = model.val(
    data=DATA_YAML,
    split="val",                 # Evaluate using validation split
    imgsz=640,
    project=RESULTS_DIR,
    name="val_eval",
    save_json=True,              # COCO-style metrics
    save_txt=True,               # Save prediction .txts
    save_conf=True,              # Include confidences
    exist_ok=True                # Allow overwriting existing folder
)

print("✅ Validation metrics:")
print(metrics)

# Perform object detection on an image
#results = model("path/to/image.jpg")  # Predict on an image
#results[0].show()  # Display results


predict_results = model.predict(
    source=VAL_IMAGES,
    save=True,                  # Save annotated predictions
    save_txt=True,              # Save YOLO-format .txt outputs
    save_conf=True,             # Include confidences in txt
    imgsz=640,
    project=RESULTS_DIR,
    name="predictions",
    exist_ok=True,
    device="cpu"
)

print("✅ Predictions complete.")
print(f"💾 All results saved under: {os.path.abspath(RESULTS_DIR)}")

# Export the model to ONNX format for deployment
path = model.export(format="onnx")  # Returns the path to the exported model