import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from sklearn.metrics import precision_recall_curve, average_precision_score

# ----------------- Load Model -----------------
model = YOLO("yolov8n.pt")

# ----------------- Load Test Dataset -----------------
# Assumes images in 'test/images/' and labels in 'test/labels/' in YOLO format
image_dir = "test/images"
label_dir = "test/labels"
image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]

all_gt = []
all_scores = []
all_preds = []

for img_file in image_files:
    img_path = os.path.join(image_dir, img_file)
    label_path = os.path.join(label_dir, img_file.replace(".jpg", ".txt").replace(".png", ".txt"))

    # Load image
    img = cv2.imread(img_path)

    # Load ground truth boxes
    gt_boxes = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                cls, x, y, w, h = map(float, line.strip().split())
                gt_boxes.append((cls, x, y, w, h))
    all_gt.append(len(gt_boxes))

    # Run prediction
    results = model.predict(img, conf=0.3)[0]
    pred_boxes = results.boxes.xywh.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()

    all_preds.extend([1] * len(pred_boxes))  # assume all predictions are positive
    all_scores.extend(scores)

# ----------------- Compute Precision-Recall -----------------
y_true = [1] * sum(all_gt) + [0] * (len(all_preds) - sum(all_gt))
y_scores = all_scores

precision, recall, _ = precision_recall_curve(y_true, y_scores)
ap = average_precision_score(y_true, y_scores)

# ----------------- Plot Precision-Recall Curve -----------------
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, marker='.', label=f"YOLOv8 (AP={ap:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
