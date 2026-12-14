Figures from the final runs (test set, 4,306 images):
- `qualitative.png`: same test images, ground truth vs YOLOv8n vs YOLO26n
- `confusion_matrix_test_counts.png`: YOLOv8n box-level confusion matrix at confidence 0.25
- `curves.png`: validation mAP@0.5 and training box loss per epoch, both models
- `operating_curve.png`: fires caught vs false-alarm rate as the alarm threshold rises

Full CSV outputs (per-image predictions, night metrics, statistics) are written to Google Drive by the notebook.
