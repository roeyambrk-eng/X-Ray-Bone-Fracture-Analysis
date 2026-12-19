
# X-Ray Bone Fracture Analysis

A web-based decision-support prototype that detects suspected bone fractures in X-ray images using YOLO11n, and keeps a physician in control of the final decision.

Educational prototype only. 
Live application: https://x-ray-bone-fracture-analysis-xu3cwzv7rioxczd8iutcdx.streamlit.app/

Full project report (PDF):[project report](projeProject_Report.pdf)

# Application interface
![Application interface](Interface.png)

# About the project

- Fractures are common injuries, and reading radiographs depends on the attention of the reader: subtle fractures can be missed. This project acts as a second reader. It analyses an X-ray with an object-detection model, draws bounding boxes with confidence scores, and lets a physician confirm, reject, or correct each finding.

- The application works in desktop and mobile browsers and accepts original X-ray files, phone photos of X-rays, and live camera images.

# Features
- Fracture detection with YOLO11n: bounding boxes and confidence scores.
- Two-level confidence: high-confidence findings and "possible findings that need review". NO DETECTION never means the bone is normal.
- Image-quality check: sharpness, glare and contrast, with advice (informational only).
- Display filters: Original, CLAHE and Inverted (for the human reader only; the model never sees them).
- Visual aids: detection-confidence heatmap and an interactive 3D brightness relief.
- Physician workspace (password protected): case verdict, confirm or reject each detection, add a missed fracture, and export corrected cases as YOLO-format training samples.
- PDF report with a preview before download.
