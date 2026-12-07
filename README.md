# F1 Flag Detection

## Project Overview
An object detection project using Python, OpenCV and YOLO to identify racing flags in Formula 1-style images.

## Technologies Used
- Python
- OpenCV
- NumPy
- Matplotlib
- Ultralytics YOLO

## Project Progress

### Day 1 – Environment Setup
- Set up Python environment.
- Installed required libraries.

### Day 2 – Image Processing
- Loaded images using OpenCV.
- Converted images to grayscale and HSV.
- Created colour masks.
- Detected contours.

### Day 3 – YOLO Introduction
- Loaded a pretrained YOLO model.
- Detected objects in images.
- Learned about bounding boxes and confidence scores.

### Day 4 – Yellow Flag Detection
- Created a yellow-flag dataset.
- Annotated images using Make Sense.
- Created YOLO labels and data.yaml.
- Trained a custom YOLO model.
- Tested yellow-flag detection.

## Current Status
Initial yellow-flag detection model trained. More images and testing are needed to improve reliability.

## Future Work
- Detect red flags.
- Detect green flags.
- Detect blue flags.
- Expand the dataset.
- Evaluate model performance on unseen images.

### Day 5 – Multi-Class F1 Flag Detection
- Expanded the dataset to four flag classes.
- Yellow flag – Class ID 0.
- Red flag – Class ID 1.
- Green flag – Class ID 2.
- Blue flag – Class ID 3.
- Annotated images using YOLO format.
- Trained a four-class YOLO model for 50 epochs.
- Tested all four flag colours.
- Achieved successful individual test detections.  

### Day 6 – Dataset Expansion and Model Evaluation

- Expanded the dataset to 140 images.
- Prepared 30 training and 5 validation images per flag class.
- Annotated all images using YOLO format.
- Trained an improved four-class YOLO model.
- Tested the model on 8 previously unseen images.
- Successfully detected Yellow, Red, Green and Blue flags.
- Evaluated predictions using a 0.25 confidence threshold.

### Day 7 – F1 Video Flag Detection

- Used OpenCV to read and analyse F1 racing videos.
- Extracted video properties such as FPS, resolution and frame count.
- Processed video frames using the trained YOLO model.
- Detected Yellow flags in video frames.
- Tested negative video footage with no visible flags.
- Generated an output video with bounding boxes.
- Saved processed video results locally.

### Day 8 – Model Evaluation and False Positive Analysis

- Evaluated the four-class YOLO model using different confidence thresholds.
- Compared predictions at 0.25, 0.50 and 0.75 confidence.
- Analysed 300 video frames.
- Compared detection counts across confidence thresholds.
- Identified false positive detections.
- Found orange marshal uniforms incorrectly classified as Red flags.
- Found yellow racing car details incorrectly classified as Yellow flags.
- Identified hard-negative training as a future improvement.
## Day 9 – Hard-Negative Training

- Added 25 negative images (20 training and 5 validation).
- Included empty YOLO label files for all negative images.
- Combined negative images with the existing four-class F1 flag dataset.
- Fine-tuned the Day 6 model using the expanded dataset.
- Focused on reducing false detections of objects that resemble F1 flags.

**Training Configuration:**
- Model: YOLOv8n
- Epochs: 50
- Image size: 640 × 640
- Batch size: 2
- Training device: CPU

**Validation Results:**
- Precision: 97.7%
- Recall: 100%
- mAP50: 100%
- mAP50-95: 83.3%

- Tested the Day 9 model on F1 racing videos.
- Identified false detections involving sponsor advertisements and car details.
- Found that additional targeted negative examples were needed to improve reliability.

## Day 10 – Targeted Hard-Negative Training

- Added another 25 targeted negative images (20 training and 5 validation).
- Focused on sponsor advertisements, red and yellow car bodywork, orange marshal uniforms, pit lanes and trackside scenes.
- Created matching empty YOLO label files for all negative images.
- Fine-tuned the Day 9 best model using the expanded dataset.
- Preserved previous training runs for model comparison.

**Training Configuration:**
- Model: YOLOv8n (fine-tuned from Day 9 best model)
- Epochs: 50
- Image size: 640 × 640
- Batch size: 2
- Training device: CPU

**Validation Results:**
- Precision: 98.17%
- Recall: 100%
- mAP50: 100%
- mAP50-95: 82.01%

- Successfully completed targeted hard-negative training.
- Saved the best model for further evaluation.
- Video-based comparison against the Day 9 model is the next step.

**Note:** Validation metrics are based on a relatively small dataset and do not guarantee reliable performance on unseen real-world F1 footage. Further video testing is required.
## Day 11 – Model Comparison and False-Positive Analysis

- Created `src/day11_compare.py` to compare the Day 9 and Day 10 YOLO models.
- Tested both models on the same negative Turkish GP video and positive Yellow Flag video.
- Used a confidence threshold of 0.25.
- Analysed the first 10 seconds of each video, processing every second frame.
- Generated annotated comparison videos and a CSV report.

**Negative Video – Turkish GP**

| Metric | Day 9 | Day 10 |
|---|---:|---:|
| Frames checked | 300 | 300 |
| Frames with detections | 2 | 32 |
| Total detections | 2 | 32 |
| Main predicted class | Blue | Red |

**Positive Video – Yellow Flag**

| Metric | Day 9 | Day 10 |
|---|---:|---:|
| Frames checked | 150 | 150 |
| Frames with detections | 26 | 29 |
| Total detections | 29 | 34 |

**Key Findings**

- Day 9 produced fewer false detections on the Turkish GP negative video.
- Day 10 incorrectly detected red car bodywork as red flags.
- Visual inspection identified a false-positive problem with the Day 10 model.
- Day 9 was retained as the current baseline model.
- Both trained models were preserved for future evaluation.

**Conclusion:** Additional negative training images did not improve performance on this test video. Further evaluation using different F1 footage is required before selecting a better model.

