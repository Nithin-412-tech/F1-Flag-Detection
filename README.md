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

## Day 12 – Cross-Sport Flag Detection Testing (MotoGP)

- Selected 2020 Austrian GP MotoGP footage for cross-sport testing.
- Video resolution: 1328 × 680.
- Frame rate: 30 FPS.
- Duration: 23.6 seconds.
- Total frames: 708.
- Created `src/day12_motogp_test.py`.
- Compared Day 9 and Day 10 models using confidence threshold 0.25.
- Processed every third frame, evaluating 236 frames per model.
- Generated annotated prediction videos and a CSV comparison report.

**Day 12 Model Comparison Results**

| Metric | Day 9 | Day 10 |
|---|---:|---:|
| Frames checked | 236 | 236 |
| Frames with detections | 11 | 4 |
| Total detections | 12 | 4 |
| Predicted class | Green | Blue |
| Yellow flag detected | No | No |

**Key Findings**
- Day 9 incorrectly detected green road borders.
- Day 10 incorrectly detected a blue safety wall.
- Neither model detected the visible yellow flag.
- Identified cross-sport generalisation challenges.

**Conclusion:** The F1-trained models struggled to recognise physical flags in MotoGP footage. Further dataset improvement was required.

## Day 13 – Cross-Sport Learning and Model Evaluation

### Dataset Preparation
- Extracted 29 frames from the MotoGP video between 6 and 20 seconds.
- Annotated the frames using Make Sense with Yellow class ID 0.
- Selected 8 representative images with matching YOLO labels.
- Added the 8 images and labels to the training dataset.

### Model Training
- Fine-tuned the Day 9 baseline model using YOLOv8n.
- Configured 30 epochs, image size 640 × 640 and batch size 2.
- Training stopped early at epoch 10 because validation performance did not improve.
- Best model was saved from epoch 2.

**Validation Results**
- Precision: 96.8%
- Recall: 99.6%
- mAP50: 100%
- mAP50-95: 82.2%

### Model Evaluation

Created `src/day13_test.py` to compare Day 9 and Day 13 on the Turkish GP negative video and Yellow Flag positive video.

**Turkish GP – Negative Video**

| Metric | Day 9 | Day 13 |
|---|---:|---:|
| Frames checked | 300 | 300 |
| Frames with detections | 2 | 75 |
| Total detections | 2 | 75 |

**Yellow Flag – Positive Video**

| Metric | Day 9 | Day 13 |
|---|---:|---:|
| Frames checked | 150 | 150 |
| Frames with detections | 26 | 85 |
| Total detections | 29 | 93 |
| Yellow detections | 10 | 64 |
| Red detections | 12 | 7 |
| Green detections | 7 | 22 |

### Additional Diagnostics
- Created a MotoGP prediction preview.
- Inspected all 8 bounding-box annotations.
- Created confidence diagnostic tests at 0.25, 0.10, 0.05 and 0.01.
- Found that the model produced zero detections at confidence 0.25 and 0.10 on the eight added training images.
- Found only weak predictions at lower confidence thresholds.
- Identified false detections involving grass, road borders and trackside objects.
- Preserved Day 9 as the current baseline model.

**Conclusion:** Cross-sport training increased some Yellow predictions but did not produce reliable flag detection. Further dataset improvement is required.

## Day 14 – Dataset Quality Audit and Improvement

### Dataset Audit
- Created `src/day14_dataset_audit.py`.
- Checked image-label matching, class IDs, bounding-box coordinates and empty negative labels.
- Created `src/day14_negative_review.py` to generate contact sheets.
- Visually inspected racing cars, sponsor advertisements, marshals, barriers, garages, crowds and trackside scenes.

### Duplicate Detection and Removal
- Created `src/day14_check_duplicates.py` using image hashing.
- Identified two possible visual duplicate pairs between training and validation.
- Manually inspected and confirmed that three images represented the same picture.
- Kept `yellow2.jpg` in training.
- Moved `yellow5.jpg` and `yellow9.jpg`, with their matching label files, into a local backup folder.
- Removed the duplicate copies from the active dataset.

### Final Dataset Audit

| Metric | Training | Validation |
|---|---:|---:|
| Images | 189 | 34 |
| Label files | 189 | 34 |
| Yellow boxes | 37 | 4 |
| Red boxes | 30 | 5 |
| Green boxes | 30 | 5 |
| Blue boxes | 30 | 5 |
| Empty negative labels | 62 | 15 |
| Invalid annotation lines | 0 | 0 |

- Confirmed that all remaining images have matching label files.
- Confirmed that no invalid YOLO annotation lines remain.
- Preserved previously trained models and training history.

**Conclusion:** Dataset structure and annotation formatting were verified. Duplicate images were removed from the active dataset. Additional independent Yellow validation images and more diverse hard-negative examples are still needed.

**Next Improvement Priorities**
- Add independent Yellow flag validation images.
- Add more green grass and road-border negatives.
- Add blue safety barriers and trackside wall negatives.
- Improve visual distinction between physical flags and similarly coloured objects.

*Note: Day 14 focused on dataset inspection and cleanup. No new model training was performed during this phase.*
## Project Progress: Days 15–18

### Day 15 – Real Motorsport Image Collection
- Developed scripts for collecting real motorsport images.
- Created contact sheets for visual inspection.
- Reviewed image candidates and category relevance.

### Day 16 – Negative Dataset Preparation
- Collected 50 negative images across five categories:
  - Blue barriers
  - Green grass
  - Green track borders
  - Red and yellow cars
  - Sponsor advertisements
- Split: 40 training and 10 validation images.
- Created empty YOLO annotation files.
- Performed image integrity and duplicate checks.
- Verified dataset integration.

### Day 17 – YOLO Training with GPU
- Trained YOLOv8n using four flag classes: Yellow, Red, Green and Blue.
- Integrated 50 negative samples.
- Enabled CUDA acceleration using NVIDIA RTX 4060 Laptop GPU.
- Training completed with early stopping.

**Validation results:**
- Precision: 0.930
- Recall: 1.000
- mAP50: 1.000
- mAP50–95: 0.844

### Day 18 – Real-World Video Testing
- Tested the trained model on Turkish GP 2021 footage.
- Tested yellow flag detection.
- Tested Austrian MotoGP 2020 footage.
- Reviewed detection performance and false-positive behaviour.

*Note: Validation metrics are preliminary because the validation set contains 44 images and 19 labelled instances. Further testing on independent race footage is ongoing.*

## Project Progress: Days 19–20

### Day 19 – Model Evaluation
- Reviewed YOLO confusion matrix and validation predictions.
- Investigated Green flag localization performance.
- Identified duplicate images within training and validation splits.
- Inspected positive and negative predictions.

### Day 20 – Hard Negative Learning
- Extracted false-positive examples from F1 video footage.
- Collected 12 people-related hard-negative images.
- Integrated negative images with empty YOLO annotations.
- Fine-tuned the existing GPU-trained YOLOv8n model.
- Used NVIDIA RTX 4060 GPU acceleration.

### Video Detection Improvements
- Added temporal detection confirmation.
- Improved bounding-box tracking.
- Added flag confidence and timestamp logging.
- Tested the model on real F1 video footage.

### Current Limitations
- Red false-positive detections remain.
- Some genuine red flags are missed.
- Further positive dataset improvements and model evaluation are required.
## Project Progress: Days 21–22

### Day 21 – Red Flag False Detection Analysis

**Objective:** Identify and investigate false red-flag detections from the Day 20 video testing.

**Activities Completed:**
- Analysed the Day 20 detection event CSV file.
- Investigated suspicious red-flag detections in the output video.
- Inspected extracted video frames around the false detection timestamps.
- Created and reviewed hard-negative candidate images.
- Identified non-flag objects being incorrectly classified as red flags.
- Investigated confusion involving marshal clothing, pit boards, trackside objects and advertising boards.
- Compared similar consecutive frames to identify duplicate examples.
- Selected representative images for further dataset correction.

**Key Findings:**
- A black pit board displaying the number 9 was incorrectly identified as a red flag.
- The model still struggles to distinguish certain red-coloured objects from actual racing flags.
- Further hard-negative examples are required to improve classification reliability.

### Day 22 – Red Flag Annotation Review and Dataset Correction

**1. Red Annotation Review**

- Executed `day22_red_annotation_review.py`.
- Generated seven annotation review contact sheets.
- Reviewed 47 training images containing red annotations.
- Reviewed 8 validation images containing red annotations.
- The review script reported zero annotation-format errors.
- Visually inspected bounding-box placement.
- No obvious systematic annotation problem was identified.

**2. Dataset Configuration**

Verified the four-class YOLO configuration:

| Class ID | Flag |
|---|---|
| 0 | Yellow |
| 1 | Red |
| 2 | Green |
| 3 | Blue |

- Inspected the Day 22 training image list.
- Confirmed that it contains 244 image paths.
- Verified that the list includes images from other flag classes, helping retain multi-class training data.

**3. Hard-Negative Dataset Preparation**

- Identified a false red detection involving a black pit board displaying the number 9.
- Selected one representative image to avoid duplicate samples.
- Added the image to the training dataset as a negative example.
- Created an empty YOLO annotation file.
- Updated the Day 22 training image list.

Files added:

```text
datasets/images/train/negative_pitboard_9.jpg
datasets/labels/train/negative_pitboard_9.txt
```

**4. Training Status**

- Existing trained model weights have been preserved.
- The new negative example was successfully added.
- The Day 22 fine-tuning script still needs implementation.
- Model retraining has not yet been performed.
- Further negative-image collection and dataset verification are required.

### Upcoming Tasks

1. Collect additional hard-negative images.
2. Remove duplicate and unnecessary samples.
3. Complete the Day 22 fine-tuning script.
4. Verify training and validation datasets.
5. Fine-tune the existing YOLO model.
6. Evaluate red-flag detection performance.
7. Compare results across Yellow, Red, Green and Blue classes.

**Current Objective:** Reduce false red-flag detections while preserving the detection performance of all four flag classes.