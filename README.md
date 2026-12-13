# Automatic Number Plate Recognition (ANPR) using YOLO, OCR and ByteTrack

This repository contains a step-by-step implementation of an Automatic Number Plate Recognition (ANPR) system using YOLO, Optical Character Recognition (OCR), OpenCV, and ByteTrack.

The implementation covers fundamental image processing, number plate detection, text recognition, video processing, object tracking, and their integration into a single pipeline for vehicle number plate recognition.

## Repository Structure

```text
YOLO-OCR-ANPR/
├── 01_image_processing/
│   └── image_processing.py
├── 02_ocr/
│   └── ocr.py
├── 03_number_plate_detection/
│   ├── video_detection.py
│   └── image_detection_ocr.py
├── 04_video_recognition/
│   ├── video_frame_ocr.py
│   └── video_detection_ocr.py
├── 05_object_tracking/
│   └── bytetrack.py
├── 06_integrated_anpr/
│   └── detection_tracking_ocr.py
├── setup.txt
└── README.md
```

## Implementation

| Module | Description |
|---|---|
| Image Processing | Image reading, color conversion, cropping, and bounding box visualization using OpenCV. |
| Optical Character Recognition | Text detection and recognition using Ultralytics OCR. |
| Number Plate Detection | YOLO-based number plate localization, cropping, and text recognition. |
| Video Recognition | Frame extraction, frame skipping, number plate detection, OCR, and video generation. |
| Object Tracking | Object tracking and track ID assignment using ByteTrack. |
| Integrated ANPR | Integration of YOLO, ByteTrack, and OCR with track-based number plate storage and CSV export. |

## System Pipeline

```text
Input Video
     │
     ▼
Frame Extraction
     │
     ▼
YOLO Number Plate Detection
     │
     ▼
ByteTrack Object Tracking
     │
     ▼
Number Plate Cropping
     │
     ▼
Optical Character Recognition
     │
     ▼
Confidence Filtering
     │
     ▼
Track-Based Number Plate Storage
     │
     ▼
Annotated Video + CSV File
```

## Technologies

- Python
- Ultralytics YOLO
- Ultralytics OCR
- ByteTrack
- OpenCV
- Matplotlib
- Pandas

## Installation

Install the required Python libraries:

```bash
pip install ultralytics opencv-python matplotlib pandas
```

## Model and Input Data

The implementation requires trained YOLO number plate detection weights, input images, and a sample video.

The original implementation was developed in a Kaggle environment. Update the model and input file paths according to your local environment before execution.

The Python files retain the original notebook implementation and may depend on variables initialized in preceding modules.

## Output

The integrated implementation generates:

- `output_video.mp4` — Annotated video containing detection, tracking, and recognized number plates.
- `Number_PLates.csv` — Recognized number plates associated with their respective track IDs.

## Learning Objectives

- Understand fundamental image and video processing.
- Perform object detection using YOLO.
- Extract text from detected number plate regions.
- Understand object tracking and persistent track IDs.
- Integrate detection, tracking, and OCR into an ANPR pipeline.
- Store recognition results in a structured CSV file.

## Author

**Tehzeeb Ali Khan**
