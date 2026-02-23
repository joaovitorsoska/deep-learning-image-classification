# 🐱🐶 Cats vs Dogs – Deep Learning Project

This project started as a simple image classification exercise and evolved into a complete computer vision pipeline.


 📌 What I Built

- Binary image classification (cats vs dogs)
- Transfer Learning using MobileNetV2
- Fine-tuning for performance improvement
- Object detection with YOLOv8

The goal was to understand the full workflow of a real-world deep learning project — from dataset organization to training, evaluation and deployment-ready structure.

 
 🧠 Classification Model

The classification model is based on **MobileNetV2 pretrained on ImageNet**, using transfer learning to speed up training and improve accuracy.

 Architecture:

- MobileNetV2 (feature extractor)
- Global Average Pooling
- Dropout
- Dense layer with sigmoid activation

 Training Strategy

- Binary Crossentropy
- Adam Optimizer
- EarlyStopping
- ReduceLROnPlateau
- Fine-tuning of deeper layers

Run Training:
python train.py
python predict.py image.jpg


🎯 Object Detection (YOLOv8)

To expand the project beyond classification, I integrated YOLOv8 for real-time object detection.

This allows detection of multiple cats and dogs in the same image, including bounding boxes and confidence scores.

Run detection:

yolo predict model=yolov8n.pt source=image.jpg

run detection:
yolo predict model=yolov8n.pt source=image.jpg

Results are saved automatically inside:
runs/detect/


📂 Project Structure:

cats_and_dogs/
│
├── data/
│   ├── train/
│   └── val/
│
├── train.py
├── predict.py
├── split_data.py
├── requirements.txt
└── README.md****


🚀 Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- YOLOv8 (Ultralytics)
- NumPy


👨‍💻 Author,
João Vitor Soska


