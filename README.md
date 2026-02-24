# Waste Classifier (CNN)

## Problem Statement
 project builds a CNN-based deep learning model to classify waste images into categories such as cardboard, paper, plastic, and trash. The goal is to provide assistance in automated waste classification.

## Dataset
- Dataset: Garbage Classification Dataset
- Classes: cardboard, paper, plastic, trash
- Image size used: 512x384
- Total images: 3071
Class-wise distribution:
cardboard — 660
paper — 1173
plastic — 964
trash — 274

## Model
- Architecture: Custom CNN
- Framework: TensorFlow/Keras
- Loss function: categorical_crossentropy
- Optimizer: Adam
- Learning rate: default Adam (0.001)

## Train/Validation Split
TRAIN-cardboard: 211, paper: 471, plastic: 385, trash: 109
VAL-cardboard: 26, paper: 58, plastic: 48, trash: 13
TEST-cardboard: 27, paper: 60, plastic: 49, trash: 15

## Best Validation Accuracy
Test Accuracy: 80.13%

## How to Run
1. Install requirements
2. Run training script
3. Run Streamlit app 

##  Sample Output
![alt text](image-1.png)
![alt text](image.png)
## 👤 Author
Jayasri Munnaluri