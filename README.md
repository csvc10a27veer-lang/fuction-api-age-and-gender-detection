# Multi-Output CNN for Age and Gender Prediction using ResNet50

This repository contains a deep learning project that predicts both **Age** (Regression) and **Gender** (Binary Classification) simultaneously from facial images. The model utilizes a pre-trained **ResNet50** backbone combined with multi-branch fully connected layers implemented in TensorFlow/Keras.

---

## 📌 Project Overview

Predicting multiple attributes from a single image is a common multi-task learning challenge. Instead of training two separate models, this architecture uses a single shared feature extractor (ResNet50) and splits into two dedicated branches to output:
1. **Age:** A continuous numerical value (e.g., 25.5).
2. **Gender:** A probability score between 0 and 1 (0 for Male, 1 for Female).

---

## 📊 Dataset: UTKFace

The model is trained on the **UTKFace** dataset, which consists of over 23,000 face images with long-span age, gender, and ethnicity labels.
The labels are parsed directly from the filenames using the standard UTKFace format:
`[age]_[gender]_[race]_[date&time].jpg.chip.jpg`

* **Age:** Integer from 0 to 116.
* **Gender:** 0 (Male) or 1 (Female).

---

## 🏗️ Model Architecture

The network employs transfer learning by freezing the convolutional base of ResNet50 and routing its outputs into two parallel, fully connected streams.

[ Input Image: 200x200x3 ]
                          │
                [ ResNet50 (Frozen) ]
                          │
                   [ Flatten Layer ]
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
   [ Age Branch ]                 [ Gender Branch ]
 Dense (512, ReLU)               Dense (512, ReLU)
          │                               │
 Dense (512, ReLU)               Dense (512, ReLU)
          │                               │
Dense (1, Linear)               Dense (1, Sigmoid)
          │                               │
          ▼                               ▼
   Output: 'age'                  Output: 'gender'
