# Medical Image Classification using CNN

## Project Overview
This project uses a Convolutional Neural Network (CNN) to classify chest X-ray images into two categories:
- NORMAL
- PNEUMONIA

The system assists in automatic medical image diagnosis.

---

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy

---

## Project Structure
medical-image-classification/
│
├── data/
│   ├── train/
│   └── test/
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md

---

## How to Run the Project

### Step 1: Create Virtual Environment
python -m venv venv

### Step 2: Activate Environment
venv\Scripts\activate

### Step 3: Install Dependencies
pip install -r requirements.txt

### Step 4: Train the Model
python train.py

### Step 5: Run Prediction
python predict.py

---

## Output
The model predicts:
- NORMAL
- PNEUMONIA DETECTED

---

## Author
Jayesh Fegade
