
CNN Eye State Classification (Open / Closed)
===========================================

1. Dataset Structure (MANDATORY)
dataset_eye/
├── train/open
├── train/closed
├── val/open
├── val/closed
└── test/open
└── test/closed

2. Install Dependencies
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn

3. Run Training
python train_cnn_eye.py

4. Output
- cnn_eye_state.h5  -> model file
- Confusion Matrix plot
- Classification report

NOTE:
This CNN ONLY classifies eye state (open/closed).
It DOES NOT detect drowsiness directly.
