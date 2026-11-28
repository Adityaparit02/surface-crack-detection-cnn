# Surface Crack Detection using CNN

A Convolutional Neural Network that classifies industrial surface images as **Crack** or **No Crack** for automated defect detection.

## What the script does
1. Validates the dataset folders (`Positive` = crack, `Negative` = no crack)
2. Builds a train / validation / test folder structure with a fixed random seed
3. Uses `ImageDataGenerator` for preprocessing and augmentation (128×128 images)
4. Trains a CNN (Conv2D, MaxPooling, BatchNormalization, Dropout) with EarlyStopping, ModelCheckpoint and ReduceLROnPlateau
5. Evaluates with a confusion matrix and classification report, and plots training curves and predictions

## Dataset
The dataset is **not included** in this repository because of its size.
Use the public *Surface Crack Detection* dataset (Positive / Negative concrete images, e.g. from Kaggle) and place it as:
```
CrackDataset/
├── Positive/
└── Negative/
```

## Run
```bash
pip install -r requirements.txt
python crack_detection_cnn.py
```

## Tech stack
Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib

## Author

**Aditya Namdeo Parit** · B.Tech CSE (Hons. AI & ML), KIT's College of Engineering, Kolhapur  
GitHub: [Adityaparit02](https://github.com/Adityaparit02) · LinkedIn: [aditya-parit-3702a4232](https://www.linkedin.com/in/aditya-parit-3702a4232)
