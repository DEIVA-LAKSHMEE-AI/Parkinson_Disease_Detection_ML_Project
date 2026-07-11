# Parkinson's Disease Detection Using Machine Learning

## Overview

This project focuses on developing a Machine Learning model to detect Parkinson's Disease using voice-based biomarkers. The model analyzes extracted audio features from voice recordings and classifies samples into Healthy and Parkinson's categories.

The goal of this project is to build an AI-based early screening system that can assist in identifying potential Parkinson's symptoms through non-invasive voice analysis.

## Dataset

* Dataset contains voice recordings from:

  * Healthy individuals
  * Parkinson's Disease patients
* Total samples: 1,134 audio recordings

  * Healthy: 574 samples
  * Parkinson's: 560 samples

## Feature Extraction

Audio signals were processed and transformed into numerical features using:

* MFCC (Mel-Frequency Cepstral Coefficients)
* Chroma Features
* Mel Spectrogram
* Spectral Contrast
* Tonnetz Features
* Zero Crossing Rate
* RMS Energy

A total of 198 audio features were extracted from each voice sample.

## Machine Learning Models Tested

The following classification algorithms were evaluated:

* Logistic Regression
* Support Vector Machine (SVM)
* Gradient Boosting Classifier
* Random Forest Classifier

## Best Performing Model

**Random Forest Classifier**

Performance:

* Test Accuracy: ~97.35%
* Cross Validation Accuracy: ~96.58%
* Best Parameters:

  * n_estimators: 300
  * max_depth: None
  * min_samples_split: 2
  * min_samples_leaf: 1

## Project Workflow

```
Audio Input
     ↓
Audio Preprocessing
     ↓
Feature Extraction
     ↓
Feature Scaling
     ↓
Machine Learning Model
     ↓
Parkinson's / Healthy Classification
```

## Repository Structure

```
Parkinson_AI_Model/
│
├── Notebooks/
│   ├── Feature_Extraction.ipynb
│   └── Model_Training.ipynb
│
├── Model/
│   ├── model.pkl
│   └── scaler.pkl
│
├── requirements.txt
│
└── README.md
```

## Technologies Used

* Python
* Librosa
* NumPy
* Pandas
* Scikit-learn
* Jupyter Notebook

## Future Improvements

* Increase dataset diversity
* Experiment with deep learning models
* Add real-time voice analysis
* Integrate with a web/mobile application

🔗 Live Demo: https://parkinson-disese.onrender.com

##How it works
Say "AAAAAA..." into your microphone for 3 seconds
The app extracts audio features (MFCC, chroma, spectral contrast, etc.)
A trained ML model predicts Healthy / Parkinson's with a confidence score


##Tech stack
Flask (backend)
scikit-learn (ML model)
librosa (audio feature extraction)
Deployed on Render

## Author

Deiva Lakshmee
Artificial Intelligence & Data Science
