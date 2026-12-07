# Flower Classification Using Convolutional Neural Networks (CNN)

A multi-class image classification project built with **Python, TensorFlow, and Keras**. The Jupyter notebook explores image preprocessing, a baseline CNN, and an improved CNN using data augmentation and regularization.

## Overview

The goal is to classify flower photographs into five categories:

- Daisy
- Dandelion
- Roses
- Sunflowers
- Tulips

The notebook uses the TensorFlow flower photos dataset, containing **3,670 images**. The dataset is downloaded automatically when the notebook is executed.

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- scikit-learn
- Seaborn
- Pillow
- Jupyter Notebook

## Project Workflow

1. Download and inspect the flower photos dataset.
2. Load images and resize them to **180 × 180** pixels using OpenCV.
3. Convert images and class labels into NumPy arrays.
4. Split the data into training and test sets.
5. Normalize pixel values by dividing by 255.
6. Train and evaluate a baseline CNN.
7. Build an improved CNN with:
   - Random horizontal flipping
   - Random rotation and zoom
   - Batch normalization
   - Dropout
   - L2 kernel regularization
   - Global average pooling
8. Use training callbacks:
   - EarlyStopping
   - ReduceLROnPlateau
   - ModelCheckpoint
9. Evaluate predictions with a confusion matrix and classification report.

## Model Architecture

The improved model (`model2`) contains three convolutional blocks with 32, 64, and 128 filters. Each block uses batch normalization, ReLU activation, and max pooling. The classification head uses global average pooling, a 128-unit dense layer, batch normalization, dropout, and a final five-unit output layer.

The model is trained with the Adam optimizer and sparse categorical cross-entropy loss.

## Results

The saved notebook run reports the following results for the improved CNN:

| Metric | Result |
|---|---:|
| Test accuracy | **71.79%** |
| Test loss | 0.9365 |
| Validation accuracy (final epoch) | 74.59% |
| Weighted F1-score | 0.71 |
| Test images | 918 |

The baseline CNN reached approximately 60.89% test accuracy. Its training accuracy reached 100% while its final validation accuracy was approximately 59.35%, indicating overfitting. The improved model introduces augmentation and regularization to improve generalization.

*Results are from the notebook's saved execution and may vary when training is repeated.*

## Dataset

The notebook downloads the TensorFlow flower photos dataset from:

<https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz>

The dataset is downloaded at runtime and is **not included** in this repository.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `flower_classification_cnn.ipynb` and run the cells from top to bottom. The dataset will be downloaded automatically.

## Repository Structure

```text
flower-classification-cnn/
├── flower_classification_cnn.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Future Improvements

- Use stratified train, validation, and test splits with fixed random seeds.
- Compare the custom CNN with transfer-learning architectures such as MobileNetV2 or EfficientNet.
- Tune model capacity, augmentation, and learning-rate settings.
- Analyze per-class performance and inspect misclassified images.
- Save and export the selected model and build an inference API or web interface.

## Notes

- A GPU can speed up model training, but is not required for reading the notebook.
- The notebook was authored in a Google Colab environment with a T4 GPU runtime.
- Downloaded datasets, model checkpoints, virtual environments, and notebook checkpoint folders should not be committed to Git.
