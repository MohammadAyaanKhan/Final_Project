# DSCI 552 Final Project: Transfer Learning for 7-Scene Image Classification

Image classification (buildings, desert, forest, glacier, mountain, sea and street) using Keras. Four ImageNet pre-trained models (ResNet50, ResNet100, EfficientNetB0 and VGG16) are used as fixed models to extract features. Only a new classification head (additional layers on top of the extracted features) is then trained for each model.

## Contents

- `notebook/DSCI552_Final_Project_Submit.ipynb`: the executed notebook (Google Colab, T4 GPU) with all outputs saved.

## Dataset (not included)

The dataset provided for the course is not part of this repository. The notebook expects the original structure and names:

```
seg_train/<class>/*.jpg
seg_test/<class>/*.jpg
```

By default it looks in `data/seg`. To use another location, change `DATA_DIR` in the configuration cell (the second code cell, directly below "0. Setup"). That is the only line that needs to change.

## How it was run

- Google Colab, T4 GPU, TensorFlow 2.21.0, Keras 3.15.1.
- Batch size 5, Adam (learning rate 1e-3), categorical cross-entropy.
- Up to 50 epochs and at least 20. Early stopping on validation loss with a patience of 7, keeping the weights with the lowest validation loss.

## Method in brief

### Validation data

20% of data (randomly, stratified) from each training group is reserved for validation. Thus there are 12,827 training, 3,207 validation and 3,400 test images.

### Features

Feature vectors extracted from the penultimate layer of each base model (ResNet50 and ResNet100 – 2048-d `avg_pool`; EfficientNetB0 – 1280-d; VGG16 – 4096-d `fc2`). Note that ResNet100 is the Keras ResNet101 model minus its last fully connected layer (total of 100 weight layers).

### Augmentation (only for training)

Crop, zoom, rotate, horizontally flip and translate images. Contrast is also altered.

### Image size

All images (training, validation and test) are scaled to 224×224 pixels.

### Head

Dense (256, ReLU, L2) → BatchNorm → Dropout (0.2) → Dense (7, softmax, L2).

## Results (test set, macro-averaged)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| ResNet100 | 0.9353 | 0.9368 | 0.9385 | 0.9374 | 0.9953 |
| ResNet50 | 0.9253 | 0.9281 | 0.9288 | 0.9281 | 0.9945 |
| VGG16 | 0.9056 | 0.9075 | 0.9074 | 0.9070 | 0.9919 |
| EfficientNetB0 | 0.9044 | 0.9093 | 0.9057 | 0.9065 | 0.9922 |

AUC denotes macro one-vs-rest AUC. ResNet100 achieved the best performance (just). The 95% bootstrap confidence interval for the difference in F1 scores between ResNet100 and ResNet50 is [0.23, 1.64] percentage points, which does not include zero. Note that each model was trained once – hence the bootstrap only accounts for variability in test data samples – not across different model trainings.

For both ResNet50 and EfficientNetB0, the model achieved its lowest validation loss in epoch 1. Model weights from epoch 1 were therefore analysed. Training continued until the minimum 20 epochs (before early stopping was triggered).

## Running the notebook

To install required packages:

```
pip install tensorflow numpy pandas scikit-learn matplotlib pillow jinja2
```

Place your data in the folder specified by `DATA_DIR` (or alter this variable). Finally execute all the cells in the notebook. Training the four models together took about 4 hours on a T4 graphics card. Model results are stored in the `results/` folder. Unless `FORCE_RETRAIN` is set to `True` in the configuration cell, models with stored results are not re-trained.
