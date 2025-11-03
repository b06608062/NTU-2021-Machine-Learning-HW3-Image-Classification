# Image Classification

## Overview

This project focuses on **classifying food images** using convolutional neural networks (CNNs) on the **Food-11 dataset**, which contains images categorized into **11 food classes**.  
The objective is to build and improve a CNN-based model that can accurately classify food images.

### Dataset Summary

The dataset used in this homework is a **modified version of Food-11**:

- **Training Set:** 280 labeled images per class + 6786 unlabeled images
- **Validation Set:** 60 labeled images per class
- **Testing Set:** 3347 unlabeled images
- 📦 [food-11.zip](https://drive.google.com/file/d/1PyzVx1cyBTpfQwyEfsrYwKMZyF2f91qg/view?usp=sharing)

This work was part of the [ML2021 Spring – HW3 Kaggle Competition](https://www.kaggle.com/competitions/ml2021spring-hw3).

---

## Experiment Setup

### Data

- **Input**: `food-11/training/`, `food-11/validation/`, `food-11/testing/` – RGB images across 11 classes.
- **Unlabeled Data**: `food-11/training/unlabeled/` – used for pseudo labeling once model confidence exceeds a threshold.
- **Image Size**: All images were resized to 299 × 299 before training.
- **Normalization**: The images were normalized using the following statistics:

  ```
  MEAN = [0.5547646880149841, 0.45078927278518677, 0.3434925079345703]
  STD = [0.2703065872192383, 0.27314603328704834, 0.2803323566913605]
  ```

### Model Architecture

We trained an **InceptionV3** network **from scratch** (`init_weights=True`) for 11-class classification.

### Hyperparameters

- **Epochs**: 2000
- **Batch Size**: 64
- **Learning Rate**: 1e-1
- **Optimizer**: SGD (momentum=0.9, weight_decay=1e-3)
- **Scheduler**: CosineAnnealingLR(T_max=200, eta_min=1e-5)
- **Loss Function**: CrossEntropyLoss

---

## Techniques Used

### Data Augmentation

- During training, data augmentation was applied **only to the training and pseudo-labeled datasets** to improve model generalization.
  The applied transformations included random resizing and cropping of images to 299×299, random adjustments of brightness, contrast, and saturation, random affine transformations involving rotation, translation, scaling, and shearing, and random horizontal flipping.
  All images were then normalized using the ImageNet mean and standard deviation.

- For the **validation set**, **testing set**, and during **pseudo-label selection**,
  no random transformations were used. Instead, images were only resized to 299×299 and normalized to ensure evaluation consistency.

> Example augmentations:

![This is an image](./aug_grid.png)

### Loss Computation

The InceptionV3 model produces two outputs during training — the **main logits** and an **auxiliary logits** branch.  
Both outputs were used to stabilize learning and improve gradient flow in early epochs.

The total loss was computed as a **weighted combination** of the two cross-entropy losses:

```
logits, aux_logits = model(imgs)
loss1 = CrossEntropyLoss(logits, labels)
loss2 = CrossEntropyLoss(aux_logits, labels)
loss  = loss1 + 0.4 * loss2 * (1 - (epoch / n_epochs))
```

> This design encouraged the auxiliary classifier to assist in feature learning without dominating the main objective.
> Only the main logits were used during evaluation and inference.

### Learning Rate Scheduling

- **CosineAnnealingLR** oscillated the learning rate between `1e-1` and `1e-5`.
- This cyclical pattern helped the model alternate between
  **underfitting → overfitting → best generalization** states.

> LR curve visualization:

![This is an image](./lr_curve.png)

### Semi-Supervised Learning (Pseudo Labeling)

1. **Trigger Condition**

   - When validation accuracy reached **83%**, unlabeled data were used to generate pseudo labels.

2. **Dynamic Threshold**

   - The confidence threshold decreased gradually with epoch:

     ```
     threshold = 0.95 - 0.05 * (epoch / n_epochs)
     ```

   - This allowed progressively more pseudo samples to be included.

3. **Integration**

   - Pseudo-labeled data were concatenated with the training set and retrained in subsequent epochs.

### Gradient Clipping

To improve training stability and guard against occasional gradient spikes (e.g., early epochs with high learning rates, auxiliary losses, or pseudo-labeled noise), we applied **global-norm gradient clipping** with **max_norm = 10**.

> This technique prevented exploding gradients by rescaling excessively large updates, ensuring smoother and more stable optimization throughout training.

### Checkpointing and Validation

- After each epoch, validation accuracy was computed.
- The **best validation model** was saved as:

  ```
  ./Inceptionv3/checkpoint_best
  ```

- Periodic checkpoints every 10 epochs were stored for recovery and evaluation.

---

## Results

![This is an image](./result.png)
