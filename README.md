# CIFAR-10 Training & Regularization Experiments

A PyTorch-based image classification project that investigates the impact of different regularization techniques on Convolutional Neural Network (CNN) performance using the CIFAR-10 dataset.

## Overview

Deep neural networks often suffer from overfitting when trained on limited datasets. This project explores how various regularization methods improve model generalization and classification performance on CIFAR-10.

<img width="2240" height="1261" alt="image" src="https://github.com/user-attachments/assets/ec4ed3fe-e193-45a6-a0cb-82c673100a1c" />


The experiments compare training behavior, validation performance, and loss convergence under different regularization settings.

---

## Objectives

- Build a CNN from scratch using PyTorch.
- Train the model on the CIFAR-10 dataset.
- Apply and compare regularization techniques.
- Analyze training and validation performance.
- Visualize loss curves and experimental results.

---

## Dataset

### CIFAR-10

The CIFAR-10 dataset contains:

- 60,000 color images
- 10 classes
- Image size: 32 × 32 pixels
- 50,000 training images
- 10,000 testing images

Classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

---

## Project Structure

```text
cifar10-training-regularization-experiments/
│
├── data/
│   └── cifar-10-batches-py/
│
├── results/
│
├── model.py
├── train.py
├── utils.py
├── requirements.txt
├── results_loss_plot.png
├── results_table.csv
└── README.md
```

---

## CNN Architecture

The network follows a standard CNN pipeline:

```text
Input Image
      ↓
Convolution Layer
      ↓
ReLU
      ↓
Pooling Layer
      ↓
Convolution Layer
      ↓
ReLU
      ↓
Pooling Layer
      ↓
Flatten
      ↓
Fully Connected Layer
      ↓
Softmax Output
```

---

## Regularization Techniques

This project evaluates the effect of common regularization strategies:

### 1. Dropout

Randomly disables neurons during training to prevent co-adaptation and overfitting.

### 2. Weight Decay (L2 Regularization)

Penalizes large weights and encourages simpler models.

### 3. Data Augmentation

Generates modified versions of training images to improve robustness.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Anj-7171/cifar10-training-regularization-experiments.git
cd cifar10-training-regularization-experiments
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Run:

```bash
python train.py
```

The script will:

- Load CIFAR-10
- Train the CNN
- Apply selected regularization methods
- Track loss and accuracy
- Save experimental results

---

## Results

Training results are stored in:

```text
results_table.csv
```

Loss visualization:

```text
results_loss_plot.png
```
<img width="1200" height="800" alt="image" src="https://github.com/user-attachments/assets/97a3c36b-af71-457e-976f-53f8957d76e7" />


Metrics evaluated include:

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy

  <img width="556" height="221" alt="image" src="https://github.com/user-attachments/assets/95d29459-523a-4ff5-99e1-d7d93999b47f" />


---

## Sample Analysis

Typical observations include:

- Models without regularization tend to overfit.
- Dropout improves generalization.
- Weight decay reduces model complexity.
- Combined regularization often achieves the best validation performance.

---

## How to Interpret the Results

### Training Loss

Measures how well the model fits the training data.

Lower values indicate better training performance.

### Validation Loss

Measures generalization to unseen data.

A large gap between training and validation loss suggests overfitting.

### Accuracy

Percentage of correctly classified images.

Higher validation accuracy indicates better real-world performance.

---

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Pandas

---

## Learning Outcomes

Through this project, the following concepts were explored:

- CNN Architecture Design
- Image Classification
- Regularization Techniques
- Overfitting and Underfitting
- Model Evaluation
- Deep Learning Experimentation

---

## Future Improvements

- Batch Normalization Experiments
- Learning Rate Scheduling
- Residual Networks (ResNet)
- Transfer Learning
- Hyperparameter Optimization
- TensorBoard Integration

---

## Author

**Anjana Nair**

GitHub: https://github.com/Anj-7171

---

## License

This project is intended for educational and research purposes.
