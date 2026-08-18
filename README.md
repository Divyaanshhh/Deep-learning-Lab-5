# Lab 5: CNN for Concrete Surface Crack Detection

A hands-on lab demonstrating **why Convolutional Neural Networks (CNNs) structurally outperform Multi-Layer Perceptrons (MLPs)** on spatial, translation-invariant pattern recognition — using a synthetic concrete crack detection task inspired by automated civil infrastructure inspection.

---

## 🧠 Motivation

Cracks in concrete are thin, local defects that can appear **anywhere** in an image. This makes them an ideal case study for a core deep learning concept:

- A **dense (fully-connected) layer** must independently learn what a "crack" looks like at *every possible pixel location* — it has no notion of translation invariance.
- A **convolutional filter** learns a single local pattern detector once and **slides it across the entire image**, detecting the same feature regardless of position.

This lab makes that theoretical difference *measurable* by comparing three approaches on the same dataset:

1. Global image statistics + Logistic Regression
2. A flattened-pixel MLP
3. A small CNN

---

## 📊 Dataset

The dataset is **entirely synthetic and procedurally generated** — no external downloads required.

| Class | Description |
|---|---|
| **Clean** | Procedurally generated concrete texture using multi-frequency sinusoidal noise plus a lighting gradient and fine-grain Gaussian noise. |
| **Cracked** | Same base texture, with a thin, randomly positioned and randomly angled meandering crack line drawn on top. |

**Design choices (deliberate, to stress-test each model):**

- 🎯 **Position invariance** — cracks are placed at random `(x, y)` locations and angles, forcing the model to detect the *pattern*, not a fixed location.
- 🪡 **Thin, low-contrast damage** — cracks only darken a few pixels, so global brightness/mean barely shifts. This rules out trivial thresholding shortcuts.
- 🎲 **3% label noise** — a random subset of labels are flipped to simulate real-world annotation error, making 100% accuracy neither expected nor desirable.

**Sizes:**
- Training set: 4,000 images (64×64, grayscale)
- Test set: 1,000 images (64×64, grayscale)
- Classes are perfectly balanced (alternating clean/cracked generation)

---

## 🏗️ Models Compared

### 1. Global Statistics + Logistic Regression (sanity baseline)
Extracts `mean`, `std`, `min`, `max` pixel intensity per image and fits a logistic regression. Tests whether the problem is trivially solvable without spatial reasoning.

### 2. MLP on Raw Pixels
```
Flatten(64×64×1 → 4096) → Dense(128, relu) → Dense(64, relu) → Dense(1, sigmoid)
```
A dense network with no spatial priors — every pixel is treated as an independent, unordered feature.

### 3. CNN
```
Conv2D(16, 3×3, relu) → MaxPool(2×2)
→ Conv2D(32, 3×3, relu) → MaxPool(2×2)
→ GlobalMaxPooling2D
→ Dense(32, relu) → Dense(1, sigmoid)
```
Two convolutional blocks that learn local, position-invariant crack/edge detectors, followed by global pooling and a small classification head.

---

## 📈 Expected Results

| Model | Parameters | Test Accuracy |
|---|---|---|
| Global stats + LogReg | ~5 | Modest — `min` occasionally catches dark cracks, but `mean` is nearly indistinguishable across classes |
| MLP (raw pixels) | ~537K | ~50% — essentially at chance, despite ~90× more parameters than the CNN |
| **CNN** | ~6K | **~85–90%** |

### Key observations
- The **MLP fails outright** because flattening destroys spatial structure — it cannot generalize a crack pattern across different pixel coordinates.
- The **CNN succeeds with far fewer parameters** by sharing convolutional filters across all spatial locations.
- Test accuracy may slightly exceed train accuracy since 3% of training labels are intentionally noisy and therefore unfittable — this is expected, not a bug.

---

## 🧪 What's in the Notebook

1. **Setup** — imports and reproducible RNG seeding.
2. **Synthetic data generation** — `concrete_texture()` and `add_crack()` functions, plus `make_dataset()` to assemble labeled train/test sets.
3. **Visualization** — sample grid of clean vs. cracked images.
4. **Baseline 1** — global statistics + logistic regression.
5. **Baseline 2** — MLP trained on flattened pixels.
6. **CNN** — model definition, training, and summary.
7. **Training curves** — accuracy/loss plots over epochs.
8. **Confusion matrix & recall** — per-class evaluation of the CNN on the test set.
9. **Observations** — discussion of results and the core takeaway.

---

## ⚙️ Requirements

```
numpy
matplotlib
tensorflow
scikit-learn
```

Install with:

```bash
pip install numpy matplotlib tensorflow scikit-learn
```

---

## ▶️ Usage

1. Clone this repository / download the notebook.
2. Install the dependencies above.
3. Open `lab5_cnn_crack_detection.ipynb` in Jupyter, JupyterLab, or VS Code.
4. Run all cells top to bottom (deterministic — seeded with `np.random.default_rng(42)` and `tf.random.set_seed(42)`).

No GPU is required; the dataset is small (64×64 grayscale) and both models train in well under a minute on CPU.

---

## 🎓 Key Takeaway

> For spatial, translation-invariant patterns like cracks, CNNs aren't just an incremental improvement over MLPs — they are **structurally necessary**. Weight sharing across spatial positions is what lets a CNN generalize a local pattern (a crack) to *any* location in the image, using orders of magnitude fewer parameters than a dense network attempting the same task.

---

## 📄 License

Add your preferred license here (e.g., MIT).
