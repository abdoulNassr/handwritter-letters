# Handwritten Letter Recognition (A-Z) from Scratch

A handwritten **uppercase letter** classifier built with **NumPy only** (no TensorFlow, PyTorch or scikit-learn). It was made as the project for the *Probability for AI* course (Code in Place), as a letters version of the usual digit-recognition exercise.

The model is a **softmax regression** (multinomial logistic regression): every part of it was written by hand, including the forward pass, the loss, the gradient and the mini-batch training loop. A small desktop app lets you **draw a letter** or **load an image** and shows the model's top 3 guesses.

> **Status:** model trained and evaluated. App: [update this line: in progress / finished].

---

## Dataset

**A-Z Handwritten Alphabets in .csv format** (Kaggle, by Sachin Patel)

Download: <https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format>

(A free Kaggle account is required. Check the dataset page for its license and terms before reusing it.)

| Property | Value |
|---|---|
| Images | 372,451 |
| Image size | 28 x 28 pixels, grayscale (values 0-255) |
| Classes | 26 capital letters, labels 0-25 (A = 0, ..., Z = 25) |
| File layout | one row per image: column 0 is the label, columns 1-784 are the pixels |
| Origin | handwritten characters from NIST Special Database 19 |

**Caveats**
- The classes are **imbalanced**: the most frequent letter makes up about **15.5%** of the images. Always answering that letter already scores about 15.5%, so that is the baseline to beat, not 1/26 (3.8%).
- The dataset page itself warns that some images are noisy.

**Where to put the file:** save the CSV as `data/A_Z Handwritten Data.csv` (the `data/` folder is not included in this repository because of its size).

---

## Method

### Data preparation
1. Read the CSV into one array with shape `(372451, 785)`.
2. Split the columns: `y` = column 0 (integer labels), `X` = columns 1-784.
3. Scale the pixels to the range 0-1 and store them as `float32`.
4. Shuffle, then split **80% train / 10% validation / 10% test** (297,960 / 37,246 / 37,245 images).

The **test set was used once**, at the end. All tuning used the validation set.

### Model

For an image `x` (784 pixel values):

$$z = xW + b, \qquad p_k = \frac{e^{z_k}}{\sum_{j=1}^{26} e^{z_j}}$$

- `W` has shape `(784, 26)` and `b` has shape `(26,)`: **20,410 parameters** in total.
- `p` is a probability for each of the 26 letters. The predicted letter is the one with the largest probability.

### Training
- **Loss:** cross-entropy, i.e. the negative log of the probability given to the true letter (the negative log-likelihood).
- **Gradient:** with `n` images in a batch, the scores' gradient is `(p - onehot) / n`, then `dW = X^T dz` and `db = sum(dz)`. It was verified against a numerical gradient (finite differences) before training.
- **Optimiser:** mini-batch stochastic gradient descent, batch size 64, learning rate 0.1, `W <- W - lr * dW`.
- **Epochs:** [fill in the number of epochs used for the final model].
- The training data is reshuffled at the start of every epoch.

---

## Results

| Metric | Value |
|---|---|
| Baseline (always the most frequent letter) | about 15.5% |
| Validation accuracy | about 87.8% |
| **Test accuracy** | **[fill in]** |

### Learning rate comparison

Validation results after 15 epochs, read from the training curves (approximate):

| Learning rate | Validation accuracy | Comment |
|---|---|---|
| 0.01 | about 86.8% | smooth, still improving: too slow |
| 0.05 | about 87.8% | reaches the plateau |
| 0.1 | about 87.8% | reaches the plateau fast (**chosen**) |
| 0.2 | about 87.8% | fastest, but noisier |

All reasonable learning rates end at about the same accuracy, so the limit comes from the model and not from the training settings.

### Error analysis

The confusion matrix on the test set shows that the errors are concentrated in a few pairs. The largest confusions include **D predicted as O** (by far the largest), and also C, B, J, N, U and W confused with O, S, U and W. [Add the exact top 5 pairs and counts from your matrix.]

A one-layer model compares the image with a fixed template for each letter, so letters whose strokes overlap (a round O against D, C or H) are confused most often.

Figures (save them from your notebook with `plt.savefig`):

- Training curves: `docs/training_curves.png`
- Confusion matrix of errors: `docs/confusion_matrix.png`

---

## The app

The interface was built with Tkinter and Pillow. It has:
- a drawing canvas (white brush on black) with **Clear** and **Predict** buttons,
- a **Load image** button (file dialog),
- a label showing the **top 3 letters with their probabilities**.

### Preprocessing of outside images

The model only saw white strokes on black, 28 x 28, with the letter centred in a 20 x 20 box. Every drawn or loaded image goes through the same steps (`preprocess.py`):

1. Convert to grayscale.
2. Invert if the background is light (median pixel value above 127).
3. Normalise contrast and remove faint noise with a threshold.
4. Crop to the letter's bounding box (a blank image is rejected).
5. Resize so the longer side is 20 pixels, keeping the proportions.
6. Centre it on a black 28 x 28 canvas.
7. Scale to 0-1, as `float32`, and flatten to shape `(1, 784)`.

---

## Project structure

```
letter_app/
  README.md
  model.npz          trained parameters (W and b)
  model.py           softmax, forward pass, predict (top 3 letters)
  preprocess.py      converts a drawn or loaded image to the model's format
  app.py             the Tkinter interface
  main.py            quick test of the model on saved sample images
  samples.npz        200 test images used by main.py
  training.ipynb     [name of your notebook]: data loading, training, evaluation
  docs/              figures used in this README
  data/              the dataset CSV (not included)
```

---

## Installation and usage

Requirements: Python 3 and the packages below.

```bash
pip install numpy pandas matplotlib tqdm pillow
```

**Run the app** (it only needs `model.npz`; the dataset is not required):

```bash
python app.py
```

**Quick model test** on the saved sample images:

```bash
python main.py
```

**Retrain from scratch:** download the dataset (link above), place it in `data/`, and run the notebook from top to bottom. Saving the trained parameters is the last step:

```python
np.savez("model.npz", W=W, B=B)
```

---

## Limitations

- **Uppercase only.** Lowercase letters were left out on purpose: many are the same shape as their uppercase letter (c/C, o/O, s/S, v/V, w/W, x/X, z/Z), which would cap the accuracy.
- **A single linear layer** limits accuracy to about 88% on this data. A hidden layer or a convolutional network would be the natural next step.
- **Your own drawings differ from the dataset** (stroke width, style, neatness), so the app is expected to be less accurate on them than the test-set figure.
- The training data is imbalanced and contains some noisy images.

---

## Acknowledgements

- Dataset: *A-Z Handwritten Alphabets in .csv format* by Sachin Patel on Kaggle, built from handwritten characters in NIST Special Database 19.
- Course: *Probability for AI* (Code in Place).

## Author

Mahaman Malam Issa Abdoul-Nasser - 03/12/2026
