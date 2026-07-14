# Handwritten Digit Classifier

A small neural network that recognizes handwritten digits (0–9), built with
scikit-learn on the classic digits dataset (1,797 images, 8x8 pixels,
grayscale).

**Test accuracy: 96.67%** (confirmed by actually running it — see
`confusion_matrix.png` and `sample_predictions.png`)

## What it does

- Loads the dataset and splits it into training/test sets (stratified, so
  each digit is equally represented in both)
- Trains a small feedforward neural network (2 hidden layers: 64 → 32
  neurons)
- Evaluates with a full classification report, not just accuracy
- Saves a confusion matrix showing exactly which digits get confused with
  which (in this run: 8s were the hardest, sometimes read as other digits)
- Saves a grid of 10 sample predictions next to the actual images

## Run it

```bash
pip install scikit-learn matplotlib numpy
python train.py
```

## How to actually use this as your project

1. Run it yourself once so the results are something you've seen with your
   own eyes, not just copied.
2. Create a new repo on your GitHub (e.g. `digit-classifier`), push these
   two files plus the two generated `.png` images.
3. Write your own project description in your own words for the README's
   top section — what it does, in your voice.

## What to be ready to explain if asked about it

- **Why `stratify=y` in the train/test split** — keeps the proportion of
  each digit equal in both sets, so the model isn't accidentally trained
  mostly on one digit and tested on another.
- **Why a confusion matrix over just accuracy** — 96.67% sounds good, but
  the matrix shows *which* digits the model actually struggles with (here,
  8s specifically).
- **What `hidden_layer_sizes=(64, 32)` means** — two hidden layers, 64
  neurons then 32. Small on purpose: the input is only 8x8 pixels, so a
  huge network would be overkill and slower for no real gain.
- **Why `MLPClassifier` and not a CNN** — a CNN is the standard choice for
  image tasks, but for 8x8 pixel images this size, a plain feedforward
  network already gets ~97%. A natural next step for you: rebuild this
  with a small CNN in PyTorch or TensorFlow and compare the accuracy — that
  becomes your second, slightly more advanced project.
