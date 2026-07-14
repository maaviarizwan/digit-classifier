"""
Handwritten Digit Classifier
-----------------------------
A small neural network that recognizes handwritten digits (0-9),
trained on the classic scikit-learn digits dataset (1,797 images,
8x8 pixels each, grayscale).

Run it:
    pip install scikit-learn matplotlib numpy
    python train.py
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


def main():
    # 1. Load the data: 1,797 handwritten digit images, each 8x8 pixels
    digits = load_digits()
    X, y = digits.data, digits.target

    # 2. Split into training and test sets.
    #    stratify=y keeps the proportion of each digit (0-9) equal in both
    #    the training set and the test set, so the model doesn't accidentally
    #    train on mostly one digit and test on mostly another.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Build a small neural network — two hidden layers (64 neurons, then
    #    32), which is plenty for 8x8 pixel input and runs in seconds on any
    #    laptop, no GPU needed.
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=500,
        random_state=42,
    )

    # 4. Train
    model.fit(X_train, y_train)

    # 5. Evaluate — accuracy alone hides a lot, so print per-digit precision
    #    and recall too (e.g. is the model specifically bad at telling 4s
    #    from 9s?)
    predictions = model.predict(X_test)
    accuracy = model.score(X_test, y_test)
    print(f"Test accuracy: {accuracy:.2%}\n")
    print(classification_report(y_test, predictions))

    # 6. Confusion matrix — shows exactly which digits get confused with
    #    which, which is far more useful than a single accuracy number.
    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=digits.target_names)
    disp.plot(cmap="Blues")
    plt.title("Digit Classifier — Confusion Matrix")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("Saved confusion_matrix.png")

    # 7. Show a few real predictions next to the actual images
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    sample_images = X_test[:10].reshape(-1, 8, 8)
    for ax, image, prediction, actual in zip(
        axes.ravel(), sample_images, predictions[:10], y_test[:10]
    ):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"pred: {prediction} | actual: {actual}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150, bbox_inches="tight")
    print("Saved sample_predictions.png")


if __name__ == "__main__":
    main()
