"""Keras MLP on MNIST (28x28). Requires TensorFlow; see requirements-keras.txt."""
import argparse

import numpy as np
from tensorflow import keras


def build_model() -> keras.Sequential:
    return keras.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation="softmax"),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5, help="training epochs")
    parser.add_argument("--save", type=str, default=None,
                        help="optional path to save the trained model (.keras)")
    args = parser.parse_args()

    keras.utils.set_random_seed(0)  # reproducible shuffling, dropout, weights
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=args.epochs, validation_split=0.1)

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"test loss: {loss:.4f}  test accuracy: {acc:.2%}")

    predictions = model.predict(x_test[:1], verbose=0)
    print("predicted:", np.argmax(predictions[0]), "actual:", y_test[0])

    if args.save:
        model.save(args.save)
        print("saved model to", args.save)


if __name__ == "__main__":
    main()
