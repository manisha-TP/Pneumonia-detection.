"""CNN-based pneumonia detection from chest X-ray images."""

from __future__ import annotations

import argparse
from pathlib import Path


def _load_tf():
    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TensorFlow is required. Install it with `pip install tensorflow`."
        ) from exc
    return tf


def build_model(input_shape: tuple[int, int, int] = (224, 224, 3)):
    tf = _load_tf()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train(data_dir: str, output_model: str, epochs: int = 10, batch_size: int = 32):
    tf = _load_tf()
    image_size = (224, 224)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
    )

    normalization = tf.keras.layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)

    model = build_model((224, 224, 3))
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    model.save(output_model)


def predict(model_path: str, image_path: str) -> float:
    tf = _load_tf()
    model = tf.keras.models.load_model(model_path)

    image = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    array = tf.keras.utils.img_to_array(image)
    array = tf.expand_dims(array / 255.0, axis=0)

    probability = float(model.predict(array, verbose=0)[0][0])
    return probability


def main() -> None:
    parser = argparse.ArgumentParser(description="CNN model for pneumonia detection")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train CNN model")
    train_parser.add_argument("--data-dir", required=True, help="Dataset directory")
    train_parser.add_argument("--output-model", default="pneumonia_cnn.keras")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=32)

    predict_parser = subparsers.add_parser("predict", help="Predict single X-ray")
    predict_parser.add_argument("--model", required=True, help="Saved model path")
    predict_parser.add_argument("--image", required=True, help="X-ray image path")

    args = parser.parse_args()

    if args.command == "train":
        if not Path(args.data_dir).exists():
            raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")
        train(args.data_dir, args.output_model, args.epochs, args.batch_size)
        print(f"Model saved to {args.output_model}")
    else:
        if not Path(args.model).exists():
            raise FileNotFoundError(f"Model not found: {args.model}")
        if not Path(args.image).exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        probability = predict(args.model, args.image)
        label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
        print(f"Prediction: {label} (probability={probability:.4f})")


if __name__ == "__main__":
    main()
