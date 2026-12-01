"""Face-mask classifier: MobileNetV2 transfer learning (frozen backbone, then fine-tuning).

Dataset layout (Face Mask 12K): <data>/{Train,Validation,Test}/{WithMask,WithoutMask}/*.png
usage: python src/train.py --data path/to/Dataset --out results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from evaluate_utils import save_confusion_matrix, save_history_plot, save_metrics, save_sample_predictions

IMG = 128
SEED = 42


def load(split_dir: Path, shuffle: bool, batch: int):
    return tf.keras.utils.image_dataset_from_directory(
        split_dir, image_size=(IMG, IMG), batch_size=batch, label_mode="int",
        shuffle=shuffle, seed=SEED)


def build_model(n_classes: int):
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
    ], name="augmentation")
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((IMG, IMG, 3))
    x = aug(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--fine_tune_epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = load(data / "Train", True, args.batch)
    val = load(data / "Validation", False, args.batch)
    test = load(data / "Test", False, args.batch)
    class_names = train.class_names
    print("classes:", class_names)
    AUTOTUNE = tf.data.AUTOTUNE
    train, val, test_p = (d.prefetch(AUTOTUNE) for d in (train, val, test))

    model, base = build_model(len(class_names))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h1 = model.fit(train, validation_data=val, epochs=args.epochs)

    # Fine-tune the top of the backbone with a small learning rate.
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train, validation_data=val, epochs=args.fine_tune_epochs)
    train_minutes = round((time.time() - t0) / 60, 1)
    for k in h1.history:
        h1.history[k] += h2.history[k]

    # Evaluate on the held-out Test split.
    images, y_true = [], []
    for x, y in test:
        images.append(x.numpy()); y_true.append(y.numpy())
    images = np.concatenate(images); y_true = np.concatenate(y_true)
    y_pred = model.predict(images, verbose=0).argmax(1)

    save_history_plot(h1, out / "training_curves.png")
    save_confusion_matrix(y_true, y_pred, class_names, out / "confusion_matrix.png")
    save_sample_predictions(images.astype("uint8"), y_true, y_pred, class_names, out / "sample_predictions.png")
    save_metrics(y_true, y_pred, class_names, out / "metrics.json", extra={
        "model": "MobileNetV2 (ImageNet) + GAP + Dropout + Dense; frozen then top-30 fine-tuned",
        "image_size": IMG, "epochs_frozen": args.epochs, "epochs_fine_tune": args.fine_tune_epochs,
        "best_val_accuracy": round(max(h1.history["val_accuracy"]), 4),
        "train_minutes_cpu": train_minutes,
    })
    model.save(out / "face_mask_mobilenetv2.keras")
    (out / "class_names.json").write_text(json.dumps(class_names))


if __name__ == "__main__":
    main()
