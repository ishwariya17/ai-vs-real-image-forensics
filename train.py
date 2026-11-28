"""
=============================================================================
train.py  -  Targeted Conv Fine-Tuning with Frozen BatchNorm
=============================================================================
"""

import tensorflow as tf
import os, pathlib, random, time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR    = pathlib.Path(__file__).parent
DATA_DIR    = BASE_DIR / "real-vs-fake"
MODEL_PATH  = BASE_DIR / "model.h5"
HIST_PATH   = BASE_DIR / "training_history.png"

IMG_SIZE    = (128, 128)
BATCH_SIZE  = 64
EPOCHS      = 4
AUTOTUNE    = tf.data.AUTOTUNE

def get_balanced_dataset(split_name: str, n_per_class: int, is_training: bool = False):
    real_paths = [(str(p), 0.0) for p in (DATA_DIR / split_name / "real").glob("*.jpg")]
    fake_paths = [(str(p), 1.0) for p in (DATA_DIR / split_name / "fake").glob("*.jpg")]
    
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    
    combined = real_paths[:n_per_class] + fake_paths[:n_per_class]
    random.shuffle(combined)
    
    paths = [x[0] for x in combined]
    labels = [x[1] for x in combined]
    
    print(f"[{split_name.upper():<5}] Loaded: {len(paths):,} images ({n_per_class:,} Real, {n_per_class:,} Fake)")
    
    def parse_img(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = mobilenet_v2.preprocess_input(img)
        return img, label
    
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if is_training:
        ds = ds.shuffle(buffer_size=4096, seed=42)
    ds = ds.map(parse_img, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds, np.array(labels, dtype=int)

def build_model():
    base_model = mobilenet_v2.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = True
    for l in base_model.layers:
        # Freeze BatchNorm and earlier conv blocks
        if isinstance(l, layers.BatchNormalization) or (not l.name.startswith("block_16") and not l.name.startswith("Conv_1")):
            l.trainable = False
        
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_image")
    
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.06),
    ], name="augmentation")
    
    x = aug(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.30, name="dropout_1")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_sigmoid")(x)
    
    model = Model(inputs, outputs, name="RealVsAI_MobileNetV2")
    return model

def main():
    print("=" * 60)
    print("  Training Real vs AI-Generated Classifier (Targeted Conv Fine-Tuning)")
    print("=" * 60)
    
    train_ds, _ = get_balanced_dataset("train", 3000, is_training=True)
    val_ds, _   = get_balanced_dataset("valid", 800, is_training=False)
    
    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    callbacks = [
        ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=1, mode="max"),
        ReduceLROnPlateau(monitor="loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]
    
    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    print(f"Training completed in {time.time() - t0:.1f}s")
    
    # Save training curves
    epochs_range = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training & Validation History", fontsize=14)
    
    axes[0].plot(epochs_range, history.history["accuracy"], label="Training Accuracy", marker="o", lw=2)
    axes[0].plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy", marker="s", lw=2)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs_range, history.history["loss"], label="Training Loss", marker="o", lw=2)
    axes[1].plot(epochs_range, history.history["val_loss"], label="Validation Loss", marker="s", lw=2)
    axes[1].set_title("Binary Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(str(HIST_PATH), dpi=150)
    plt.close()
    print(f"[INFO] Saved: {HIST_PATH}")
    print(f"[INFO] Saved: {MODEL_PATH}")

if __name__ == "__main__":
    main()
