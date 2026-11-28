import tensorflow as tf, numpy as np, pathlib, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

tf.random.set_seed(42); np.random.seed(42)

BASE  = pathlib.Path(r"c:/Users/ISHWARIYA/Downloads/nndl prjt")
DATA  = BASE / "real-vs-fake"
MODEL_OUT = BASE / "model.h5"

IMG  = (96, 96)
BS   = 256
AUTO = tf.data.AUTOTUNE
MAX_PC_TRAIN = 10000
MAX_PC_VALID = 3000
STEPS_TRAIN  = math.ceil((MAX_PC_TRAIN*2)/BS)
STEPS_VALID  = math.ceil((MAX_PC_VALID*2)/BS)

print("="*55)
print("  RETRAINING  Phase A ONLY  (frozen backbone)")
print(f"  Steps/epoch: train={STEPS_TRAIN}  valid={STEPS_VALID}")
print("="*55)

def load_ds(folder, shuffle, max_pc, repeat=False):
    ds = keras.utils.image_dataset_from_directory(
        str(folder), labels="inferred", label_mode="binary",
        class_names=["real","fake"], color_mode="rgb",
        batch_size=BS, image_size=IMG, shuffle=shuffle, seed=42)
    norm = layers.Rescaling(1./255)
    aug  = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
    ], name="aug")
    def pre_t(x,y): x=norm(x); x=aug(x,training=True); return x,y
    def pre_e(x,y): return norm(x),y
    ds = ds.unbatch().take(max_pc*2)
    if repeat: ds = ds.shuffle(2048, seed=42).repeat()
    return ds.batch(BS).prefetch(AUTO)

train_ds = load_ds(DATA/"train", True,  MAX_PC_TRAIN, repeat=True)
valid_ds = load_ds(DATA/"valid", False, MAX_PC_VALID, repeat=True)
print("Datasets ready.")

base = MobileNetV2(input_shape=(*IMG,3), include_top=False, weights="imagenet")
base.trainable = False
inp = keras.Input(shape=(*IMG,3), name="image")
x   = base(inp, training=False)
x   = layers.GlobalAveragePooling2D()(x)
x   = layers.Dense(256, activation="relu")(x)
x   = layers.BatchNormalization()(x)
x   = layers.Dropout(0.4)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = Model(inp, out, name="RealVsFake_MobileNetV2")
model.compile(optimizer=keras.optimizers.Adam(5e-4),
              loss="binary_crossentropy", metrics=["accuracy"])

cbs = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1, mode="max"),
    ModelCheckpoint(str(MODEL_OUT), monitor="val_accuracy", save_best_only=True, verbose=1, mode="max"),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
]

print("\nTraining...")
hist = model.fit(
    train_ds,
    steps_per_epoch=STEPS_TRAIN,
    validation_data=valid_ds,
    validation_steps=STEPS_VALID,
    epochs=15,
    callbacks=cbs,
    verbose=1,
)

print(f"\nBest val_accuracy: {max(hist.history['val_accuracy'])*100:.2f}%")
print(f"model.h5 saved -> {MODEL_OUT}")

# Training history plot
e = range(1, len(hist.history["accuracy"])+1)
fig, ax = plt.subplots(1, 2, figsize=(13,4))
fig.suptitle("Training History - Real vs AI-Generated Classifier")
ax[0].plot(e, hist.history["accuracy"],     label="Train", color="steelblue")
ax[0].plot(e, hist.history["val_accuracy"], label="Val",   color="darkorange")
ax[0].set_title("Accuracy"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
ax[1].plot(e, hist.history["loss"],     label="Train", color="steelblue")
ax[1].plot(e, hist.history["val_loss"], label="Val",   color="darkorange")
ax[1].set_title("Loss"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(str(BASE/"training_history.png"), dpi=130)
plt.close()
print("training_history.png saved.")
print("\nTraining complete. Now run: python final_eval.py")
