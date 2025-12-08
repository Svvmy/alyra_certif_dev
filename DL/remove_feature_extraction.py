
import json

target_path = r"c:\dev\Alyra\projet-certif\DL\CaloriIA_Food101_DL_run_4_full_finetune.ipynb"

with open(target_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# The new cleaned-up source code
new_source = [
    "# --- LOAD DATAAASET ---\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras import layers\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np\n",
    "from sklearn.metrics import classification_report, confusion_matrix\n",
    "import itertools\n",
    "\n",
    "# (Assuming dataset loading variables like train_ds, val_ds, class_names, IMG_SHAPE are already defined in previous cells or context)\n",
    "# Note: In this notebook structure, the previous cells (data loading) are presumed to be run.\n",
    "# If this is a standalone cell, we rely on the state.\n",
    "\n",
    "# 1. Load Base Model (MobileNetV2)\n",
    "print(\"\\n🔄 Loading MobileNetV2...\")\n",
    "base_model = tf.keras.applications.MobileNetV2(\n",
    "    input_shape=IMG_SHAPE,\n",
    "    include_top=False,\n",
    "    weights=\"imagenet\",\n",
    ")\n",
    "\n",
    "# 2. UNFREEZE ALL LAYERS IMMEDIATELY (DIRECT FINE-TUNING)\n",
    "# Contrairement à l'approche classique (Feature Extraction -> Fine-tuning),\n",
    "# ici on décongèle tout de suite pour un entraînement complet doucement.\n",
    "base_model.trainable = True\n",
    "\n",
    "print(\"\\n🔓 Base model is FULLY UNFROZEN (trainable=True).\")\n",
    "print(\"Number of layers: \", len(base_model.layers))\n",
    "\n",
    "# 3. Add Custom Head\n",
    "global_avg_pool   = layers.GlobalAveragePooling2D(name=\"avg_pool\")\n",
    "prediction_layer  = layers.Dense(num_classes, activation=\"softmax\", name=\"predictions\")\n",
    "\n",
    "inputs  = tf.keras.Input(shape=IMG_SHAPE)\n",
    "x       = base_model(inputs, training=False) # Keep BatchNorm in inference mode usually recommended, or True if data is large enough\n",
    "x       = global_avg_pool(x)\n",
    "outputs = prediction_layer(x)\n",
    "\n",
    "model = tf.keras.Model(inputs, outputs, name=\"CaloriIA_MobileNetV2_FullFineTune\")\n",
    "\n",
    "# 4. Callbacks (Only ModelCheckpoint)\n",
    "checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(\n",
    "    \"models/caloriia_mobilenetv2_full_finetune_best.keras\",\n",
    "    save_best_only=True,\n",
    "    monitor=\"val_loss\",\n",
    "    mode=\"min\"\n",
    ")\n",
    "\n",
    "# 5. Compile with LOW Learning Rate (1e-5)\n",
    "print(\"\\n⚙️ Compilation with LR=1e-5...\")\n",
    "model.compile(\n",
    "    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),\n",
    "    loss=\"sparse_categorical_crossentropy\",\n",
    "    metrics=[\"accuracy\"],\n",
    ")\n",
    "\n",
    "EPOCHS = 5\n",
    "\n",
    "# 6. Train\n",
    "print(f\"\\n🔥 Starting Direct Full Fine-Tuning for {EPOCHS} epochs...\")\n",
    "history = model.fit(\n",
    "    train_ds,\n",
    "    validation_data=val_ds,\n",
    "    epochs=EPOCHS,\n",
    "    callbacks=[checkpoint_cb]\n",
    ")\n",
    "\n",
    "# 7. Plot History\n",
    "def plot_history(history, title=\"Training History\"):\n",
    "    loss = history.history['loss']\n",
    "    val_loss = history.history['val_loss']\n",
    "    acc = history.history['accuracy']\n",
    "    val_acc = history.history['val_accuracy']\n",
    "    epochs_range = range(len(loss))\n",
    "\n",
    "    plt.figure(figsize=(12, 4))\n",
    "    plt.subplot(1, 2, 1)\n",
    "    plt.plot(epochs_range, loss, label='Training Loss')\n",
    "    plt.plot(epochs_range, val_loss, label='Validation Loss')\n",
    "    plt.legend(loc='upper right')\n",
    "    plt.title('Loss')\n",
    "\n",
    "    plt.subplot(1, 2, 2)\n",
    "    plt.plot(epochs_range, acc, label='Training Accuracy')\n",
    "    plt.plot(epochs_range, val_acc, label='Validation Accuracy')\n",
    "    plt.legend(loc='lower right')\n",
    "    plt.title('Accuracy')\n",
    "    plt.show()\n",
    "\n",
    "plot_history(history, title=\"Direct Full Fine-Tuning Results\")\n",
    "\n",
    "# 8. Final Evaluation\n",
    "print(\"\\n🧪 Evaluating on Test Set...\")\n",
    "test_loss, test_acc = model.evaluate(test_ds)\n",
    "print(f\"✅ Test Accuracy: {test_acc:.4f}\")\n",
    "print(f\"✅ Test Loss: {test_loss:.4f}\")\n",
    "\n",
    "# 9. Classification Report\n",
    "print(\"\\n📊 Generating Classification Report...\")\n",
    "y_true = []\n",
    "y_pred = []\n",
    "for images, labels in test_ds:\n",
    "    preds = model.predict(images, verbose=0)\n",
    "    y_true.extend(labels.numpy())\n",
    "    y_pred.extend(np.argmax(preds, axis=1))\n",
    "\n",
    "print(classification_report(y_true, y_pred, target_names=class_names))\n"
]

found = False
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        source_text = "".join(cell["source"])
        # Identify the main model definition cell
        if "tf.keras.applications.MobileNetV2" in source_text or "# --- FULL FINE-TUNING" in source_text:
            print("Found main model cell. Replacing with Direct Fine-tuning code...")
            cell["source"] = new_source
            cell["outputs"] = []
            cell["execution_count"] = None
            found = True
            break

if found:
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Notebook updated successfully.")
else:
    print("Main model cell not found!")
