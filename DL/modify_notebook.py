
import json

notebook_path = r"c:\dev\Alyra\projet-certif\DL\CaloriIA_Food101_DL_run_4_full_finetune.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# New source code for the Full Fine-Tuning cell
new_source = [
    "# --- FULL FINE-TUNING (TOUTES COUCHES DÉGELÉES) ---\n",
    "base_model.trainable = True\n",
    "print(\"\\n🔓 Unfreezing all layers of the base model for full fine-tuning.\")\n",
    "print(\"Number of layers in the base model: \", len(base_model.layers))\n",
    "\n",
    "# Callbacks pour le fine-tuning\n",
    "checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(\n",
    "    \"models/caloriia_mobilenetv2_full_finetune_best.keras\",\n",
    "    save_best_only=True,\n",
    "    monitor=\"val_loss\",\n",
    "    mode=\"min\"\n",
    ")\n",
    "early_stopping_cb = tf.keras.callbacks.EarlyStopping(\n",
    "    patience=5,\n",
    "    restore_best_weights=True,\n",
    "    monitor=\"val_loss\",\n",
    "    mode=\"min\"\n",
    ")\n",
    "reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(\n",
    "    factor=0.2,\n",
    "    patience=3,\n",
    "    monitor=\"val_loss\",\n",
    "    mode=\"min\",\n",
    "    min_lr=1e-6\n",
    ")\n",
    "\n",
    "model_finetuned = model_frozen\n",
    "\n",
    "# Compilation avec un Learning Rate très faible\n",
    "model_finetuned.compile(\n",
    "    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),\n",
    "    loss=\"sparse_categorical_crossentropy\",\n",
    "    metrics=[\"accuracy\"],\n",
    ")\n",
    "\n",
    "EPOCHS_FINE = 20\n",
    "\n",
    "print(\"\\n🔥 Entraînement Approche 2 – Full Fine-tuning (20 epochs, LR=1e-5)...\")\n",
    "history_finetune = model_finetuned.fit(\n",
    "    train_ds,\n",
    "    validation_data=val_ds,\n",
    "    epochs=EPOCHS_FINE,\n",
    "    callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb]\n",
    ")\n"
]

# Find and replace the cell
found = False
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        # Check if this is the target cell (contains the specific trainable line)
        source_text = "".join(cell["source"])
        if "base_model.trainable = True" in source_text and "fine_tune_at =" in source_text:
            print("Found target cell. Replacing...")
            cell["source"] = new_source
            # Clear outputs since they will be invalid
            cell["outputs"] = []
            cell["execution_count"] = None
            found = True
            break

if found:
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Notebook updated successfully.")
else:
    print("Target cell not found!")
