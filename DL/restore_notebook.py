
import json

backup_path = r"c:\dev\Alyra\projet-certif\DL\CaloriIA_Food101_DL_run_2.ipynb"
target_path = r"c:\dev\Alyra\projet-certif\DL\CaloriIA_Food101_DL_run_4_full_finetune.ipynb"

with open(backup_path, "r", encoding="utf-8") as f:
    nb_backup = json.load(f)

with open(target_path, "r", encoding="utf-8") as f:
    nb_target = json.load(f)

# 1. Extract the source from the Big Cell in backup
big_cell_source = []
for cell in nb_backup["cells"]:
    if cell["cell_type"] == "code":
        source_text = "".join(cell["source"])
        if "base_model = tf.keras.applications.MobileNetV2" in source_text:
            big_cell_source = cell["source"]
            break

if not big_cell_source:
    print("Could not find the Big Cell in backup!")
    exit(1)

# 2. Split the source into Parts
# Part A: Before "base_model.trainable = True"
# Part C: Evaluation part (after fit)

split_index = -1
fit_end_index = -1

for i, line in enumerate(big_cell_source):
    if "base_model.trainable = True" in line:
        split_index = i
    if "history_finetune = model_finetuned.fit" in line:
        # The fit call usually spans multiple lines. We need to find the closing bracket.
        # In run_2 it ends around line 1107 with parenthesis.
        # Let's verify by looking for the next print statement or plot call.
        pass
    if "plot_history(history_finetune" in line:
        # This is definitely after fit.
        # Let's check lines before this.
        # In the original file:
        # 1103: history_finetune = ...
        # ...
        # 1107: )
        # 1109: print(...)
        pass

# Actually, I can just take everything BEFORE split_index as Part A.
# And everything AFTER the fit call block as Part C.
# But I need to identify where to attach Part C.
# The original fit block was:
# history_finetune = model_finetuned.fit(
#    train_ds,
#    validation_data=val_ds,
#    epochs=EPOCHS_FINE,
# )

# I will assume Part C starts at the first print statement after fit.
# print("\n📈 Courbes d'entraînement – Approche 2 (fine-tuning) :")
part_c_start_index = -1
for i, line in enumerate(big_cell_source):
    if "Courbes d'entraînement – Approche 2" in line:
        part_c_start_index = i - 1 # Include the newline before it maybe?
        break

if split_index == -1 or part_c_start_index == -1:
    print("Could not find split points in backup source!")
    exit(1)

part_a = big_cell_source[:split_index]
part_c = big_cell_source[part_c_start_index:]

# 3. Define Part B (My Full Fine-tuning Logic)
part_b = [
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
    ")\n",
    "\n"
]

# 4. Combine
new_source = part_a + part_b + part_c

# 5. Update Target Notebook
found = False
for cell in nb_target["cells"]:
    if cell["cell_type"] == "code":
        # In the corrupted notebook, the cell currently contains ONLY the fine-tuning code.
        # It starts with "# --- FULL FINE-TUNING"
        source_text = "".join(cell["source"])
        if "# --- FULL FINE-TUNING" in source_text:
            print("Found corrupted cell in target. Restoring...")
            cell["source"] = new_source
            cell["outputs"] = [] # Clear outputs
            cell["execution_count"] = None
            found = True
            break

if not found:
    print("Could not find the corrupted cell in target notebook. Attempting to match by position?")
    # If I can't find it by content, maybe I can find it by being the one before the last one?
    # The last cell was "Save Model".
    # Let's modify the 2nd to last code cell.
    # But let's verify printing execution.
    pass

if found:
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(nb_target, f, indent=1)
    print("Notebook restored and updated successfully.")
else:
    print("Target cell not found! Please check target notebook structure.")
