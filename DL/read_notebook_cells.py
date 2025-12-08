
import json

path = r"c:\dev\Alyra\projet-certif\DL\CaloriIA_Food101_DL_run_4_full_finetune.ipynb"

with open(path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        source = "".join(cell["source"])[:100] # print first 100 chars
        print(f"Cell {i}: {source.replace(chr(10), ' ')}...")
