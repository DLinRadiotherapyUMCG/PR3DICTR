from pathlib import Path
import shutil

# Root directory containing the folders to search
ROOT = Path("/scratch/hb-LungModeling/Results/")

# Only search inside these folders
TARGET_FOLDERS = [
    "OS_DL_HP_tuning_2",
    "DR_DL_HP_tuning_2",
    "RR_DL_HP_tuning_2",
    "LR_DL_HP_tuning_2",
    #"OS_DL_HP_tuning_2",
    "DR_DL_HP_tuning",
    "RR_DL_HP_tuning",
    "LR_DL_HP_tuning",
]

for folder_name in TARGET_FOLDERS:
    search_root = ROOT / folder_name

    if not search_root.exists():
        print(f"Skipping (not found): {search_root}")
        continue

    for wandb_dir in search_root.rglob("wandb"):
        if wandb_dir.is_dir():
            print(f"Deleting: {wandb_dir}")
            shutil.rmtree(wandb_dir)

print("Done.")