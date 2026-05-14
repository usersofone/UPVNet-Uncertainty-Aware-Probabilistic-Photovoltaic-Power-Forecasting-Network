import json
import os
from pathlib import Path
from typing import List, Tuple

from common_preprocess import (
    build_common_from_dka,
    build_common_from_pvod,
    preprocess_and_split,
    read_csv_robust,
    save_artifacts,
)

def load_config() -> dict:
    current_dir = Path(__file__).parent
    config_path = current_dir / "config.json"

    if not config_path.exists():
        config_path = Path("config.json")

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found in {current_dir} or CWD")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    input_root = Path(config["paths"]["input_root"])
    if not input_root.exists():
        print(f"[WARN] Config input_root {input_root} not found. Trying local 'data' folder.")
        config["paths"]["input_root"] = str(current_dir / "data")

    output_root = Path(config["paths"]["output_root"])
    if not output_root.exists() and not str(output_root).startswith("."):
         print(f"[WARN] Config output_root {output_root} not found. Using local 'preprocessed' folder.")
         config["paths"]["output_root"] = str(current_dir / "preprocessed")

    return config

CONFIG = load_config()
INPUT_ROOT_DIR = CONFIG["paths"]["input_root"]
OUTPUT_ROOT_DIR = CONFIG["paths"]["output_root"]

def _process_one(dataset_name: str, file_path: str, kind: str) -> None:
    print(f"=" * 12 + f" {dataset_name} " + "=" * 12)

    if not os.path.exists(file_path):
        print(f"[SKIP] File not found: {file_path}")
        return

    df_raw = read_csv_robust(file_path)



    if kind == "dka":
        hemisphere = "south"
        df_common = build_common_from_dka(df_raw)
        resample_rule = "15min"
        downsample_from = "5min"
    elif kind == "pvod":
        hemisphere = "north"
        df_common = build_common_from_pvod(df_raw)
        resample_rule = "15min"
        downsample_from = None
    else:
        raise ValueError(f"Unknown kind: {kind}")

    print(f"[INFO] Kind: {kind}, Hemisphere: {hemisphere}")


    split_data = preprocess_and_split(
        df_raw=df_common,
        resample_rule=resample_rule,
        downsample_from=downsample_from,
        hemisphere=hemisphere
    )


    out_dir = os.path.join(OUTPUT_ROOT_DIR, dataset_name)
    save_artifacts(data=split_data, output_dir=out_dir, dataset_name=dataset_name)

def main() -> int:
    print("[INFO] Batch preprocessing (Improved with Night Mask & Seasonality)")
    print(f"[INFO] Input root: {INPUT_ROOT_DIR}")
    print(f"[INFO] Output root: {OUTPUT_ROOT_DIR}")

    data_dir = Path(INPUT_ROOT_DIR)

    tasks: List[Tuple[str, str, str]] = []

    for ds in CONFIG["datasets"].get("pvod", []):
        p = data_dir / ds["file"]
        tasks.append((ds["name"], str(p), "pvod"))

    for ds in CONFIG["datasets"].get("dka", []):
        p = data_dir / ds["file"]
        tasks.append((ds["name"], str(p), "dka"))

    ok = 0
    fail = 0
    for dataset_name, file_path, kind in tasks:
        try:
            _process_one(dataset_name=dataset_name, file_path=file_path, kind=kind)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[ERROR] Failed: {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"[INFO] Done. success={ok}, failed={fail}")
    return 0 if fail == 0 else 1

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal error: {e}")
