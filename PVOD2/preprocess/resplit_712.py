

import os
import json
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


INPUT_ROOT = Path("/root/PVOD/preprocessed")
OUTPUT_ROOT = Path("/root/PVOD/preprocessed2")


TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

COMMON_COLUMNS = [
    "timestamp", "power", "ghi", "dhi", "temperature", "humidity",
    "wind_speed", "wind_direction", "hour_sin", "hour_cos",
    "month_sin", "month_cos", "season_cluster", "weather_cluster"
]


def _safe_float(v):
    if hasattr(v, "item"):
        return v.item()
    return v


def _write_json(path: Path, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_safe_float)


def split_and_save(df: pd.DataFrame, output_dir: Path, dataset_name: str) -> bool:

    output_dir.mkdir(parents=True, exist_ok=True)


    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    n = len(df)
    if n == 0:
        print(f"[WARN] Empty dataframe for {dataset_name}")
        return False


    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print(f"[INFO] {dataset_name}: Total={n}, Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"       Ratio: {len(train_df)/n*100:.1f}% : {len(val_df)/n*100:.1f}% : {len(test_df)/n*100:.1f}%")


    exclude_cols = ["timestamp", "season_cluster", "weather_cluster"]
    scale_cols = [c for c in df.columns if c not in exclude_cols and c in COMMON_COLUMNS]
    scale_cols = [c for c in scale_cols if c in df.columns]

    scaler = StandardScaler()
    if len(train_df) > 0 and scale_cols:
        scaler.fit(train_df[scale_cols].fillna(0))

        for sub_df in [train_df, val_df, test_df]:
            if len(sub_df) > 0:
                sub_df[scale_cols] = scaler.transform(sub_df[scale_cols].fillna(0))


    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


    summary = {
        "n_rows": int(n),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "split_ratio": "7:1:2",
        "start": str(df["timestamp"].min()) if "timestamp" in df.columns else None,
        "end": str(df["timestamp"].max()) if "timestamp" in df.columns else None,
        "scaler_mean": scaler.mean_.tolist() if hasattr(scaler, "mean_") else [],
        "scaler_scale": scaler.scale_.tolist() if hasattr(scaler, "scale_") else [],
    }
    _write_json(output_dir / "summary.json", summary)

    return True


def find_cleaned_files(root: Path) -> List[Path]:

    cleaned_files = []
    for dataset_dir in root.iterdir():
        if not dataset_dir.is_dir():
            continue
        for file_path in dataset_dir.glob("*_common_cleaned.csv"):
            cleaned_files.append(file_path)
    return cleaned_files


def copy_other_files(src_dir: Path, dst_dir: Path):

    for item in ["figures", "tables", "clustering_analysis", "season_data", "weather_data"]:
        src_path = src_dir / item
        dst_path = dst_dir / item
        if src_path.exists() and src_path.is_dir():
            if dst_path.exists():
                shutil.rmtree(dst_path)
            shutil.copytree(src_path, dst_path)


def main() -> int:
    print("=" * 70)
    print("数据集重划分: 7:2:1 → 7:1:2")
    print(f"输入目录: {INPUT_ROOT}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print("=" * 70)

    if not INPUT_ROOT.exists():
        print(f"[ERROR] 输入目录不存在: {INPUT_ROOT}")
        return 1


    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    cleaned_files = find_cleaned_files(INPUT_ROOT)
    if not cleaned_files:
        print(f"[WARN] 未找到 *_common_cleaned.csv 文件")
        return 1

    print(f"[INFO] 找到 {len(cleaned_files)} 个数据集")

    ok = 0
    fail = 0

    for file_path in sorted(cleaned_files):
        dataset_name = file_path.parent.name
        src_dir = file_path.parent
        dst_dir = OUTPUT_ROOT / dataset_name

        try:
            print(f"\n[INFO] 处理: {dataset_name}")
            df = pd.read_csv(file_path)

            if df.empty:
                print(f"[WARN] 空文件: {file_path}")
                fail += 1
                continue

            success = split_and_save(df, dst_dir, dataset_name)

            if success:

                copy_other_files(src_dir, dst_dir)

                shutil.copy(file_path, dst_dir / file_path.name)
                ok += 1
            else:
                fail += 1

        except Exception as e:
            print(f"[ERROR] 处理 {dataset_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            fail += 1

    print("\n" + "=" * 70)
    print(f"完成! 成功: {ok}, 失败: {fail}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print("=" * 70)

    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
