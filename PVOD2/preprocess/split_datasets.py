import os
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.preprocessing import StandardScaler


PREPROCESSED_ROOT = "/root/PVOD/preprocessed"


def _split_indices(n_rows: int) -> Tuple[int, int]:
    if n_rows <= 0:
        return 0, 0
    train_end = int(n_rows * 0.7)
    val_end = int(n_rows * 0.9)
    if train_end <= 0:
        train_end = max(0, n_rows - 2)
    if val_end <= train_end:
        val_end = min(n_rows, train_end + max(1, (n_rows - train_end) // 2))
    return train_end, val_end


def _save_split(df: pd.DataFrame, out_dir: Path) -> None:
    train_end, val_end = _split_indices(len(df))
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    feats = [c for c in df.columns if c != "timestamp"]
    scaler = StandardScaler()
    if len(train_df) > 0:
        scaler.fit(train_df[feats].fillna(0.0))

    def _transform_split(split_df: pd.DataFrame) -> pd.DataFrame:
        out = split_df.copy()
        if len(out) > 0 and feats:
            out[feats] = scaler.transform(out[feats].fillna(0.0))
        return out

    train_df = _transform_split(train_df)
    val_df = _transform_split(val_df)
    test_df = _transform_split(test_df)

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)


def _find_cleaned_files(root: Path) -> List[Path]:
    cleaned_files: List[Path] = []
    for dataset_dir in root.iterdir():
        if not dataset_dir.is_dir():
            continue
        for file_path in dataset_dir.glob("*_common_cleaned.csv"):
            cleaned_files.append(file_path)
    return cleaned_files


def main() -> int:
    root = Path(PREPROCESSED_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Preprocessed root not found: {root}")

    cleaned_files = _find_cleaned_files(root)
    if not cleaned_files:
        print(f"[WARN] No *_common_cleaned.csv files found in {root}")
        return 1

    ok = 0
    fail = 0
    for file_path in cleaned_files:
        dataset_dir = file_path.parent
        try:
            print(f"[INFO] Processing {file_path}")
            df = pd.read_csv(file_path)
            if df.empty:
                print(f"[WARN] Empty file: {file_path}")
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            _save_split(df, dataset_dir)
            print(f"[INFO] Saved train/val/test to {dataset_dir}")
            ok += 1
        except Exception as exc:
            fail += 1
            print(f"[ERROR] Failed {file_path}: {exc}")

    print(f"[INFO] Done. success={ok}, failed={fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
