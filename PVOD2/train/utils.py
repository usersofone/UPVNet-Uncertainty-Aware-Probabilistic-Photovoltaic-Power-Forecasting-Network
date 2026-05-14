
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logger(
    name: str,
    log_dir: Path,
    log_filename: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)

    if log_filename is None:
        log_filename = f"train_{get_timestamp()}.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_dir / log_filename, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def create_run_dirs(base_dir: Path, run_id: str) -> Dict[str, Path]:
    dirs = {
        "root": base_dir,
        "log": base_dir / "log",
        "save_model": base_dir / "save_model",
        "parameter": base_dir / "parameter",
        "result": base_dir / "result",
        "img": base_dir / "img",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(data: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_hyperparameters(
    run_dirs: Dict[str, Path],
    run_id: str,
    params: Dict[str, Any],
) -> Path:
    param_path = run_dirs["parameter"] / f"params_{run_id}.json"
    save_json(params, param_path)
    return param_path


def save_epoch_results(
    run_dirs: Dict[str, Path],
    run_id: str,
    epoch_results: Dict[str, Any],
) -> Path:
    result_path = run_dirs["result"] / f"epoch_results_{run_id}.json"
    save_json(epoch_results, result_path)
    return result_path


def save_test_results(
    run_dirs: Dict[str, Path],
    run_id: str,
    test_results: Dict[str, Any],
) -> Path:
    result_path = run_dirs["result"] / f"test_results_{run_id}.json"
    save_json(test_results, result_path)
    return result_path


def create_run_subfolder(base_dir: Path, run_id: str, seq_len: int) -> Path:

    subfolder_name = f"run_{run_id}_seq{seq_len}"
    subfolder = base_dir / subfolder_name
    subfolder.mkdir(parents=True, exist_ok=True)
    return subfolder


def create_output_subfolders(run_dirs: Dict[str, Path], run_id: str, seq_len: int) -> Dict[str, Path]:

    img_subfolder = create_run_subfolder(run_dirs["img"], run_id, seq_len)
    result_subfolder = create_run_subfolder(run_dirs["result"], run_id, seq_len)

    return {
        "img": img_subfolder,
        "result": result_subfolder,
    }
