
import argparse
import json
import math
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import (
    PVSequenceDataset,
    create_dataloaders,
    get_feature_dim_from_csv,
    load_csv_to_dataset,
)
from metrics import compute_metrics, format_metrics, verify_metrics
from model import UPVNet
from utils import (
    create_output_subfolders,
    create_run_dirs,
    get_timestamp,
    save_epoch_results,
    save_hyperparameters,
    save_json,
    save_test_results,
    setup_logger,
)
from visualize import (
    plot_error_distribution,
    plot_predictions,
    plot_scatter,
    plot_training_curves,
)


CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

_cfg = load_config()
PREPROCESSED_ROOT = Path(_cfg["paths"]["preprocessed_root"])
RESULTS_ROOT = Path(_cfg["paths"]["results_root"])





class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader],
        device: str,
        lr: float = 1e-3,
        run_dirs: Optional[Dict[str, Path]] = None,
        run_id: str = "",
        logger: Optional[logging.Logger] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.run_dirs = run_dirs
        self.run_id = run_id
        self.logger = logger or logging.getLogger(__name__)





        self.mse_pretrain_epochs = 5
        self.nll_warmup_epochs = 10
        self.nll_weight_max = 0.1
        self.sharpness_alpha = 0.001




        self.var_eps = 1e-2

        self.optimizer = optim.Adam(model.parameters(), lr=lr)

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=5, factor=0.5
        )

        self.best_val_loss = float("inf")
        self.best_model_path: Optional[Path] = None
        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [],
            "train_mae": [], "val_mae": [],
            "train_mse": [], "val_mse": [],
            "train_rmse": [], "val_rmse": [],
            "train_r2": [], "val_r2": [],
            "train_mape": [], "val_mape": [],
        }
        self.epoch_results: List[Dict] = []

    def _log(self, msg: str) -> None:
        self.logger.info(msg)

    def _current_nll_weight(self, epoch: int) -> float:

        if epoch <= self.mse_pretrain_epochs:
            return 0.0

        t = epoch - self.mse_pretrain_epochs
        if self.nll_warmup_epochs <= 0:
            return float(self.nll_weight_max)


        frac = min(1.0, float(t) / float(self.nll_warmup_epochs))
        return float(self.nll_weight_max) * frac

    def _gaussian_nll(self, mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:


        var = torch.clamp(var, min=self.var_eps)



        nll_term1 = 0.5 * torch.log(2.0 * math.pi * var)
        nll_term2 = (y - mu) ** 2 / (2.0 * var)

        return nll_term1 + nll_term2

    def _compute_loss(
        self,
        mu: torch.Tensor,
        var: torch.Tensor,
        y: torch.Tensor,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:


        mse = F.mse_loss(mu, y)




        var = torch.clamp(var, min=self.var_eps, max=1e3)


        nll_elementwise = self._gaussian_nll(mu, var, y)
        nll = nll_elementwise.mean()


        sigma = torch.sqrt(var)
        sharp = sigma.mean()


        lam = self._current_nll_weight(epoch)




        total = mse + lam * nll + self.sharpness_alpha * sharp

        parts = {
            "loss_total": float(total.detach().cpu().item()),
            "loss_mse": float(mse.detach().cpu().item()),
            "loss_nll": float(nll.detach().cpu().item()),
            "loss_sharp": float(sharp.detach().cpu().item()),
            "lambda_nll": float(lam),
        }
        return total, parts

    def _run_epoch(self, loader: DataLoader, train: bool = True, epoch: int = 1) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0

        total_parts = {
            "loss_total": 0.0,
            "loss_mse": 0.0,
            "loss_nll": 0.0,
            "loss_sharp": 0.0,
            "lambda_nll": 0.0,
        }

        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for power_seq, nwp_seq, targets in loader:
                power_seq = power_seq.to(self.device)
                nwp_seq = nwp_seq.to(self.device)
                targets = targets.to(self.device)

                if train:
                    self.optimizer.zero_grad()




                outputs = self.model(power_seq, nwp_seq)


                if isinstance(outputs, tuple):
                    pred_power, pred_var = outputs
                else:
                    pred_power = outputs

                    pred_var = torch.ones_like(pred_power) * 0.1


                loss, parts = self._compute_loss(pred_power, pred_var, targets, epoch)

                if train:
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                    self.optimizer.step()


                batch_size = power_seq.size(0)
                total_loss += loss.item() * batch_size

                for k in total_parts:
                    if k in parts:
                        total_parts[k] += parts[k] * batch_size

                all_preds.append(pred_power.detach().cpu().numpy())
                all_targets.append(targets.detach().cpu().numpy())

        num_samples = len(loader.dataset)
        avg_loss = total_loss / num_samples
        avg_parts = {k: (v / num_samples) for k, v in total_parts.items()}

        preds = np.concatenate(all_preds)
        tgts = np.concatenate(all_targets)

        return avg_loss, preds, tgts, avg_parts

    def train(self, epochs: int) -> Dict[str, List]:
        self._log(f"Training on device: {self.device}")
        self._log(f"Train samples: {len(self.train_loader.dataset)}, Val samples: {len(self.val_loader.dataset)}")
        self._log("-" * 70)

        for epoch in range(1, epochs + 1):
            train_loss, train_preds, train_tgts, train_parts = self._run_epoch(self.train_loader, train=True, epoch=epoch)
            val_loss, val_preds, val_tgts, val_parts = self._run_epoch(self.val_loader, train=False, epoch=epoch)

            train_metrics = compute_metrics(train_preds, train_tgts)
            val_metrics = compute_metrics(val_preds, val_tgts)


            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)


            for metric in ["MAE", "MSE", "RMSE", "R2", "MAPE"]:
                self.history[f"train_{metric.lower()}"].append(train_metrics[metric])
                self.history[f"val_{metric.lower()}"].append(val_metrics[metric])


            self.scheduler.step(val_loss)

            epoch_record = {
                "epoch": epoch,
                "lr": self.optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "loss_parts": train_parts
            }
            self.epoch_results.append(epoch_record)

            self._log(f"Epoch {epoch:03d}/{epochs:03d} | LR={self.optimizer.param_groups[0]['lr']:.2e}")
            self._log(
                "  [LossParts] "
                f"w_nll={train_parts.get('lambda_nll', 0.0):.3f} | "
                f"MSE={train_parts.get('loss_mse', 0.0):.4f} | "
                f"NLL={train_parts.get('loss_nll', 0.0):.4f} | "
                f"Sharp={train_parts.get('loss_sharp', 0.0):.4f}"
            )
            self._log(f"  [Train] {format_metrics(train_metrics)}")
            self._log(f"  [Val]   {format_metrics(val_metrics)}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                if self.run_dirs:
                    model_path = self.run_dirs["save_model"] / f"best_model_{self.run_id}.pth"
                    torch.save(self.model.state_dict(), model_path)
                    self.best_model_path = model_path
                    self._log(f"  [SAVED] Best model (val_loss={val_loss:.6f})")

            self._log("-" * 70)

        self._log(f"Training complete. Best val_loss: {self.best_val_loss:.6f}")
        return self.history

    def evaluate_test(self, verify: bool = True) -> Optional[Tuple[Dict, np.ndarray, np.ndarray]]:
        if self.test_loader is None:
            self._log("No test loader provided, skipping test evaluation.")
            return None

        if self.best_model_path and self.best_model_path.exists():
            self._log(f"Loading best model from {self.best_model_path}")
            self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))

        self.model.eval()
        _, test_preds, test_tgts, _ = self._run_epoch(self.test_loader, train=False, epoch=1)

        if verify:
            self._log("Verifying metrics calculation...")
            test_metrics = verify_metrics(test_preds, test_tgts, verbose=True)
        else:
            test_metrics = compute_metrics(test_preds, test_tgts)

        self._log("=" * 70)
        self._log("TEST SET EVALUATION")
        self._log(f"  {format_metrics(test_metrics)}")
        self._log("=" * 70)

        result = {
            "test_samples": len(self.test_loader.dataset),
            "metrics": test_metrics,
            "metrics_units": {
                "MAE": "standardized",
                "MSE": "standardized^2",
                "RMSE": "standardized",
                "MAPE": "%",
                "R2": "dimensionless",
                "Corr": "dimensionless",
            },
        }
        return result, test_preds, test_tgts


def train_one_dataset(dataset_dir: Path, args: argparse.Namespace) -> bool:
    dataset_name = dataset_dir.name
    run_id = get_timestamp()

    base_dir = RESULTS_ROOT / dataset_name
    run_dirs = create_run_dirs(base_dir, run_id)

    logger = setup_logger(
        name=f"train_{dataset_name}_{run_id}",
        log_dir=run_dirs["log"],
        log_filename=f"train_{run_id}.log",
    )

    logger.info("=" * 70)
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Output: {base_dir}")

    train_csv = dataset_dir / "train.csv"
    val_csv = dataset_dir / "val.csv"
    test_csv = dataset_dir / "test.csv"

    logger.info(f"Train: {train_csv}")
    logger.info(f"Val: {val_csv}")
    logger.info(f"Test: {test_csv}")

    nwp_features = args.nwp_features
    if nwp_features is None and args.nwp_feature_json:
        try:
            nwp_features = json.loads(args.nwp_feature_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.error(f"Invalid NWP feature JSON: {args.nwp_feature_json} ({exc})")
            return False
        if not isinstance(nwp_features, list):
            logger.error(f"NWP feature JSON must be a list: {args.nwp_feature_json}")
            return False
        nwp_features = [str(c).strip() for c in nwp_features if str(c).strip()]

    train_ds = load_csv_to_dataset(train_csv, args.seq_len, args.pred_len, nwp_features)
    val_ds = load_csv_to_dataset(val_csv, args.seq_len, args.pred_len, nwp_features)
    test_ds = load_csv_to_dataset(test_csv, args.seq_len, args.pred_len, nwp_features)

    if train_ds is None:
        logger.error(f"Failed to load train.csv from {train_csv}")
        return False
    if val_ds is None:
        logger.error(f"Failed to load val.csv from {val_csv}")
        return False

    logger.info(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples: {len(test_ds) if test_ds else 0}")

    loaders = create_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size)

    nwp_dim = get_feature_dim_from_csv(train_csv, nwp_features)
    if nwp_dim is None:
        logger.error(f"Failed to infer NWP feature dim from: {train_csv}")
        return False
    if nwp_features:
        logger.info(f"NWP feature columns: {nwp_features}")
    model = UPVNet(nwp_dim=nwp_dim, seq_len=args.seq_len)
    logger.info(f"Model: UPVNet(nwp_dim={nwp_dim}, seq_len={args.seq_len})")

    hyperparams = {
        "dataset": dataset_name,
        "run_id": run_id,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "nwp_dim": nwp_dim,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds) if test_ds else 0,
    }
    param_path = save_hyperparameters(run_dirs, run_id, hyperparams)
    logger.info(f"Hyperparameters saved: {param_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        test_loader=loaders.get("test"),
        device=device,
        lr=args.lr,
        run_dirs=run_dirs,
        run_id=run_id,
        logger=logger,
    )

    history = trainer.train(epochs=args.epochs)

    output_dirs = create_output_subfolders(run_dirs, run_id, args.seq_len)
    logger.info(f"Output subfolder (img): {output_dirs['img']}")
    logger.info(f"Output subfolder (result): {output_dirs['result']}")

    epoch_results_path = output_dirs["result"] / f"epoch_results_seq{args.seq_len}.json"
    save_json({
        "epochs": trainer.epoch_results,
        "best_val_loss": trainer.best_val_loss,
        "seq_len": args.seq_len,
    }, epoch_results_path)
    logger.info(f"Epoch results saved: {epoch_results_path}")

    eval_result = trainer.evaluate_test(verify=True)
    if eval_result is not None:
        test_results, test_preds, test_tgts = eval_result

        test_path = output_dirs["result"] / f"test_results_seq{args.seq_len}.json"
        save_json(test_results, test_path)
        logger.info(f"Test results saved: {test_path}")

        logger.info("Generating plots...")

        pred_curve_path = output_dirs["img"] / f"predictions_vs_true_seq{args.seq_len}.png"
        plot_predictions(
            test_preds, test_tgts, pred_curve_path,
            seq_len=args.seq_len,
            title=f"{dataset_name} Predictions vs True Values",
        )

        scatter_path = output_dirs["img"] / f"scatter_plot_seq{args.seq_len}.png"
        plot_scatter(
            test_preds, test_tgts, scatter_path,
            seq_len=args.seq_len,
            title=f"{dataset_name} Scatter Plot",
        )

        error_path = output_dirs["img"] / f"error_distribution_seq{args.seq_len}.png"
        plot_error_distribution(
            test_preds, test_tgts, error_path,
            seq_len=args.seq_len,
            title=f"{dataset_name} Error Distribution",
        )

    logger.info("Generating training curves (separate plots for each metric)...")
    plot_training_curves(
        history,
        save_dir=output_dirs["img"],
        run_id=run_id,
        seq_len=args.seq_len,
        title_prefix=dataset_name,
    )

    logger.info("=" * 70)
    logger.info(f"Training complete for {dataset_name}")
    logger.info(f"All results saved to: {output_dirs['result']}")
    logger.info(f"All plots saved to: {output_dirs['img']}")
    logger.info("=" * 70)

    return True


def main() -> int:
    cfg = load_config()


    args = argparse.Namespace(
        datasets=cfg.get("datasets", "station01"),
        seq_len=cfg["model"]["seq_len"],
        pred_len=cfg["model"]["pred_len"],
        batch_size=cfg["training"]["batch_size"],
        epochs=cfg["training"]["epochs"],
        lr=cfg["training"]["lr"],
        nwp_features=cfg.get("nwp_features", None),
        nwp_feature_json=Path(__file__).resolve().parent / "nwp_features.json",
    )

    print("[INFO] UPVNet Training Script")
    print(f"[INFO] Config: {CONFIG_PATH}")
    print(f"[INFO] Preprocessed root: {PREPROCESSED_ROOT}")
    print(f"[INFO] Results root: {RESULTS_ROOT}")
    print(f"[INFO] Hyperparameters: seq_len={args.seq_len}, pred_len={args.pred_len}, batch_size={args.batch_size}, epochs={args.epochs}, lr={args.lr}")

    if not PREPROCESSED_ROOT.exists():
        print(f"[ERROR] Preprocessed root not found: {PREPROCESSED_ROOT}")
        return 1

    if args.datasets == "all":
        dataset_dirs = sorted([d for d in PREPROCESSED_ROOT.iterdir() if d.is_dir()])
    else:
        names = [n.strip() for n in args.datasets.split(",")]
        dataset_dirs = [PREPROCESSED_ROOT / n for n in names if (PREPROCESSED_ROOT / n).is_dir()]

    if not dataset_dirs:
        print("[ERROR] No datasets found")
        return 1

    print(f"[INFO] Found {len(dataset_dirs)} dataset(s): {[d.name for d in dataset_dirs]}")

    ok = 0
    fail = 0
    for dataset_dir in dataset_dirs:
        try:
            success = train_one_dataset(dataset_dir, args)
            if success:
                ok += 1
            else:
                fail += 1
        except Exception as e:
            print(f"[ERROR] Failed {dataset_dir.name}: {e}")
            import traceback
            traceback.print_exc()
            fail += 1

    print("=" * 70)
    print(f"[INFO] All done. Success: {ok}, Failed/Skipped: {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    raise SystemExit(main())
