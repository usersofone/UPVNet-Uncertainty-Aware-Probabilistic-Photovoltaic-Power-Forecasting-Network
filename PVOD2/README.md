# UPVNet: Uncertainty-Aware Probabilistic Photovoltaic Power Forecasting

**UPVNet** is a lightweight, uncertainty-aware probabilistic forecasting network for photovoltaic (PV) power prediction. It explicitly models numerical weather prediction (NWP) uncertainty, enhances cross-modal fusion between historical power and meteorological data, and maintains high prediction accuracy under noisy and volatile weather conditions.

## 📌 Project Overview

Accurate PV power forecasting is critical for grid dispatch, energy trading, and system stability. However, real-world challenges include:

- Noisy and biased numerical weather predictions (NWP)
- Heterogeneous fusion between power series and meteorological variables
- High computational overhead of complex deep learning models

To address these issues, we propose **UPVNet**, a lightweight probabilistic PV power forecasting framework with the following core innovations:

1. **Probabilistic NWP Encoder**: Models meteorological inputs as Gaussian distributions to capture NWP uncertainty.
2. **Wasserstein Distance-based Probabilistic Self-Attention**: Aggregates temporal information at the distribution level and suppresses noisy time steps adaptively.
3. **Asymmetric Bidirectional Cross-Attention**: Models bidirectional conditional dependencies between historical power and meteorology, improving cross-modal fusion.
4. **State-Space Power Encoder**: Captures local temporal dynamics via convolutional residual blocks.
5. **Reflected Grid Basis Function Decoder**: Lightweight probabilistic decoder for precise mean and variance estimation.

## 🧩 Model Architecture

The overall pipeline of UPVNet consists of five main modules:

1. **Probabilistic NWP Encoder**: Maps deterministic weather features into Gaussian distributions (mean + diagonal variance).

2. **Wasserstein Probabilistic Self-Attention**: Aggregates NWP distributions using 2-Wasserstein distance to measure distribution-level similarity.

3. **State-Space Power Encoder**: Extracts local and long-term temporal features from historical PV power via 1D CNN residuals.

4. Asymmetric Bidirectional Cross-Attention

   :

   - Power → NWP: Retrieves relevant meteorology from power fluctuations
   - NWP → Power: Retrieves historical power patterns from weather conditions

   

5. **Probabilistic Decoder (RGBF)**: Predicts Gaussian distribution parameters (mean, variance) for probabilistic forecasting.

## 📊 Datasets

We evaluate UPVNet on two public PV datasets with different scales and locations:

1. **PVOD Station01** (China, Northern Hemisphere)

   

   - 15-minute resolution
   - Period: 2018.07–2019.06
   - Multi-variate meteorology + PV power

   

2. **DKASC 23-Calyxo** (Australia, Southern Hemisphere)

   

   - Resampled to 15-minute
   - Long-term real-world PV system data
   - High volatility under diverse weather

   

**Input Features**: GHI, DHI, temperature, humidity, wind speed, wind direction.

## 📈 Key Results

### Deterministic Forecasting

UPVNet outperforms mainstream baselines (LSTM, GRU, CNN-LSTM, Transformer, Informer, Autoformer) in **MAE, RMSE, R²** across horizons:

- 1-step (15 min), 4-step (1 h), 24-step (6 h), 96-step (24 h)
- Best performance especially under cloudy/rainy conditions

### Probabilistic Forecasting

UPVNet achieves superior probabilistic metrics:

- **CRPS**: 0.3381 (best)
- **PICP**: 97.40% (high coverage)
- **MPIW**: 2.8272 (tight intervals)
- **WS**: 3.6962 (best overall interval quality)

### Robustness

Under Gaussian noise injection (0%–20%) on NWP inputs:

- MAE increases only **2.08%**
- Smooth performance degradation
- Strong resistance to NWP errors

## 🛠️ Implementation Details

- **Framework**: PyTorch
- **Hardware**: NVIDIA RTX 3090
- **Batch size**: 32
- **Optimizer**: Adam
- **Loss**: MSE + NLL + Sharpness penalty
- **Input window**: 96 time steps

## 🧪 Ablation Study

Key modules contribute significantly to performance:

- **Asymmetric Bidirectional Cross-Attention**: Critical for cross-modal alignment
- **Wasserstein Probabilistic Attention**: Suppresses NWP noise effectively
- **RGBF Decoder**: Enhances nonlinear mapping for probabilistic outputs

## 📚 Citation

If you use this work, please cite our paper:

plaintext









```
Tang, S., Sun, L., Xiang, J., Wang, M., Liu, Y., Xu, H., Chen, H., Liu, T., & Zhu, S.
UPVNet: Uncertainty-Aware Probabilistic Photovoltaic Power Forecasting
Chinese Journal of Computers, 2026.
```

## 📝 License

This project is released under the **MIT License**.
