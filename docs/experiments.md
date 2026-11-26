# Missing-Data & Model Comparison Experiments

## Missing-Data Experiment Design

Natural wearable sensor streams in OPPORTUNITY++ already exhibit **3.97% naturally occurring missing values** across all 243 non-annotation columns (e.g., wireless sensor dropouts). To study robustness systematically, the Missing Data Experiment injects controlled **MCAR (Missing Completely At Random)** dropouts at `5%`, `10%`, `20%`, and `30%` into the raw sensor readings of held-out test windows using a deterministic `numpy.random.default_rng(random_seed)`.

### Strategies Compared

1. **Baseline**: Original test windows (with natural missingness only) imputed using training medians.
2. **Mean Imputation**: Missing raw sensor samples in test windows are filled using channel-wise means computed strictly from the **training** windows before feature extraction.
3. **Median Imputation**: Missing raw sensor samples in test windows are filled using channel-wise medians computed strictly from the **training** windows before feature extraction.
4. **Drop Incomplete Rows (Listwise Deletion)**: Raw timesteps containing any `NaN` across the 18 wearable channels are dropped prior to computing window statistics; windows left with fewer than 2 complete timesteps are dropped and reported as lost coverage.

## Key Statistical Machine Learning Insight

In an 18-channel multivariate stream, independent per-cell MCAR dropout at rate $p$ leaves complete timesteps with probability $(1 - p)^{18}$. Even at $p = 0.20$, only $(0.80)^{18} \approx 1.8\%$ of timesteps remain complete, causing severe window loss under listwise deletion—demonstrating why training-fitted imputation is essential for multimodal HAR pipelines.

## Limitations

- Synthetic MCAR dropout assumes independent missingness across channels and timesteps, whereas real hardware/Bluetooth faults frequently produce contiguous burst dropouts (MAR/MNAR).
- Baseline performance already reflects the dataset's natural missingness rate.
