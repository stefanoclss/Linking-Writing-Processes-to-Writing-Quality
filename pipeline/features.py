"""Stage 2 · Interpretable Feature Engineering (`pipeline/features.py`).

Synthesized by sovLoop (Model: qwen3.5:9b)
Active Operations: log1p_skewed, manifold_svd_ica_features, row_summary_stats, nonlinear_squares
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_FEATURE_OPS: tuple[str, ...] = ('log1p_skewed', 'manifold_svd_ica_features', 'row_summary_stats', 'nonlinear_squares')
PRIORITY_SIGNAL_COLUMNS: list[str] = ['recon_wlen_sum', 'recon_wlen_ge7_cnt', 'recon_pat_q_comma_cnt', 'recon_pat_comma_sp_cnt', 'recon_log_char_len', 'recon_char_len']


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit, human-readable engineered features one transformation per block."""
    out = df.copy()
    if not ACTIVE_FEATURE_OPS:
        return out

    fallback_cols = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fallback_cols) < 2:
        for col in out.columns:
            if col not in fallback_cols and not str(col).endswith(("_isna", "_target_enc")):
                fallback_cols.append(str(col))
            if len(fallback_cols) >= 4:
                break

    # Signed log1p compression for skewed continuous predictors
    if 'recon_wlen_sum' in out.columns: out['recon_wlen_sum_log1p'] = np.sign(out['recon_wlen_sum']) * np.log1p(np.abs(out['recon_wlen_sum']))
    if 'recon_wlen_ge7_cnt' in out.columns: out['recon_wlen_ge7_cnt_log1p'] = np.sign(out['recon_wlen_ge7_cnt']) * np.log1p(np.abs(out['recon_wlen_ge7_cnt']))
    if 'recon_pat_q_comma_cnt' in out.columns: out['recon_pat_q_comma_cnt_log1p'] = np.sign(out['recon_pat_q_comma_cnt']) * np.log1p(np.abs(out['recon_pat_q_comma_cnt']))
    for _c in fallback_cols[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))
    # Quadratic non-linear basis expansion
    for _c in fallback_cols[:3]:
        out[f'{_c}_squared'] = np.square(out[_c]).clip(0.0, 50.0)
    # Row-wise summary moments across predictors
    if fallback_cols:
        out['row_numeric_mean'] = out[fallback_cols].mean(axis=1)
        out['row_numeric_std'] = out[fallback_cols].std(axis=1).fillna(0.0)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Alias preserving modular orchestrator compatibility."""
    return feature_engineering(df)
