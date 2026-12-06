import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from src.DataPreparation import _yearly_stats, _daily_stats, _hourly_profile, LOAD_DOMAINS, OCC_COL, OFFDAY_COL
from src.DataSets import build_norm_factors
import torch
from scipy.stats import wasserstein_distance
from src.Inference import generate_windows

def extract_windows(sample_id, sampled_windows, pipe, rep=None):
    target_cols = list(pipe.cfg.target_cols)
    window_length = pipe.cfg.window_length
    samples = sampled_windows[sampled_windows["sample_id"] == sample_id]
    if rep is not None:
        samples = samples[samples["rep"] == rep]
    samples = samples.sort_values(["window_id", "rep", "step"])
    samples = samples[target_cols].to_numpy().reshape(-1, window_length, len(target_cols))

    return samples

def wasserstein_distance_per_window(df1,df2):
    results = []
    for window in range(df1.shape[0]):
        wd_distances = []
        for target_column in range(df1.shape[2]):
            wd_distance = wasserstein_distance(df1[window,:,target_column], df2[window,:,target_column])
            wd_distances.append(wd_distance)
        results.append(wd_distances)
    return np.array(results)

def wasserstein_distance_per_step(df1, df2):
    results = []
    for step in range(df1.shape[1]):
        wd_distances = []
        for target_column in range(df1.shape[2]):
            wd_distance = wasserstein_distance(df1[:, step, target_column], df2[:, step, target_column])
            wd_distances.append(wd_distance)
        results.append(wd_distances)
    return np.array(results)


def make_wd_evaluator(pipe, schedule, cond, split, index, seed=0, batch_size=32, num_steps=50, device="cuda"):
    idx0 = index[index.rep == 0].reset_index(drop=True)   # reset_index is required
    idx1 = index[index.rep == 1].reset_index(drop=True)
    versions = {"window": wasserstein_distance_per_window, "step": wasserstein_distance_per_step}
    kwargs = dict(batch_size=batch_size, num_steps=num_steps, seed=seed, device=device)

    # real data of rep 0: n_samples=0 means the model is never called
    df0 = generate_windows(pipe, None, schedule, cond, split, idx0, n_samples=0, **kwargs)
    real0 = extract_windows(-1, df0, pipe)
    baseline = None

    def evaluate(model):
        nonlocal baseline
        model.eval()
        with torch.random.fork_rng():      # keeps the training random state untouched
            df1 = generate_windows(pipe, model, schedule, cond, split, idx1, n_samples=1, **kwargs)
        real1 = extract_windows(-1, df1, pipe)
        gen1 = extract_windows(0, df1, pipe)

        if baseline is None:
            baseline = {name: fn(real0, real1).mean(axis=0) for name, fn in versions.items()}

        logs = {}
        for name, fn in versions.items():
            wd = fn(real0, gen1).mean(axis=0)
            for k, col in enumerate(pipe.cfg.target_cols):
                logs[f"wd_{name}/{col}"] = float(wd[k])
                logs[f"wd_{name}_ratio/{col}"] = float(wd[k] / baseline[name][k])
        return logs
    #todo also log real vs real
    return evaluate



