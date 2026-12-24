import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from src.DataPreparation import _yearly_stats, _daily_stats, _hourly_profile, LOAD_DOMAINS, OCC_COL, OFFDAY_COL
from src.DataSets import build_norm_factors
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import wasserstein_distance, skew, kurtosis, spearmanr
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tqdm import tqdm
import seaborn as sns
from src.Inference import generate_windows, original_units
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
from itertools import combinations
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def extract_windows(sample_id, sampled_windows, pipe, rep=None, return_static_cond=False, static_cond_cols=None):
    target_cols = list(pipe.cfg.target_cols)
    window_length = pipe.cfg.window_length
    samples = sampled_windows[sampled_windows["sample_id"] == sample_id]
    if rep is not None:
        samples = samples[samples["rep"] == rep]

    keys = [k for k in ["window_id", "rep", "step"] if k in samples.columns] #todo check ordering
    samples = samples.sort_values(keys, kind="stable")

    ids = samples["window_id"].to_numpy()
    assert len(ids) % window_length == 0, "incomplete window"
    ids = ids.reshape(-1, window_length)
    assert (ids == ids[:, :1]).all(), "a reshaped window mixes several window_ids"
    if rep is not None:
        assert len(np.unique(ids[:, 0])) == len(ids), "duplicate window_id (pass rep=, or frames were concatenated)"

    meta_keys = [k for k in ["run_id", "window_id", "rep"] if k in samples.columns]
    targte_values = samples[target_cols].to_numpy().reshape(-1, window_length, len(target_cols))
    if not return_static_cond:
        return targte_values

    meta = samples.iloc[::window_length][meta_keys].reset_index(drop=True)

    static = pd.concat(pipe.split_dfs.values()).drop_duplicates("run_id").set_index("run_id")
    if static_cond_cols is None:
        pre = pipe.preprocessor
        static_cond_cols = [*pre.static_cat_cols, *pre.static_cont_cols, *pre.static_bool_cols]
    static_cond_parameters = meta.join(static[[c for c in static_cond_cols if c in static.columns]], on="run_id")
    return targte_values, static_cond_parameters

def postprocess_loads(df,rules={"Hot Water Load": (0.2, 1),  "Heating Load":   (0.2, 240)}, floor=0.01, cols=["run_id", "rep", "window_id", "sample_id"]):
    # smallest non 0 dhw = 0.21
    df = df.copy()
    cols = [col for col in cols if col in df.columns]
    generated = df["sample_id"] >=0
    data_t_minus_1 = df[cols].shift()
    comparison =df[cols].ne(data_t_minus_1).any(axis=1)
    for energy_type, (load_limit, time_length) in rules.items():
        below_load_limit = df[energy_type] < load_limit
        run_id = (comparison | below_load_limit.ne(below_load_limit.shift())).cumsum()
        run_len = below_load_limit.groupby(run_id).transform("size")
        df.loc[generated & ((below_load_limit &( run_len>= time_length)) | (df[energy_type] < floor)), energy_type] = 0.0
    return df

#metrics

def zero_amounts_analysis(data, columns, bins=(0, 1e-6, 1e-2, 5e-2, 0.2, 0.5, 1, 5, np.inf), tol=1e-6):
    labels = ["zero"] + [f"{lo:g} to {hi:g}" for lo, hi in zip(bins[:-1], bins[1:])]
    rows = {}
    for column, col_type in enumerate(columns):
        vals = data[:,:,column].ravel()
        bin_index = np.digitize(vals, bins=bins[:-1], right=True) # minus start and endpoint cause bins are treated as dividers
        counts = np.bincount(bin_index, minlength=len(bins))
        shares = counts/ vals.size
        rows[col_type] = dict(zip(labels, shares))
    return pd.DataFrame(rows).T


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

def wd_per_window(a,b):
    return np.abs(np.sort(a, axis=1) - np.sort(b, axis=1)).mean(axis=1)

def wd_per_step(a,b):
    return np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)).mean(axis=0)


def calculate_acd_global(real, generated, max_lag=1439, eps=1e-6):
    n_channels = real.shape[2]
    acd = np.zeros(n_channels)

    max_lag = min(max_lag, real.shape[1] - 1)

    for d in range(n_channels):

        #acf fails when window is constant
        real_valid = np.std(real[:, :, d], axis=1) > eps
        gen_valid = np.std(generated[:, :, d], axis=1) > eps
        valid = real_valid & gen_valid
        if not np.any(valid):
            acd[d] = np.nan
            continue

        real_acf = np.mean([acf(window, nlags=max_lag, fft=True)[1:] for window in real[valid, :, d]], axis=0)
        gen_acf = np.mean([acf(window, nlags=max_lag, fft=True)[1:]for window in generated[valid, :, d]], axis=0)
        acd[d] = np.mean(np.abs(real_acf - gen_acf))
    return acd


def calculate_acd_per_window(real, generated, max_lag=1439, eps=1e-6):
    max_lag = min(max_lag, real.shape[1] - 1)
    n_channels = real.shape[2]
    acd = np.zeros(n_channels)

    for d in range(n_channels):
        real_valid = np.std(real[:, :, d], axis=1) > eps
        gen_valid = np.std(generated[:, :, d], axis=1) > eps
        valid = real_valid & gen_valid

        if not np.any(valid):
            acd[d] = np.nan
            continue

        # Calculate individual ACFs
        real_acfs = np.array([acf(window, nlags=max_lag, fft=True)[1:] for window in real[valid, :, d]])
        gen_acfs = np.array([acf(window, nlags=max_lag, fft=True)[1:] for window in generated[valid, :, d]])

        # MAE for each window pair
        window_acd = np.mean(np.abs(real_acfs - gen_acfs), axis=1)

        acd[d] = np.mean(window_acd)

    return acd

# correlation stuff
def aggregate_temporal_resolution(data, interval):
    n_windows, length, n_channels = data.shape
    if length % interval != 0:
        raise ValueError("Window length must be divisible by interval")

    aggregated = data.reshape(n_windows,length // interval,interval,n_channels).mean(axis=2)
    return aggregated

def calculate_correlation_statistics(real, generated,method="pearson", eps=1e-6):
    n_channels = real.shape[2]
    channel_pairs = list(combinations(range(n_channels), 2))

    def correlation(x, y):
        if method == "pearson":
            return np.corrcoef(x, y)[0, 1]
        return spearmanr(x, y).statistic

    results = {}

    for i, j in channel_pairs:

        real_valid = ((np.std(real[:, :, i], axis=1) > eps) &(np.std(real[:, :, j], axis=1) > eps))

        gen_valid = ((np.std(generated[:, :, i], axis=1) > eps) & (np.std(generated[:, :, j], axis=1) > eps))

        valid = real_valid & gen_valid

        real_corrs = np.array([correlation(window[:, i], window[:, j]) for window in real[valid]])

        gen_corrs = np.array([correlation(window[:, i], window[:, j]) for window in generated[valid]])

        results[(i, j)] = {
            "real_corrs": real_corrs,
            "gen_corrs": gen_corrs,

            "distribution_wd": wasserstein_distance(real_corrs, gen_corrs),

            "real_mean": np.mean(real_corrs),
            "gen_mean": np.mean(gen_corrs),

            "real_mean_abs": np.mean(np.abs(real_corrs)),
            "gen_mean_abs": np.mean(np.abs(gen_corrs)),

            "real_std": np.std(real_corrs),
            "gen_std": np.std(gen_corrs),

            "paired_cd": np.mean( np.abs(real_corrs - gen_corrs)),

            "global_cd": np.abs( np.mean(real_corrs) - np.mean(gen_corrs)),

            "valid_fraction": np.mean(valid)
        }
    return results

def calculate_dcr_nndr(train, generated):

    n_channels = train.shape[2]
    n_generated = generated.shape[0]

    dcr = np.zeros((n_generated, n_channels))
    nndr = np.zeros((n_generated, n_channels))

    for d in range(n_channels):

        nn = NearestNeighbors(
            n_neighbors=2,
            metric="euclidean",
            algorithm="brute",
            n_jobs=-1
        )

        nn.fit(train[:, :, d])

        distances, indices = nn.kneighbors(
            generated[:, :, d]
        )

        dcr[:, d] = distances[:, 0]

        nndr[:, d] = np.divide(
            distances[:, 0],
            distances[:, 1],
            out=np.full(n_generated, np.nan), # todo usee NNDR definition from here https://apxml.com/courses/evaluating-synthetic-data-quality/chapter-4-privacy-assessment-techniques/distance-based-privacy-metrics
            where=distances[:, 1] > 0
        )

    return dcr, nndr

@torch.inference_mode()
def dcr_nndr_for_whole_traindataset(pipe, comparison_data,split="train", batchsize=256, num_workers=8, device="cuda"):
    comp_datasets = {name: torch.as_tensor(value, dtype=torch.float32, device=device).permute(2,0,1).contiguous() for name, value in comparison_data.items()} #C, W, L so energy domain is better accesible
    best_distance = {name: torch.full((*value.shape[:2],2),float("inf"), device=device) for name, value in comp_datasets.items()}

    loader = pipe.dataloader(pipe.dataset(split), batchsize=batchsize, num_workers=num_workers)

    for batch in tqdm(loader):
        train = torch.as_tensor(original_units(batch["target"], pipe.target_scaler, batch["target_norm"]), dtype=torch.float32, device=device)# B, C, L
        for name, value in comp_datasets.items():
            for i in range(value.shape[0]):
                distance = torch.cdist(value[i], train[:,i])
                best_distance[name][i] = torch.cat([best_distance[name][i], distance], dim=1).topk(2, largest=False).values

    out = {}
    for name, value in best_distance.items():
        distance1 = value[...,0].T.cpu().numpy()
        distance2 = value[...,1].T.cpu().numpy()
        nndr = np.divide(distance1, distance2, out=np.full_like(distance1, np.nan), where=distance2 > 0)
        out[name] = (distance1, nndr)


    rows = []
    for name, (dcr, nndr) in out.items():
        active = comparison_data[name].max(axis=1) > 0.01
        inactive_share = 1 - active.mean(axis=0) #todo use mean dcr
        median_dcr = np.nanmedian(np.where(active, dcr, np.nan), axis=0)
        median_nndr = np.nanmedian(np.where(active, nndr, np.nan), axis=0)

        for i in range(len(inactive_share)):
            rows.append({
                "dataset": name,
                "channel": i,
                "inactive_share": inactive_share[i],
                "DCR": median_dcr[i],
                "NNDR": median_nndr[i]
            })

    df = pd.DataFrame(rows)

    return out, df


from scipy.spatial.distance import pdist, cdist


def calculate_icd(data):
    n_samples = data.shape[0]
    n_channels = data.shape[2]
    icd = np.zeros(n_channels)
    for d in range(n_channels):
        distances = pdist( data[:, :, d],metric="euclidean") # faster than cdist
        icd[d] = 2 * distances.sum() / n_samples**2 # *2 since cdist only returs half the matrix
    return icd

# Model for discriminative score
class DiscriminativeClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim,hidden_size=hidden_dim,batch_first=True) # baatch first so shape winndows, length, channels fits
        self.linear = nn.Linear(in_features=hidden_dim, out_features=1)

    def forward(self, x):
        output, h = self.gru(x) # only h is relevant with final hidden states
        x = h[-1]
        x = self.linear(x).squeeze(-1)
        return x


def calculate_discriminative_score(
    real,
    generated,
    hidden_dim=128,
    epochs=100,
    batch_size=128,
    test_size=0.2,
    learning_rate=1e-3,
    random_state=42,
    device = "cuda"
):

    # Support univariate and multivariate time series
    if real.ndim == 2:
        real = real[:, :, None]
        generated = generated[:, :, None]

    mean = real.mean(axis=(0, 1), keepdims=True)
    std = real.std(axis=(0, 1), keepdims=True) + 1e-8
    real = (real - mean) / std
    generated = (generated - mean) / std

    torch.manual_seed(random_state)

    train_idx, test_idx = train_test_split(np.arange(real.shape[0]),test_size=test_size,random_state=random_state)

    train_data = np.concatenate([real[train_idx],generated[train_idx]])
    train_data_labels = np.concatenate([np.ones(len(train_idx)),np.zeros(len(train_idx))])
    train_data = torch.tensor(train_data, dtype=torch.float32)
    train_data_labels = torch.tensor(train_data_labels, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(train_data, train_data_labels),batch_size=batch_size,shuffle=True)

    test_data = np.concatenate([real[test_idx],generated[test_idx]])
    test_data_labels = np.concatenate([np.ones(len(test_idx)),np.zeros(len(test_idx))])
    test_data = torch.tensor(test_data, dtype=torch.float32)
    test_data_labels = torch.tensor(test_data_labels, dtype=torch.float32)
    test_loader = DataLoader(TensorDataset(test_data, test_data_labels),batch_size=batch_size,shuffle=False)

    # Initialize classifier
    model = DiscriminativeClassifier(input_dim=real.shape[2],hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    lf = nn.BCEWithLogitsLoss()

    model.train()

    for epoch in range(epochs):
        for data, label in train_loader:
            data = data.to(device)
            label = label.to(device)

            logits = model(data)
            loss = lf(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for data, label in test_loader:
            data = data.to(device)
            label = label.to(device)

            logits = model(data)

            predictions = (logits >= 0).float()

            y_true.extend(label.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(y_true, y_pred)

    discriminative_score = abs(0.5-accuracy)

    return {
        "accuracy": accuracy,
        "discriminative_score": discriminative_score
    }



def calculate_energy_errors(real, generated, pipe, eps=1e-6):

    dt = pd.Timedelta(pipe.cfg.resolution) / pd.Timedelta("1h")

    # consumption
    real_energy = np.sum(real, axis=1) * dt
    gen_energy = np.sum(generated, axis=1) * dt
    energy_error = np.mean(np.abs(real_energy - gen_energy), axis=0)

    # Peak
    real_peak = np.max(real, axis=1)
    gen_peak = np.max(generated, axis=1)
    peak_error = np.mean(np.abs(real_peak - gen_peak), axis=0)

    # Zero consumption
    real_zero = np.mean(np.abs(real) <= eps, axis=1)
    gen_zero = np.mean(np.abs(generated) <= eps, axis=1)
    zero_error = np.mean(np.abs(real_zero - gen_zero), axis=0)

    # load factor
    real_mean = np.mean(real, axis=1)
    gen_mean = np.mean(generated, axis=1)

    real_lf = np.divide(real_mean, real_peak, out=np.zeros_like(real_mean), where=real_peak > eps)
    gen_lf = np.divide(gen_mean, gen_peak, out=np.zeros_like(gen_mean), where=gen_peak > eps)
    load_factor_error = np.mean(np.abs(real_lf - gen_lf), axis=0)

    return {
        "energy_sum_error": energy_error,
        "energy_peak_error": peak_error,
        "zero_error": zero_error,
        "load_factor_error": load_factor_error
    }


#logging metrics for training
TRAIN_METRICS = ("wd_window", "wd_step", "acd_global", "acd_window", "energy")

def compute_train_metrics(real, gen, pipe, metrics=TRAIN_METRICS):
    out = {}
    if "wd_window" in metrics:
        out["wd_window"] = wd_per_window(real, gen).mean(axis=0)        # (n_win, C) -> (C,)
    if "wd_step" in metrics:
        out["wd_step"] = wd_per_step(real, gen).mean(axis=0)            # (L, C)     -> (C,)
    if "acd_global" in metrics:
        out["acd_global"] = calculate_acd_global(real, gen)
    if "acd_window" in metrics:
        out["acd_window"] = calculate_acd_per_window(real, gen)
    if "energy" in metrics:
        out.update(calculate_energy_errors(real, gen, pipe))                  # 4 entries, each (C,)
    return out


def make_evaluator(pipe, schedule, cond, split, index, metrics=TRAIN_METRICS,
                   seed=0, batch_size=32, num_steps=50, device="cuda"):
    kw = dict(batch_size=batch_size, num_steps=num_steps, seed=seed, device=device)
    idx0 = index[index.rep == 0].reset_index(drop=True)
    idx1 = index[index.rep == 1].reset_index(drop=True)
    ids0 = np.sort(idx0["window_id"].to_numpy())
    ids1 = np.sort(idx1["window_id"].to_numpy())
    assert np.array_equal(ids0, ids1), "rep 0 and rep 1 do not cover the same windows"
    assert len(np.unique(ids0)) == len(ids0), "window_id not unique within a rep"
    cols = list(pipe.cfg.target_cols)

    # real data only: n_samples=0, the model is never called
    df0 = generate_windows(pipe, None, schedule, cond, split, idx0, n_samples=0, **kw)
    real0 = extract_windows(-1, df0, pipe)
    state = {}

    def evaluate(model):
        model.eval()
        with torch.random.fork_rng():                       # leave the training RNG alone
            df1 = generate_windows(pipe, model, schedule, cond, split, idx1, n_samples=1, **kw)
        real1 = extract_windows(-1, df1, pipe)
        gen1 = extract_windows(0, df1, pipe)

        if "baseline" not in state:                         # real vs real noise floor, computed once
            state["baseline"] = compute_train_metrics(real0, real1, pipe, metrics)
            evaluate.baseline = state["baseline"]

        logs = {}
        for name, val in compute_train_metrics(real0, gen1, pipe, metrics).items():
            base = state["baseline"][name]
            for k, col in enumerate(cols):
                logs[f"{name}/{col}"] = float(val[k])
                logs[f"{name}_ratio/{col}"] = float(val[k] / (base[k] + 1e-12))
        return logs

    return evaluate
# metrics for full evauation afterwards

def compute_all_metrics(real, gen, pipe, discscore=True):
    target_columns = list(pipe.cfg.target_cols)
    domain_results = lambda v: pd.Series(v, index=target_columns)
    metrics ={name: domain_results(v) for name, v in compute_train_metrics(real, gen, pipe).items()}

    # icd
    metrics["icd"] = domain_results(calculate_icd(gen))


    # discriminative score

    if discscore:
        scores = {"all": calculate_discriminative_score(real, gen)}
        for d, col in enumerate(target_columns):
            scores[col] = calculate_discriminative_score(real[:, :, d], gen[:, :, d])

        for name in ("accuracy", "discriminative_score"):
            metrics[name] = pd.Series({channel: s[name] for channel, s in scores.items()})


    return pd.concat(metrics).rename_axis(["metric", "channel"])

def full_eval(real, gen, real_ref, pipe, discscore=True, ratio=True):
    kw = dict(pipe=pipe, discscore=discscore)
    table = pd.DataFrame({name: compute_all_metrics(real, g, **kw) for name, g in gen.items()})

    if real_ref is not None:
        baseline = compute_all_metrics(real, real_ref, **kw)
        if ratio:
            for name in gen:
                table[f"ratio_{name}"] = table[name] / (baseline + 1e-12)
        table.insert(0, "baseline", baseline)

    return table.sort_index()

def evaluate_everything(real, gens, real_ref, pipe, run_dir, split="train"):
    cols = list(pipe.cfg.target_cols)
    eval_table = full_eval(real=real, gen=gens, real_ref=real_ref, pipe=pipe, discscore=True)
    eval_table["real0"] = pd.Series(calculate_icd(real),index=pd.MultiIndex.from_product([["icd"], cols]))

    intervals = [1, 15, 60]
    corr_results, rows = {}, []
    for name, gen in {"baseline": real_ref, **gens}.items():
        corr_results[name] = {}
        for interval in intervals:
            stats = calculate_correlation_statistics(aggregate_temporal_resolution(real, interval),
                                                     aggregate_temporal_resolution(gen, interval))
            corr_results[name][interval] = stats
            for (i, j), s in stats.items():
                rows.append({"variant": name, "interval_min": interval, "pair": f"{cols[i]} | {cols[j]}",
                             **{k: v for k, v in s.items() if np.ndim(v) == 0}})
    corr_table = pd.DataFrame(rows)

    _, dcr_table = dcr_nndr_for_whole_traindataset(pipe, {"real": real, **gens}, split=split)
    dcr_table["channel"] = dcr_table["channel"].map(dict(enumerate(cols)))

    with pd.ExcelWriter(run_dir / "evaluation.xlsx", engine="openpyxl") as xl:
        eval_table.reset_index().to_excel(xl, sheet_name="metrics", index=False)
        corr_table.to_excel(xl, sheet_name="correlation", index=False)
        dcr_table.to_excel(xl, sheet_name="dcr_nndr", index=False)

    return eval_table, corr_results, dcr_table


#plotting

def plot_window(df, run_id, window_start, target_cols, cond_groups, show_ctx=True,
                max_gen=None, show_reps=False, xlabel="steps", figsize=(10, 9)):
    w = df[(df["run_id"] == run_id) & (df["window_start"] == window_start)]
    if w.empty:
        raise ValueError(f"no rows for {run_id}, window_start={window_start}")
    real = w[w["sample_id"] == -1].sort_values("step")
    gen = w[w["sample_id"] >= 0]
    gen_ids = sorted(gen["sample_id"].unique())[:max_gen]
    colors = plt.cm.Oranges(np.linspace(0.45, 0.9, len(gen_ids)))
    others = df[(df["window_id"] == real["window_id"].iloc[0]) & (df["sample_id"] == -1)
               & (df["run_id"] != run_id)]

    panels = [(c, [c], True) for c in target_cols] + \
             [(g, list(cols), False) for g, cols in cond_groups.items() if cols != "season"]
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True)

    for ax, (name, cols, is_target) in zip(np.atleast_1d(axes), panels):
        if is_target:
            col = cols[0]
            for n, sid in enumerate(gen_ids):
                g = gen[gen["sample_id"] == sid].sort_values("step")
                ax.plot(g["step"], g[col], color=colors[n], lw=0.8, alpha=0.5,
                        label="generated" if n == 0 else None)

            ax.plot(real["step"], real[col], color="tab:blue", lw=1.2, label="real")

            if show_reps:
                for _, o in others.groupby("run_id"):
                    o = o.sort_values("step")
                    ax.plot(o["step"], o[col], color="tab:blue", lw=0.8, alpha=0.5)

            ctx_col = f"ctx_{col}"
            if show_ctx and ctx_col in real and bool(real["has_ctx"].iloc[0]):
                c = real.dropna(subset=[ctx_col])
                K = len(c)
                ax.plot(c["step"].to_numpy() - K, c[ctx_col],
                        color="gray", lw=2, label="context")
            ax.axvline(0, color="k", ls=":", lw=1)
        else:
            if name == "occupancy":
                ax.stackplot(real["step"], [real[c] for c in cols], labels=cols,
                             colors=["#239D8D", "#A8DADC"])
            else:
                for col in cols:
                    ax.plot(real["step"], real[col], label=col)

        ax.set_ylabel(name if not is_target else cols[0])
        ax.legend(loc="upper right")

    np.atleast_1d(axes)[-1].set_xlabel(xlabel)
    fig.suptitle(f"{run_id}  window_start={window_start}")
    fig.tight_layout()


def plot_year(df, run_id, target_cols, cond_groups=None, dynamic_cols=None, sample_ids=None,
              start=None, end=None, resample=None, show_windows=False, figsize=(8, 9)):
    d = df[df["run_id"] == run_id]
    if start is not None:
        d = d[d["ts"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["ts"] < pd.Timestamp(end)]
    if d.empty:
        raise ValueError(f"no rows for {run_id} in that range")
    if not cond_groups:
        cond_groups = {c: [c] for c in (dynamic_cols or [])}

    real = d[d["sample_id"] == -1].set_index("ts")
    gens = {sid: g.set_index("ts") for sid, g in d[d["sample_id"] >= 0].groupby("sample_id")
            if sample_ids is None or sid in sample_ids}
    colors = plt.cm.Oranges(np.linspace(0.45, 0.9, len(gens)))
    agg = (lambda s: s.resample(resample).mean()) if resample else (lambda s: s)

    panels = [(c, [c], True) for c in target_cols] + \
             [(g, list(cols), False) for g, cols in cond_groups.items() if cols != "season"]
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)
    bounds = real.index[real["step"] == 0] if show_windows and not real.empty else []

    for ax, (name, cols, is_target) in zip(axes, panels):
        if is_target:
            col = cols[0]
            for n, g in enumerate(gens.values()):
                ax.plot(agg(g[col]), color=colors[n], lw=0.8, alpha=0.6,
                        zorder=0, label="generated" if n == 0 else None)
            if not real.empty:
                ax.plot(agg(real[col]), color="tab:blue", lw=1.0, zorder=1, label="real")
        else:
            if name == "occupancy":
                occ = agg(real[cols])
                ax.stackplot(
                    occ.index,
                    *[occ[c] for c in cols],
                    labels=cols,
                    colors=["#239D8D", "#A8DADC"]
                )
            else:
                for col in cols:
                    ax.plot(agg(real[col]), label=col)
        for b in bounds:
            ax.axvline(b, color="k", lw=0.4, alpha=0.3)
        ax.set_ylabel(cols[0] if is_target else name)
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("time")
    fig.suptitle(f"{run_id}")
    fig.tight_layout()

# visualisation metric

def visualize_data_old(
    real,
    generated,
    metric=("pca","tsne","distribution"),
    sample_no=1000,
    perplexity=30,
    random_state=42,
    title=None,

):

    sample_no = min(sample_no, len(real))
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(len(real))[:sample_no]

    real = real[idx]
    generated = generated[idx]
    real = real.reshape(sample_no, -1)
    generated = generated.reshape(sample_no, -1)



    if metric=="pca":
        pca = PCA(n_components=2, random_state=random_state)
        pca.fit(real)
        real_pca = pca.transform(real)
        gen_pca = pca.transform(generated)

        fig, axes = plt.subplots(1, figsize=(5, 4))
        axes.scatter(
            real_pca[:, 0], real_pca[:, 1],
            color="tab:blue", alpha=0.5, s=10, label="Real"
        )

        axes.scatter(
            gen_pca[:, 0], gen_pca[:, 1],
            color="tab:orange", alpha=0.5, s=10, label="Generated"
        )
        axes.set_title("PCA")
        axes.set_xlabel("PC 1")
        axes.set_ylabel("PC 2")
        axes.legend()


    if metric == "tsne":
        data = np.concatenate([real, generated], axis=0)
        tsne = TSNE(n_components=2,perplexity=perplexity,learning_rate="auto",init="pca",random_state=random_state)
        embedding = tsne.fit_transform(data)
        real_tsne = embedding[:sample_no]
        gen_tsne = embedding[sample_no:]

        fig, axes = plt.subplots(1, figsize=(5, 4))

        axes.scatter(
            real_tsne[:, 0], real_tsne[:, 1],
            color="tab:blue", alpha=0.5, s=10, label="Real"
        )

        axes.scatter(
            gen_tsne[:, 0], gen_tsne[:, 1],
            color="tab:orange", alpha=0.5, s=10, label="Generated"
        )

        axes.set_title("t-SNE")
        axes.set_xticks([])
        axes.set_yticks([])
        axes.legend()

    if metric=="distribution":
        fig, axes = plt.subplots(1, figsize=(5, 4))
        sns.kdeplot(
            real.flatten(),
            color="tab:blue",
            linewidth=2,
            label="Real",
            ax=axes
        )

        sns.kdeplot(
            generated.flatten(),
            color="tab:orange",
            linewidth=2,
            linestyle="--",
            label="Generated",
            ax=axes
        )

        axes.set_title("Marginal Distribution")
        axes.set_xlabel("Value")
        axes.set_ylabel("Density")
        axes.legend()

    if title is not None:
        fig.suptitle(title)

    plt.tight_layout()
    plt.show()

def plot_correlation_distr(corr_analysis_results, intervals=[1, 15, 60]):
    channel_pairs = [(0, 1), (0, 2), (1, 2)]

    labels = [
        "Electricity - DHW",
        "Electricity - Heating",
        "DHW - Heating"
    ]

    fig, axes = plt.subplots(
        len(intervals),
        len(channel_pairs),
        figsize=(14, 9),
        sharex=True,
        squeeze=False
    )

    for row, interval in enumerate(intervals):

        for col, (pair, label) in enumerate(zip(channel_pairs, labels)):
            ax = axes[row, col]

            real_corrs = corr_analysis_results[interval][pair]["real_corrs"]
            gen_corrs = corr_analysis_results[interval][pair]["gen_corrs"]

            sns.kdeplot(
                real_corrs,
                color="tab:blue",
                label="Real",
                linewidth=2,
                clip=(-1, 1),
                ax=ax
            )

            sns.kdeplot(
                gen_corrs,
                color="tab:orange",
                label="Generated",
                linewidth=2,
                linestyle="--",
                clip=(-1, 1),
                ax=ax
            )

            ax.set_title(f"{label} | {interval} min")
            ax.set_xlim(-1, 1)
            ax.set_xlabel("Pearson correlation")
            ax.set_ylabel("Density")
            ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
            ax.legend()
            ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

def scatter_helper(ax, real_emb, gen_emb, labels=None, cmap=None):
    if labels is None:
        ax.scatter(*real_emb.T, color="tab:blue", alpha=0.5, s=10, label="Real")
        ax.scatter(*gen_emb.T,  color="tab:orange", alpha=0.5, s=10, label="Generated")
        return
    uniq = np.unique(labels)
    cmap = cmap or {lab: plt.get_cmap("tab10")(k % 10) for k, lab in enumerate(uniq)}
    for lab in uniq:
        m = labels == lab
        ax.scatter(*real_emb[m].T, color=cmap[lab], alpha=0.6, s=10, marker="o",
                   label=f"{lab} (n={m.sum()})")
        ax.scatter(*gen_emb[m].T,  color=cmap[lab], alpha=0.6, s=14, marker="x")


def visualize_data(real, generated, metric="tsne", labels=None, label_name=None,
                   sample_no=1000, perplexity=30, random_state=42, bins=200, title=None, color_map=None):

    sample_no = min(sample_no, len(real))
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(len(real))[:sample_no]

    real = real[idx].reshape(sample_no, -1)
    generated = generated[idx].reshape(sample_no, -1)
    labels = None if labels is None else np.asarray(labels)[idx]     # same permutation as the windows

    fig, ax = plt.subplots(figsize=(5, 4))

    if metric == "pca":
        pca = PCA(n_components=2, random_state=random_state).fit(real)
        scatter_helper(ax, pca.transform(real), pca.transform(generated), labels, color_map)
        ax.set_title("PCA"); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")

    elif metric == "tsne":
        emb = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto",
                   init="pca", random_state=random_state).fit_transform(np.concatenate([real, generated]))
        scatter_helper(ax, emb[:sample_no], emb[sample_no:], labels, color_map)
        ax.set_title("t-SNE"); ax.set_xticks([]); ax.set_yticks([])

    elif metric == "distribution":
        sns.kdeplot(real.ravel(), color="tab:blue", linewidth=2, label="Real", ax=ax, cut=0)
        sns.kdeplot(generated.ravel(), color="tab:orange", linewidth=2, linestyle="--", label="Generated", ax=ax, cut=0)
        ax.set_title("Marginal Distribution"); ax.set_xlabel("Value"); ax.set_ylabel("Density")

    elif metric == "histogramm":
        bins = np.linspace(0, real.max(), bins)
        ax.hist(real.ravel(), bins=bins, density=True, histtype="step", label="real")
        ax.hist(generated.ravel(), bins=bins, density=True, histtype="step", label="generated")
        ax.set_yscale("log")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")

    else:
        raise ValueError(f"unknown metric {metric!r}")

    ax.legend(fontsize=7)
    if labels is not None:
        ax.set_title(f"{ax.get_title()} by {label_name or 'label'} (o real, x generated)")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()