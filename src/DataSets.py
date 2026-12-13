from pathlib import Path
import json
import pandas as pd
import ast
import numpy as np
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import random
import torch
import math
from skmultilearn.model_selection import IterativeStratification
from scipy.stats import ks_2samp, chi2_contingency
import shutil
from torch.utils.data import IterableDataset, get_worker_info
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from src.DataSplitting import remove_daylightsaving

def season_channels(index):
    frac = (index.dayofyear - 1 + (index.hour * 60 + index.minute) / 1440) / 365.25
    ang = 2 * np.pi * frac.to_numpy()
    return np.stack([np.sin(ang), np.cos(ang)]).astype(np.float32)




class h5Dataset(IterableDataset):
    def __init__(self,files,rund_ids,gen_cols,cond_cols,window_length,stride,target_scaler,condition_scaler, target_norm,condition_norm,
                 static_by_run_id,aggregation,resolution=None,shufflefiles=False,
                 shufflewindows=True, buffer_size=0,context_steps=0, context_dropout=0.0, context_noise=0.0, use_season=False,context_reverse=False):
        super().__init__()
        self.files = list(files)
        self.run_ids = list(rund_ids)
        self.gen_cols = list(gen_cols)
        self.cond_cols = list(cond_cols)
        self.all_cols = list(dict.fromkeys(self.gen_cols + self.cond_cols))
        self.window_length = window_length
        self.stride = stride
        self.target_scaler = target_scaler
        self.condition_scaler = condition_scaler
        self.static_by_run_id = static_by_run_id
        self.resolution = resolution
        self.shufflefiles = shufflefiles
        self.shufflewindows = shufflewindows
        self.buffer_size = buffer_size
        self.aggregation = aggregation
        self.target_norm = target_norm
        self.condition_norm = condition_norm
        self.context_steps = context_steps
        self.context_dropout = context_dropout
        self.context_noise = context_noise
        self.use_season = use_season
        self.context_reverse = context_reverse

        if len(self.files) != len(self.run_ids):
            raise ValueError("input doesnt have same length")

        missing_files = [path for path in self.files if not Path(path).exists()]
        missing_norm = [r for r in self.run_ids if r not in self.target_norm or r not in self.condition_norm]
        if missing_norm:
            raise KeyError(f"{len(missing_norm)} run_ids have no norm factors {missing_norm[:3]}")
        if missing_files:
            raise FileNotFoundError(f"{len(missing_files)} files are missing")


    def _read_series(self,path):
        ts = remove_daylightsaving(pd.read_hdf(path, key="timeseries", columns=self.all_cols))

        if self.resolution is not None:
            agg= {col: self.aggregation[col] for col in self.all_cols}
            ts = ts.resample(self.resolution).agg(agg)
            spd = stepsperday(self.resolution)
            if len(ts) % spd or ts.index[0] != ts.index[0].normalize():
                raise ValueError(f"{path}: not whole days or not starting at midnight")

        target = ts[self.gen_cols].to_numpy(dtype=np.float32, copy=False).T
        condition = ts[self.cond_cols].to_numpy(dtype=np.float32, copy=False).T
        season = season_channels(ts.index) if self.use_season else None
        return target, condition,season

    def _add_context(self, target, condition_window, start):
        K = self.context_steps
        if K == 0:
            return condition_window
        n = target.shape[0]
        ctx = np.zeros((n + 1, self.window_length), dtype=np.float32)  # n target channels + 1 mask
        if start >= K and random.random() >= self.context_dropout:
            tail = target[:, start - K:start]  # clean, already scaled
            if self.context_noise > 0:
                tail = tail + self.context_noise * np.random.randn(*tail.shape).astype(np.float32)
            if self.context_reverse:
                tail = tail[:, ::-1]
            ctx[:n, :K] = tail
            ctx[n, :K] = 1.0
        return np.concatenate([condition_window, ctx], axis=0)

    def _prepare_run(self, path, run_id):
        target, condition, season = self._read_series(path)
        target = apply_scaler(target / self.target_norm[run_id], self.target_scaler)
        condition = apply_scaler(condition / self.condition_norm[run_id], self.condition_scaler)
        return target, condition, season

    def _make_sample(self, target, condition, season, run_id, start):
        end = start + self.window_length
        condition_window = np.ascontiguousarray(condition[:, start:end])
        if season is not None:
            condition_window = np.concatenate([condition_window, season[:, start:end]], axis=0)
        condition_window = self._add_context(target, condition_window, start)
        static = self.static_by_run_id[run_id]
        return {
            "target": torch.from_numpy(np.ascontiguousarray(target[:, start:end])),
            "condition": torch.from_numpy(condition_window),
            "static_cat": static["categorical"],
            "static_cont": static["continuous"],
            "static_bool": static["boolean"],
            "target_norm": torch.from_numpy(self.target_norm[run_id]),
            "condition_norm": torch.from_numpy(self.condition_norm[run_id]),
        }


    def __iter__(self):
        workers = get_worker_info()
        items = list(zip(self.files, self.run_ids))

        if workers is not None:
            items = items[workers.id::workers.num_workers]

        if self.shufflefiles:
            random.shuffle(items)

        buffer = []

        for path, run_id in items:
            target, condition, season = self._prepare_run(path, run_id)

            starts = list(range(0, target.shape[1] - self.window_length + 1, self.stride))
            if self.shufflewindows:
                random.shuffle(starts)

            for start in starts:
                sample = self._make_sample(target, condition, season, run_id, start)

                if self.buffer_size <= 0:
                    yield sample
                    continue

                if len(buffer) < self.buffer_size:
                    buffer.append(sample)
                else:
                    idx = random.randrange(self.buffer_size)
                    sample_to_yield = buffer[idx]
                    buffer[idx] = sample
                    yield sample_to_yield

        random.shuffle(buffer)
        for sample in buffer:
            yield sample

class SampleWindowDataset(h5Dataset):
    def __init__(self, index, split_files, **kwargs):

        path_by_run = {Path(p).stem: Path(p) for p in split_files}
        available = index["run_id"].isin(path_by_run)

        if not available.all():
            missing = index.loc[~available, "run_id"].nunique()
            print(f"skipping {missing} runs without a local file "
                  f"({(~available).sum()} windows)")

        index = index[available].reset_index(drop=True)

        run_ids = list(dict.fromkeys(index["run_id"]))

        files = [path_by_run[r] for r in run_ids]

        super().__init__(files,run_ids,shufflefiles=False, shufflewindows=False,buffer_size=0, **kwargs)
        self.index = index.reset_index(drop=True)
        self.starts_per_run = {rid: g for rid,g in self.index.groupby("run_id")}

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        items = list(zip(self.files, self.run_ids))
        w = get_worker_info()
        if w is not None:
            items = items[w.id::w.num_workers]

        for path, run_id in items:
            target, condition, season = self._prepare_run(path, run_id)
            runs = self.starts_per_run[run_id]

            for row, start in zip(runs.index, runs["start_hour"]):
                assert start + self.window_length <= target.shape[1], \
                    f"{run_id}: window {start}-{start + self.window_length} out of range"
                sample = self._make_sample(target, condition, season, run_id, start)
                sample["row"] = row
                yield sample

REPLICATE_KEYS = ["building_id", "year", "weather_seed", "app_ownership_seed"]

def draw_sampling_windows(split_df, strat_cols,n_windows=12 ,n_runs=1, seed=42, replicate=False, num_replicates=1,window_days=1, window_steps=1440):
    rng = np.random.default_rng(seed)
    if replicate:
        split_df_sorted = split_df.sort_values("run_id")
        duplicate_run_numbers_per_group = split_df_sorted.groupby(REPLICATE_KEYS).cumcount()
        # only choose num_replicates max 2
        original_windows = split_df_sorted[duplicate_run_numbers_per_group==0]
        assert num_replicates <=2, "data only contains 3 repetitions=>2 replicates"
        twins = split_df_sorted[duplicate_run_numbers_per_group!=0].set_index(REPLICATE_KEYS)["run_id"]
        rep_counts = twins.groupby(level=REPLICATE_KEYS).size()
        valid_keys = rep_counts[rep_counts >= num_replicates].index
        split_df = original_windows[pd.MultiIndex.from_frame(original_windows[REPLICATE_KEYS]).isin(valid_keys)]

    # select run
    grps = split_df.groupby(strat_cols)
    n = math.ceil((n_runs/len(grps)))
    picked_rows = []
    for key, grp in grps:
        row = grp.sample(n=min(n, len(grp)), random_state=int(rng.integers(1 << 31)))
        picked_rows.append(row)

    rows = pd.concat(picked_rows)

    n_valid = 365 - window_days +1
    month_of_day = pd.DataFrame(pd.date_range("2026-01-01", periods=n_valid).month, columns=["month"])
    end_month = pd.date_range("2026-01-01", periods=365).month[window_days - 1:]
    month_of_day = month_of_day[month_of_day["month"].to_numpy() == end_month.to_numpy()]
    output = []
    window_id = 0
    for _,r in rows.iterrows():
        day_windows = month_of_day.groupby(month_of_day["month"]).apply(lambda s: s.sample(1, random_state=int(rng.integers(1 << 31))))
        # get actual indices since daywindows are tuples cause the multiindex of groupby
        day_idx = day_windows.index.get_level_values(1).to_numpy()
        additional = n_windows - len(day_idx)
        # minimum of 12 Windows no matter the input param
        if additional > 0:
            rest = np.setdiff1d(np.arange(n_valid), day_idx)
            day_idx_new = rng.choice(rest, additional, replace=False)
            day_idx = np.concatenate([day_idx, day_idx_new])

        run_ids = [r["run_id"]]
        if replicate:
            key = tuple(r[k] for k in REPLICATE_KEYS)
            replicate_ids = twins.loc[[key]].head(num_replicates).tolist()
            run_ids.extend(replicate_ids)

        for d in np.sort(day_idx):
            for rep, run_id in enumerate(run_ids):
                output.append((
                    run_id,
                    int(d) * window_steps,
                    int(d),
                    r["building_id"],
                    r["buildingType"],
                    r["buildingAgeBin"],
                    r["year"],
                    window_id,
                    rep,
                ))
            window_id += 1

    return pd.DataFrame(output,columns=["run_id", "start_hour", "day", "building_id",
                                       "buildingType", "buildingAgeBin", "year","window_id", "rep"])


def draw_sampling_runs(split_df, strat_cols, n_runs=1, seed=42, replicate=False, num_replicates=1):
    rng = np.random.default_rng(seed)
    df = split_df.sort_values("run_id")
    if replicate:
        assert num_replicates <= 2, "data only contains 3 repetitions=>2 replicates"
        n_prev = df.groupby(REPLICATE_KEYS).cumcount()
        originals = df[n_prev == 0]
        twins = df[n_prev != 0].set_index(REPLICATE_KEYS)["run_id"]
        counts = twins.groupby(level=REPLICATE_KEYS).size()
        valid = counts[counts >= num_replicates].index
        df = originals[pd.MultiIndex.from_frame(originals[REPLICATE_KEYS]).isin(valid)]

    grps = df.groupby(strat_cols)
    n = math.ceil(n_runs / len(grps))
    rows = pd.concat([g.sample(n=min(n, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in grps])

    out = []
    for pair_id, (_, r) in enumerate(rows.iterrows()):
        ids = [r["run_id"]]
        if replicate:
            ids += twins.loc[[tuple(r[k] for k in REPLICATE_KEYS)]].head(num_replicates).tolist()
        for rep, rid in enumerate(ids):
            out.append((rid, pair_id, rep, r["building_id"], r["buildingType"], r["buildingAgeBin"], r["year"]))
    return pd.DataFrame(out, columns=["run_id", "pair_id", "rep", "building_id", "buildingType", "buildingAgeBin", "year"])

class PreprocessStaticCols:
    def __init__(self, static_cat_cols, static_cont_cols, static_bool_cols):
        self.cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
        self.cont_scaler = StandardScaler()
        self.static_cat_cols = static_cat_cols
        self.static_cont_cols = static_cont_cols
        self.static_bool_cols = static_bool_cols

    def fit(self, train_manifest):
        if self.static_cat_cols:
            self.cat_encoder.fit(train_manifest[self.static_cat_cols])
        if self.static_cont_cols:
            self.cont_scaler.fit(train_manifest[self.static_cont_cols])
        return self

    def transform(self, manifest):
        n = len(manifest)
        if self.static_cat_cols:
            cat = self.cat_encoder.transform(manifest[self.static_cat_cols]).astype(np.int64)
            cat += 1
        else:
            cat = np.zeros((n, 0), dtype=np.int64)


        if self.static_cont_cols:
            cont = self.cont_scaler.transform(manifest[self.static_cont_cols]).astype(np.float32)
        else:
            cont = np.zeros((n, 0), dtype=np.float32)

        if self.static_bool_cols:
            boolean = manifest[self.static_bool_cols].astype(np.float32).to_numpy(copy=True)
        else:
            boolean = np.zeros((n, 0), dtype=np.float32)
        return {
            "categorical": cat,
            "continuous": cont,
            "boolean": boolean,
        }

def existing_filter(manifest_split, split_dir):
    split_dir = Path(split_dir)
    exist = manifest_split["run_id"].apply(lambda run_id:(split_dir / f"{run_id}.h5").exists())
    missing = manifest_split.loc[~exist, "run_id"].tolist()
    filtered = manifest_split.loc[exist].reset_index(drop=True)
    print(f"Missing Files: {len(missing)}\nExisting Files: {len(filtered)}\nTotal: {len(exist)}")
    return filtered, missing

def normalizestatic(manifest_split, split_dir, preprocessor):
    run_ids = manifest_split["run_id"].tolist()
    files = [Path(split_dir) / f"{run_id}.h5" for run_id in run_ids]
    transformed = preprocessor.transform(manifest_split)

    static_by_run_id = {}

    for i, run_id in enumerate(run_ids):
        static_by_run_id[run_id] = {
             "categorical": torch.from_numpy(transformed["categorical"][i]).long(),
            "continuous": torch.from_numpy(transformed["continuous"][i]).float(), # ToDo check impact on stuff like n_persons since its scaled as continous
            "boolean": torch.from_numpy(transformed["boolean"][i]).float(),
        }
    return files, run_ids, static_by_run_id


def stepsperday(resolution):
    if resolution is None:
        return 24*60
    return int(pd.Timedelta("1D") /pd.Timedelta(resolution))

def select_scalers(stats, columns, scaler_by_col, default="zscore", zero_cols=()):
    center, scale, log_mask = [], [], []
    for col in columns:
        s = stats[col]
        kind = scaler_by_col.get(col, default)
        if kind == "zscore":
            c, sc, lg = s["mean"], s["std"], False
        elif kind == "log_zscore":
            c, sc, lg = s["log_mean"], s["log_std"], True
        elif kind == "minmax":
            c, sc, lg = s["min"], s["max"] - s["min"], False
        elif kind == "robust":
            c, sc, lg = s["q0.5"], s["q0.75"] - s["q0.25"], False
        else:
            raise ValueError(f"unknown scaler {kind!r} for {col}")
        if np.isnan(c) or np.isnan(sc):
            raise ValueError(f"{kind} stats are NaN for {col} (log needs a non-negative column)")
        center.append(0.0 if col in zero_cols else c)
        scale.append(sc)
        log_mask.append(lg)
    to_t = lambda v: torch.tensor(v, dtype=torch.float32).unsqueeze(1)
    return to_t(center), to_t(scale), torch.tensor(log_mask, dtype=torch.bool)


def apply_scaler(x, scaler):
    center, scale, log_mask = (t.numpy() for t in scaler)
    x = x.copy()
    x[log_mask] = np.log1p(np.maximum(x[log_mask], 0))
    return (x - center) / (scale + 1e-8)

def scale_dynamic(cond_raw, norm , scaler, season):
    cond = apply_scaler(cond_raw / norm, scaler)
    if season is not None:
        cond = np.concatenate([cond, season], axis=0)
    return cond.astype(np.float32)

def split_windows(cond, window_length):
    run_length = cond.shape[1]
    n_windows = math.ceil(run_length/window_length)
    cond = np.pad(cond, ((0, 0), (0, n_windows * window_length - run_length)), mode="edge")
    windows = [torch.from_numpy(np.ascontiguousarray(cond[:, w * window_length:(w + 1) * window_length])).unsqueeze(dim=0) for w in range(n_windows)]
    return windows, run_length


def invert_scaler(x, scaler, device=None):
    center, scale, log_mask = (t.to(x.device) for t in scaler)
    x = x * (scale + 1e-8) + center
    x[:, log_mask] = torch.expm1(x[:, log_mask])
    return x

def build_norm_factors(manifest_split, columns, norm_by_col):
    factors = {}
    for row in manifest_split.itertuples(index=False):
        f = np.ones((len(columns), 1), dtype=np.float32)
        for i, col in enumerate(columns):
            key = norm_by_col.get(col)
            if key is not None:
                f[i, 0] = getattr(row, key)
        factors[row.run_id] = f
    return factors

def scaled_minmax(stats, columns, scaler):
    center, scale, log_mask = scaler                      # (C,1), (C,1), (C,)
    raw_lo = torch.tensor([stats[c]["min"] for c in columns], dtype=torch.float32).unsqueeze(1)
    raw_hi = torch.tensor([stats[c]["max"] for c in columns], dtype=torch.float32).unsqueeze(1)

    def f(v):
        v = torch.where(log_mask.unsqueeze(1), torch.log1p(v.clamp(min=0)), v)
        return (v - center) / (scale + 1e-8)               # same formula as apply_scaler

    return f(raw_lo).view(1, -1, 1), f(raw_hi).view(1, -1, 1)

def resolve_static(preprocessor, train_df, params, strict=True, optional=()):
    cols = [*preprocessor.static_cat_cols, *preprocessor.static_cont_cols, *preprocessor.static_bool_cols]
    unknown = [k for k in params if k not in cols]
    if unknown:
        raise KeyError(f"unknown static parameters: {unknown}")
    missing = [c for c in cols if c not in params and c not in optional]
    if strict and missing:
        raise KeyError(f"missing static parameters: {missing}")

    for c, cats in zip(preprocessor.static_cat_cols, preprocessor.cat_encoder.categories_):
        if c in params and params[c] not in cats:
            raise ValueError(f"{c}={params[c]!r} not in training categories {list(cats)}")

    row = {}
    defaults = {}
    defaults.update({c: train_df[c].mode().iloc[0] for c in preprocessor.static_cat_cols})
    defaults.update({c: train_df[c].median() for c in preprocessor.static_cont_cols})
    defaults.update({c: bool(train_df[c].mode().iloc[0]) for c in preprocessor.static_bool_cols})

    row = {c: defaults[c] for c in cols if not strict or c in optional}
    row.update(params)
    return row

def static_tensors(preprocessor, row, batch_size, device="cpu"):
    out = preprocessor.transform(pd.DataFrame([row] * batch_size))
    return {"static_cat": torch.from_numpy(out["categorical"]).long().to(device),
            "static_cont": torch.from_numpy(out["continuous"]).float().to(device),
            "static_bool": torch.from_numpy(out["boolean"]).float().to(device)}

def build_condition(preprocessor, train_df, params, batch_size, device="cpu", strict=False):
    return static_tensors(preprocessor, resolve_static(preprocessor, train_df, params, strict), batch_size, device)






