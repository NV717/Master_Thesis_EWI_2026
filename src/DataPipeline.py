from __future__ import annotations
import hashlib
import json
from pathlib import Path
import joblib
import torch
import pandas as pd
import numpy as np
from src.DataConfig import DataConfig
from src.Inference import  scale_dynamic, split_windows
from src.DataSets import PreprocessStaticCols, existing_filter, select_scalers, apply_scaler, scaled_minmax, build_norm_factors, h5Dataset, SampleWindowDataset, normalizestatic, draw_sampling_windows,build_condition, resolve_static, season_channels, static_tensors, draw_sampling_runs
from src.DataSplitting import load_split_manifests, validate_split_manifests, load_precalc_stats, calc_scaler_stats, save_stats, make_unique_stat_file_name
from torch.utils.data import DataLoader


# def make_splits(manifest, strat_cols,split_params):
#     out = split_manifests(manifest, strat_cols,**split_params)
#     return {"train": out[7], "val": out[8], "test": out[9],
#             "holdout_building": out[11], "holdout_year": out[12], "holdout_both": out[13]}

def make_splits(manifests):
    if all(isinstance(v, pd.DataFrame) for v in manifests.values()):
        return validate_split_manifests(dict(manifests))
    return load_split_manifests(manifests)

def add_share_cols(train_df, prefix="apl_"):
    cols = [c for c in train_df.columns if c.startswith(prefix) and train_df[c].std() > 0]
    return list(train_df[cols].T.drop_duplicates().index)

def hash_checker(split_dfs):
    ids = {k: sorted(df["run_id"].tolist()) for k, df in split_dfs.items()}
    return hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()[:12]

class DataPipeline:
    def __init__(self, cfg, split_dfs, preprocessor, stats, split_hash_, missing):
        self.cfg = cfg
        self.split_dfs = split_dfs # after existing filter
        self.preprocessor = preprocessor
        self.stats = stats
        self.split_hash = split_hash_ # before filter
        self.missing = missing
        self.target_scaler = select_scalers(stats, cfg.target_cols, scaler_by_col=cfg.scaler_by_col, zero_cols=cfg.zero_cols)
        self.condition_scaler = select_scalers(stats, cfg.dynamic_cond_cols, scaler_by_col=cfg.scaler_by_col, zero_cols=cfg.zero_cols)

    @classmethod
    def build(cls, cfg
              , manifests, compute_stats_if_missing=False):

        full = make_splits(manifests)
        h = hash_checker(full)
        filtered = {}
        missing = {}
        for name, df in full.items():
            filtered[name], missing[name] = existing_filter(df, cfg.split_dirs[name])
        preprocessor = PreprocessStaticCols(static_cat_cols=cfg.static_cat_cols,static_cont_cols=cfg.static_cont_cols,
                                            static_bool_cols=cfg.static_bool_cols).fit(filtered["train"])
        stats = cls.load_scaler_stats(cfg, filtered["train"], compute_stats_if_missing)
        return cls(cfg, filtered, preprocessor, stats, h, missing)

    @staticmethod
    def load_scaler_stats(cfg,train_df, compute):
        run_ids = train_df["run_id"].to_list()
        stats_dir = Path(cfg.stats_dir)
        try:
            stats, meta = load_precalc_stats(cfg.resolution, cfg.norm_method,cfg.stat_calc_columns, run_ids, cfg.norm_variant,stats_dir)
            return stats
        except FileNotFoundError:
            if not compute:
                raise
        print("no files found, computing stats insted")
        files = [Path(cfg.split_dirs["train"]) / f"{r}.h5" for r in run_ids]
        factors = build_norm_factors(train_df, cfg.stat_calc_columns, cfg.norm_by_col)
        raw = calc_scaler_stats(files, run_ids, cfg.stat_calc_columns, cfg.ts_agg, resolution=cfg.resolution, norm_factors=factors)
        stats_dir.mkdir(parents=True, exist_ok=True)
        path = make_unique_stat_file_name(cfg.resolution, cfg.norm_method, cfg.norm_by_col, cfg.stat_calc_columns, run_ids,stats_dir)
        save_stats(path, cfg.resolution, cfg.stat_calc_columns, raw, norm_by_col=cfg.norm_by_col)
        return {col: {k: float(v[i]) for k, v in raw.items()} for i, col in enumerate(cfg.stat_calc_columns)}

    def save_files(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.cfg.save(path / "data_config.json")
        (path / "stats.json").write_text(json.dumps(self.stats, indent=2))
        joblib.dump(self.preprocessor, path / "preprocessor.joblib")
        (path / "meta.json").write_text(json.dumps({
            "split_hash": self.split_hash, "missing": self.missing,
            "n_runs": {k: len(v) for k, v in self.split_dfs.items()}}, indent=2))
        print(f"saved data pipeline (split {self.split_hash}) to {path}")

    @classmethod
    def load_files(cls, path, manifests, split_dirs=None, stats_dir=None):
        path = Path(path)
        cfg = DataConfig.load(path / "data_config.json")
        if split_dirs:
            cfg.split_dirs = {**cfg.split_dirs, **{k: str(v) for k, v in split_dirs.items()}}
        if stats_dir:
            cfg.stats_dir = str(stats_dir)
        meta = json.loads((path / "meta.json").read_text())
        full = make_splits(manifests)

        if hash_checker(full) != meta["split_hash"]:
            raise ValueError(f"recomputed split {hash_checker(full)} != stored {meta['split_hash']}")
        filtered = {name: existing_filter(df, cfg.split_dirs[name])[0] for name, df in full.items()}
        stats = json.loads((path / "stats.json").read_text())
        return cls(cfg, filtered, joblib.load(path / "preprocessor.joblib"), stats, meta["split_hash"], meta["missing"])

    @property
    def cat_cardinalities(self):
        if not self.cfg.static_cat_cols:
            return []
        return [len(cats) for cats in self.preprocessor.cat_encoder.categories_]

    def model_kwargs(self):
        return dict(
                    channels=len(self.cfg.target_cols),
                    cat_cardinalities=self.cat_cardinalities,
                    n_cont=len(self.cfg.static_cont_cols),
                    n_bool=len(self.cfg.static_bool_cols)+ self.cfg.n_static_flags,
                    n_dyn_cond_cols=self.cfg.n_dyn_model_cols)

    def x0_minmax(self):
        return scaled_minmax(self.stats, self.cfg.target_cols, self.target_scaler)


    # Dataloader and Sets

    def prepare_data(self, split):
        cache = self.__dict__.setdefault("prepared_data", {})
        if split not in cache:
            df = self.split_dfs[split]
            files, run_ids, static = normalizestatic(df, self.cfg.split_dirs[split], self.preprocessor)
            cache[split] = dict(files=files, run_ids=run_ids, static=static, target_norm=build_norm_factors(df, self.cfg.target_cols, self.cfg.norm_by_col),
                                condition_norm=build_norm_factors(df, self.cfg.dynamic_cond_cols, self.cfg.norm_by_col))
        return cache[split]

    def fill_dataset(self, split, augment):
        cfg = self.cfg
        prep = self.prepare_data(split)
        return dict(
            gen_cols= cfg.target_cols,
            cond_cols= cfg.dynamic_cond_cols,
            window_length= cfg.window_length,
            stride = cfg.stride,
            target_scaler = self.target_scaler,
            condition_scaler = self.condition_scaler,
            static_by_run_id = prep["static"],
            resolution=cfg.resolution,
            aggregation=cfg.ts_agg,
            target_norm=prep["target_norm"],
            condition_norm=prep["condition_norm"],
            context_steps=cfg.context_steps,
            context_reverse=cfg.context_reverse,
            use_season=cfg.use_season,
            context_dropout=cfg.context_dropout if augment else 0.0,
            context_noise=cfg.context_noise if augment else 0.0
        )

    def dataset(self, split, train=False):
        prep = self.prepare_data(split)
        return h5Dataset(
            files=prep["files"],
            rund_ids=prep["run_ids"],
            shufflefiles=train,
            shufflewindows=train,
            buffer_size=self.cfg.buffer_size if train else 0,
            **self.fill_dataset(split, augment=train)
        )


    def Window_drawer(self, split, n_runs, n_windows, seed=0, replicate=False, num_replicates=1):
        return draw_sampling_windows(split_df=self.split_dfs[split],
                                     strat_cols=self.cfg.strat_cols,
                                     n_runs=n_runs,n_windows= n_windows,
                                     window_steps=self.cfg.steps_per_day, seed=seed,
                                     window_days=self.cfg.window_days, replicate=replicate, num_replicates=num_replicates)

    def Year_drawer(self, split, n_runs, seed=0, replicate=False, num_replicates=1):
        return draw_sampling_runs(split_df=self.split_dfs[split],
                                  strat_cols=self.cfg.strat_cols,
                                  n_runs=n_runs, seed=seed,
                                  replicate=replicate,
                                  num_replicates=num_replicates)

    def windowdataset(self, split, index):
        prep = self.prepare_data(split)
        return SampleWindowDataset(index=index,split_files=prep["files"], **self.fill_dataset(split, augment=False))

    def dataloader(self, dataset, batchsize=32, train=False, num_workers=4):
        param_dict = dict(batch_size=batchsize, num_workers=num_workers, drop_last=train, pin_memory=True, timeout=0)
        if num_workers >0:
            param_dict.update(persistent_workers=True,prefetch_factor=2, multiprocessing_context="spawn")
        return DataLoader(dataset, **param_dict)

    def static_condition(self, params, batch_size, split="train", device="cpu", strict=True):
        return build_condition(self.preprocessor, self.split_dfs[split], params, batch_size, device, strict=strict)

    def custom_condition(self, params, dynamic, n_samples=1, strict=True,drop=(),context=None, device="cpu"):
        cfg = self.cfg
        drop = tuple(drop)
        unknown = set(drop) - set(cfg.cond_groups) - {"static_cat", "static_cont"}

        if unknown:
            raise ValueError(f"unknown groups {unknown}, allowed: {[*cfg.cond_groups, 'static_cat', 'static_cont']}")

        dropped_cols = [c for g in drop if g in cfg.cond_groups and not isinstance(cfg.cond_groups[g], str) for c in cfg.cond_groups[g]]

        extra = set(dynamic.columns) - set(cfg.dynamic_cond_cols)
        if extra:
            raise ValueError(f"unknown dynamic columns {extra}")

        missing = [c for c in cfg.dynamic_cond_cols if c not in dynamic and c not in dropped_cols]
        if missing:
            raise ValueError(f"dynamic is missing {missing} (or drop their group)")

        dynamic = dynamic.reindex(columns=list(cfg.dynamic_cond_cols)).fillna({c: 0.0 for c in dropped_cols})
        if dynamic.isna().any().any():
            raise ValueError("dynamic contains NaN")

        idx = dynamic.index
        if not isinstance(idx, pd.DatetimeIndex):
            raise ValueError("dynamic needs a DatetimeIndex")
        if not (idx.to_series().diff().dropna() == pd.Timedelta(cfg.resolution)).all():
            raise ValueError(f"index must be regular at {cfg.resolution}")
        if len(dynamic) % cfg.steps_per_day or idx[0] != idx[0].normalize():
            raise ValueError("dynamic must cover whole days and start at midnight")

        norm_keys = set(cfg.norm_by_col.values())
        static_cols = [*self.preprocessor.static_cat_cols, *self.preprocessor.static_cont_cols, *self.preprocessor.static_bool_cols]
        optional = [c for c in static_cols if c not in norm_keys
                    and (("static_cat" in drop and c in self.preprocessor.static_cat_cols)
                         or ("static_cont" in drop and c not in self.preprocessor.static_cat_cols))]

        row = resolve_static(self.preprocessor, self.split_dfs["train"], params, strict, optional)
        missing_norm = [k for k in norm_keys if k not in params]
        if strict and missing_norm:
                    raise KeyError(f"norm factors need {missing_norm} in params")
        man = pd.DataFrame([{"run_id": "custom", **row}])
        target_norm = build_norm_factors(man, cfg.target_cols, cfg.norm_by_col)["custom"]

        init_ctx = None
        if context is not None:
            ctx_steps = cfg.context_steps
            if ctx_steps <= 0:
                raise ValueError("this model was trained without context")
            if set(context.columns) != set(cfg.target_cols):
                raise ValueError(f"context needs columns {cfg.target_cols}")
            context = context[list(cfg.target_cols)]
            step = pd.Timedelta(cfg.resolution)
            if not (context.index.to_series().diff().dropna() == step).all():
                raise ValueError(f"context index must be regular at {cfg.resolution}")
            if context.index[-1] + step != idx[0]:
                raise ValueError("context must end exactly one step before dynamic starts")
            if len(context) < ctx_steps:
                raise ValueError(f"context needs at least {ctx_steps} steps, got {len(context)}")
            context = context.iloc[-ctx_steps:]
            if context.isna().any().any():
                raise ValueError("context contains NaN")

            ctx = apply_scaler(context.to_numpy(np.float32).T / target_norm, self.target_scaler)
            init_ctx = torch.from_numpy(ctx.astype(np.float32)).unsqueeze(dim=0).repeat(n_samples, 1, 1).to(device)

        condition_norm = build_norm_factors(man, cfg.dynamic_cond_cols, cfg.norm_by_col)["custom"]

        season = season_channels(idx) if cfg.use_season else None
        cond = scale_dynamic(dynamic.to_numpy(np.float32).T, condition_norm, self.condition_scaler, season)
        windows, n_steps = split_windows(cond, cfg.window_length)

        return dict(**static_tensors(self.preprocessor, row, n_samples, device),
                    windows=windows, n_steps=n_steps, index=idx, dynamic=dynamic,init_ctx=init_ctx,
                    target_norm=target_norm, condition_norm=condition_norm, row=row,
                    keep={g: False for g in drop})


def split_condition(self, cond):
    n = len(self.cfg.dynamic_cond_cols)
    season = 2 if self.cfg.use_season else 0
    return dict(dynamic=cond[:, :n], season=cond[:, n:n + season] if season else None,
                context=cond[:, n + season:-1] if self.cfg.context_steps else None,
                mask=cond[:, -1] if self.cfg.context_steps else None)

