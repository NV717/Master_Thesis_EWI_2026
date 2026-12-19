import json
import sys
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT / "notebooks")

import numpy as np
import torch, wandb
from src.ConditioningDropout import CondDropout
from src.DataPipeline import DataPipeline
from src.DataSplitting import load_split_manifests
from src.Diffusion import DiffusionSchedule
from src.trainloop import build_model, build_optimizer, build_ema, train, build_scheduler
from src.Evaluation import make_evaluator

def make_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def main():
    wandb.login()
    torch.set_float32_matmul_precision("high")
    run_dir = ROOT / "outputs" / "runs" / sys.argv[1]
    c = json.loads((run_dir / "config.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if c.get("seed") is not None:
        make_seeds(c["seed"])

    pipe = DataPipeline.load_files(run_dir / "data", load_split_manifests(c["manifests"]))
    cond = CondDropout.from_config(pipe.cfg)
    bs, nw = c["batch_size"], c["num_workers"]
    train_dl = pipe.dataloader(pipe.dataset("train", train=True), bs, train=True, num_workers=nw)
    train_eval_dl = pipe.dataloader(pipe.windowdataset("train", pipe.Window_drawer("train", 1, 1, seed=0)), bs, num_workers=0)
    val_dl = pipe.dataloader(pipe.windowdataset("val", pipe.Window_drawer("val", 1, 1, seed=0)), bs, num_workers=0)

    # model
    schedule = DiffusionSchedule.make(c["schedule"], timesteps=c["timesteps"]).to(device)
    model = build_model(c["model"], device)
    optimizer = build_optimizer(model, c["optimizer"])
    #todo i dont like this
    ds = train_dl.dataset
    n_steps = ds._read_series(ds.files[0])[0].shape[1]  # time steps in one run (after resampling)
    windows_per_file = (n_steps - ds.window_length) // ds.stride + 1
    steps_per_epoch = windows_per_file * len(ds.files) // bs
    scheduler = build_scheduler(optimizer, c.get("scheduler"), c["epochs"] * steps_per_epoch)

    ema = build_ema(model, c["ema"])
    x0_min, x0_max = pipe.x0_minmax()

    eval_idx = pipe.Window_drawer("val", n_runs=39, n_windows=12, seed=0, replicate=True)
    print(len(eval_idx), eval_idx.window_id.nunique(), "windows")
    eval_fn = make_evaluator(pipe, schedule, cond, "val", eval_idx, device=device) #todo change split back to val

    wb = c["wandb"]
    run = wandb.init(project=wb["project"], group=wb["group"],
                     name=f"{wb['comment']}_{run_dir.name}", config=c)
    try:
        train(model, schedule, train_dl, optimizer, ema, device,
              epochs=c["epochs"], loss_type=c["loss_type"], run=run, run_dir=run_dir,
              config=c, extras={"x0_min": x0_min, "x0_max": x0_max},
              val_dataloader=val_dl, train_eval_dataloader=train_eval_dl,
              val_every_steps=c["val_every_steps"], val_batches=c["val_batches"],
              ckpt_every_steps=c["ckpt_every_steps"], val_raw=c["val_raw"],
              boundary_weight=c["boundary_weight"] if pipe.cfg.context_steps else None,

              cond=cond, amp=c.get("amp", False),scheduler=scheduler,
              eval_fn=eval_fn, eval_every_epochs=c.get("eval_every_epochs", 1))
    finally:
        run.finish()


if __name__ == "__main__":
    main()