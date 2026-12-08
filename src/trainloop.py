from datetime import datetime
from src.Diffusion import p_losses
from ema_pytorch import EMA
from torch.optim import Adam, AdamW
from src.Unet1d import Unet1D
from src.Unet2d import Unet2D
from diffusers.optimization import get_scheduler
from src.DataSets import *
from src.DataSplitting import *
from src.DiT import DiT1d
import torch

MODELS = {"Unet1d": Unet1D, "Unet2d": Unet2D, "DiT": DiT1d}

MODEL_PARAM_DEFAULTS = {"Unet1d": dict(dim=64, dim_mults=(1, 2, 4), resnet_block_groups=8, mid_attn="full", level_attn="none"),
                        "Unet2d": dict(dim=64, dim_mults=(1, 2, 4), resnet_block_groups=8, mid_attn="full", level_attn="none"),
                        "DiT": dict(hidden_size=256, depth=6, num_heads=8, patch_size=15,mlp_ratio=4.0, dropout=0.0, out_conv=True),
}

def build_model(cfg, device):
    cfg = dict(cfg)
    model_type = cfg.pop("model_type", "1d")
    if "dim_mults" in cfg:
        cfg["dim_mults"] = tuple(cfg["dim_mults"])
    if model_type not in MODELS:
        raise ValueError(f"unknown model_type {model_type!r}, choose from {list(MODELS)}")
    cls = MODELS[model_type]
    return cls(**cfg).to(device)

def build_optimizer(model, cfg):
    return AdamW(model.parameters(), **{"weight_decay": 0.0, **cfg})

def build_ema(model, cfg):
    return EMA(model, **cfg)

def train(model, schedule, dataloader, optimizer, ema, device, *,
          epochs, loss_type="l2", run=None, log_every=100,
          run_dir=None, config=None, extras=None, save_every=1,
          start_epoch=0, global_step=0, val_raw=False,
          val_dataloader=None, train_eval_dataloader=None,
          val_every_steps=None, val_batches=None, ckpt_every_steps=None
          , boundary_weight=None, cond=None, amp=False,  scheduler=None,
          eval_fn=None, eval_every_epochs=1):

    schedule = schedule.to(device)
    epoch_losses = []
    best_val = float("inf")

    def run_validation(epoch, global_step):
        nonlocal best_val
        val_loss, val_per_t = validate(ema.ema_model, schedule, val_dataloader, device,
                                       loss_type=loss_type, n_batches=val_batches,cond=cond)
        print(f"step {global_step}: val_loss_ema={val_loss:.4f}")
        if run is not None:
            run.log({"val/loss_ema": val_loss,
                     **{f"val/loss_ema_t{t}": v for t, v in val_per_t.items()},
                     "epoch": epoch + 1, "global_step": global_step})
        if train_eval_dataloader is not None:
            train_eval, train_eval_per_t = validate(ema.ema_model, schedule, train_eval_dataloader, device,
                                     loss_type=loss_type, n_batches=val_batches,cond=cond)
            if run is not None:
                run.log({"train_eval/loss_ema": train_eval,
                         **{f"train_eval/loss_ema_t{t}": v for t, v in train_eval_per_t.items()},
                         "epoch": epoch + 1, "global_step": global_step})

            if run_dir is not None and val_loss < best_val:
                best_val = val_loss
                checkpoint(run_dir / "best.pt", epoch, global_step)
                print(f"step {global_step}: new best.pt (val_loss_ema={val_loss:.4f})")

        if val_raw:
            raw_loss, _ = validate(model, schedule, val_dataloader, device,
                                   loss_type=loss_type, n_batches=val_batches,cond=cond)
            model.train()
            if run is not None:
                run.log({"val/loss_raw": raw_loss, "epoch": epoch + 1, "global_step": global_step})



    def checkpoint(path, epochs_done, global_step):
        save_checkpoint(path, model=model, ema=ema, optimizer=optimizer, epoch=epochs_done,
                        global_step=global_step, config=config, extras=extras,scheduler=scheduler)

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss, num_batches = 0.0, 0

        for step, batch in enumerate(tqdm(dataloader, desc=f"epoch {epoch + 1}/{epochs}")):
            x = batch["target"].to(device)
            dyn = batch["condition"].to(device)
            static_cat = batch["static_cat"].to(device)
            static_cont = batch["static_cont"].to(device)
            static_bool = batch["static_bool"].to(device)

            t = torch.randint(0, schedule.timesteps, (x.shape[0],), device=device).long()

            optimizer.zero_grad()
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
                loss = p_losses(model, schedule, x, t, static_cat, static_cont, static_bool,
                            dyn=dyn, loss_type=loss_type, boundary_weight=boundary_weight, cond=cond, drop=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            ema.update()

            l = loss.item()
            running_loss += l
            num_batches += 1

            if step % log_every == 0:
                print(f"Loss: {l:.4f}")
            if run is not None:
                run.log({
                    "train/loss": l,
                    "train/grad_norm": grad_norm.item(),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch": epoch + 1,
                    "global_step": global_step,
                })
            global_step += 1

            if val_dataloader is not None and val_every_steps and global_step % val_every_steps == 0:
                run_validation(epoch, global_step)
            if run_dir is not None and ckpt_every_steps and global_step % ckpt_every_steps == 0:
                checkpoint(run_dir / "last.pt", epoch, global_step)   # epoch not finished yet

        epoch_loss = running_loss / num_batches
        epoch_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}: loss={epoch_loss:.4f}")
        if run is not None:
            run.log({"epoch/loss": epoch_loss, "epoch": epoch + 1})

        if eval_fn is not None and (epoch + 1) % eval_every_epochs == 0:
            logs = eval_fn(ema.ema_model)
            print(logs)
            if run is not None:
                run.log({**logs, "epoch": epoch + 1, "global_step": global_step})

        if run_dir is not None:
            checkpoint(run_dir / "last.pt", epoch + 1, global_step)
            if (epoch + 1) % save_every == 0:
                checkpoint(run_dir / f"epoch_{epoch + 1:03d}.pt", epoch + 1, global_step)

    if run_dir is not None:
        checkpoint(run_dir / "final.pt", epochs, global_step)
    return {"epoch_losses": epoch_losses, "global_step": global_step}

def make_run_dir(config, root="outputs/runs", experiment=None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    h = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:6]
    if experiment:
        run_dir = Path(root) / f"{stamp}_{h}_{experiment}"
    else:
        run_dir = Path(root) / f"{stamp}_{h}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    return run_dir

def make_model_cfg(pipe, model_type="1d", use_day_index=False, **model_params):
    if model_type not in MODEL_PARAM_DEFAULTS:
        raise ValueError(f"unknown model_type {model_type!r}, choose from {list(MODEL_PARAM_DEFAULTS)}")

    model_cfg = dict(
        model_type = model_type,
        use_day_index = use_day_index,
        steps_per_day = pipe.cfg.steps_per_day,
        ** {**MODEL_PARAM_DEFAULTS[model_type], **model_params},
        ** pipe.model_kwargs(),
        )

    if model_type == "Unet2d":
        model_cfg["n_days"] = pipe.cfg.window_days
    return model_cfg

def save_checkpoint(path, *, model, ema, optimizer,
                    epoch, global_step, config, extras=None,scheduler=None):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "config": config,
        "extras": extras or {},
    }, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model=None, ema=None, optimizer=None, scheduler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model"])
    if ema is not None:
        ema.load_state_dict(ckpt["ema"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt


@torch.inference_mode()
def validate(model, schedule, dataloader, device, *, loss_type="l2",
             n_batches=None, n_t=10, seed=0,cond=None):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    t_grid = torch.linspace(0, schedule.timesteps - 1, n_t).long().tolist()
    sums, count = {t: 0.0 for t in t_grid}, 0

    for i, batch in enumerate(dataloader):
        if n_batches is not None and i >= n_batches:
            break
        x = batch["target"].to(device)
        dyn = batch["condition"].to(device)
        sc, sn, sb = (batch[k].to(device) for k in ("static_cat", "static_cont", "static_bool"))

        for t_val in t_grid:
            t = torch.full((x.shape[0],), t_val, device=device, dtype=torch.long)
            noise = torch.randn(x.shape, device=device, generator=gen)
            sums[t_val] += p_losses(model, schedule, x, t, sc, sn, sb, noise=noise,
                                    dyn=dyn, loss_type=loss_type, cond=cond).item()
        count += 1

    per_t = {t: s / count for t, s in sums.items()}
    return sum(per_t.values()) / len(per_t), per_t


def build_scheduler(optimizer, cfg, total_steps):
    if not cfg or cfg.get("type", "none") == "none":
        return None
    return get_scheduler(
        cfg["type"],
        optimizer,
        num_warmup_steps=int(cfg.get("warmup_steps", 0)),
        num_training_steps = total_steps,
        )