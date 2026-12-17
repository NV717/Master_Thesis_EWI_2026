from __future__ import annotations
from inspect import isfunction
from diffusers import DPMSolverMultistepScheduler
from torch import nn
import torch.nn.functional as F
from src.DataSets import *
from src.DataSplitting import *

from dataclasses import dataclass, fields

'''The general Layout was based on the DDPM Pytorch implementation https://github.com/lucidrains/denoising-diffusion-pytorch. 
Additionally some design cues where adapted from https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/unet.py
Some helper functions and the noise schedule were adopted as is while the Rest
was heavily modified for 1d timeseries use'''


# helper functions

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


# Embedding
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class StaticConditionEmbedder(nn.Module):
    def __init__(self, cat_cardinalities, n_cont, n_bool, cond_dim, out_dim):
        super().__init__()
        # one Embedding per categorical column (buildingType, buildingAgeBin, ...)
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(card + 1, cond_dim) for card in cat_cardinalities  # +1 for the OrdinalEncoder's unknown/pad index
        ])
        in_dim = len(cat_cardinalities) * cond_dim + n_cont + n_bool
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, static_cat, static_cont, static_bool):
        cat_parts = [emb(static_cat[:, i]) for i, emb in enumerate(self.cat_embeds)]
        c = torch.cat(cat_parts + [static_cont, static_bool], dim=-1)
        return self.mlp(c)

#noise schedules and forward process q
def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def quadratic_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2

def sigmoid_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    betas = torch.linspace(-6, 6, timesteps)
    return torch.sigmoid(betas) * (beta_end - beta_start) + beta_start


BETA_SCHEDULES = {
    "cosine": cosine_beta_schedule,
    "linear": linear_beta_schedule,
    "quadratic": quadratic_beta_schedule,
    "sigmoid": sigmoid_beta_schedule,
}
@dataclass(frozen=True)
class DiffusionSchedule:
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas_cumprod: torch.Tensor
    sqrt_recipm1_alphas_cumprod: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor

    @property
    def timesteps(self) -> int:
        return len(self.betas)

    @classmethod
    def from_betas(cls, betas: torch.Tensor) -> DiffusionSchedule:
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        ac_prev = F.pad(ac[:-1], (1, 0), value=1.0)
        return cls(
            betas=betas,
            alphas=alphas,
            alphas_cumprod=ac,
            alphas_cumprod_prev=ac_prev,
            sqrt_recip_alphas=torch.sqrt(1.0 / alphas),
            sqrt_alphas_cumprod=torch.sqrt(ac),
            sqrt_one_minus_alphas_cumprod=torch.sqrt(1.0 - ac),
            sqrt_recip_alphas_cumprod=torch.sqrt(1.0 / ac),
            sqrt_recipm1_alphas_cumprod=torch.sqrt(1.0 / ac - 1.0),
            posterior_variance=betas * (1.0 - ac_prev) / (1.0 - ac),
            posterior_mean_coef1=betas * torch.sqrt(ac_prev) / (1.0 - ac),
            posterior_mean_coef2=(1.0 - ac_prev) * torch.sqrt(alphas) / (1.0 - ac),
        )

    @classmethod
    def make(cls, name: str = "sigmoid", timesteps: int = 1000) -> DiffusionSchedule:
        return cls.from_betas(BETA_SCHEDULES[name](timesteps))

    def to(self, device) -> DiffusionSchedule:
        return type(self)(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def extract(self, name: str, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        out = getattr(self, name).gather(-1, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    # Forward Diffusion Process
    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        return (self.extract("sqrt_alphas_cumprod", t, x0.shape) * x0
                + self.extract("sqrt_one_minus_alphas_cumprod", t, x0.shape) * noise)



#Loss functions
def p_losses(denoise_model, schedule,x_start, t, static_cat, static_cont,
             static_bool, noise=None, dyn=None, loss_type="l1", boundary_weight=None,cond=None, drop=False):
    if noise is None:
        noise = torch.randn_like(x_start)

    x_noisy = schedule.q_sample(x0=x_start, t=t, noise=noise)

    ctx_mask = None

    if boundary_weight is not None and dyn is not None and dyn.shape[1] > 0:
        mask_idx = cond.ctx_mask_idx if cond is not None and cond.ctx_mask_idx is not None else dyn.shape[1] - 1
        ctx_mask = dyn[:, mask_idx:mask_idx+1,:]

    if cond is not None:
        keep = cond.draw_dropout(static_cat) if drop else cond.keep_all(static_cat)
        dyn, static_cat, static_cont, static_bool = cond.apply(dyn, static_cat, static_cont, static_bool, keep)


    predicted_noise = denoise_model(x_noisy, t, static_cat, static_cont, static_bool, dyn)

    if loss_type == 'l1':
        loss = F.l1_loss(noise, predicted_noise,reduction="none")
    elif loss_type == 'l2':
        loss = F.mse_loss(noise, predicted_noise,reduction="none")
    elif loss_type == "huber":
        loss = F.smooth_l1_loss(noise, predicted_noise,reduction="none")
    else:
        raise NotImplementedError()

    if ctx_mask is not None:
        bw = torch.as_tensor(boundary_weight, dtype=loss.dtype, device=loss.device).reshape(1, -1, 1)
        w = 1.0 + (bw - 1.0) * ctx_mask
        loss = loss * (w / w.mean())

    return loss.mean()

# Reverse Diffusion Process p and Classifier Free Guidance
"""https://arxiv.org/pdf/2207.12598"""
@torch.inference_mode()
def predict_noise(model, x,t,static_cat, static_cont, static_bool, dyn, cond=None, keep=None, scale=1.0):
    if cond is None:
        return model(x, t, static_cat, static_cont, static_bool, dyn)

    if keep is None:
        keep = cond.keep_all(static_cat, 1.0)
    dyn1, static_cat1, static_cont1, static_bool1 = cond.apply(dyn, static_cat, static_cont, static_bool, keep)
    eps_cond = model(x,t, static_cat1, static_cont1, static_bool1, dyn1)
    if scale == 1.0:
        return eps_cond
    # Classifier Free Guidance
    dyn2, static_cat2, static_cont2, static_bool2 = cond.apply(dyn, static_cat, static_cont, static_bool, cond.keep_all(static_cat, 0.0))
    eps_uncond = model(x,t, static_cat2, static_cont2, static_bool2, dyn2)
    return eps_uncond + scale*(eps_cond-eps_uncond)

@torch.inference_mode()
def compute_channel_minmax(dataloader, n_channels, key="target", channel_dim=1, progress=True):
    reduce_dims = tuple(d for d in range(3) if d != channel_dim)
    lo = torch.full((n_channels,), float("inf"))
    hi = torch.full((n_channels,), float("-inf"))

    for batch in tqdm(dataloader, disable=not progress):
        x = batch[key].float().cpu()
        lo = torch.minimum(lo, x.amin(dim=reduce_dims))
        hi = torch.maximum(hi, x.amax(dim=reduce_dims))

    return lo.view(1, -1, 1), hi.view(1, -1, 1)

@torch.inference_mode()
def p_sample(model, x, t, t_index,schedule,static_cat, static_cont, static_bool, dyn=None,clip_range=None,
             cond=None, keep=None, scale=1.0):
    pred_noise = predict_noise(model, x, t, static_cat, static_cont, static_bool, dyn, cond, keep, scale)

    # predict x0 from x_t and the predicted noise
    x0 = (schedule.extract("sqrt_recip_alphas_cumprod", t, x.shape) * x
          - schedule.extract("sqrt_recipm1_alphas_cumprod", t, x.shape) * pred_noise)
    if clip_range is not None:
        lo, hi = clip_range
        x0 = torch.clamp(x0, lo.to(x.device), hi.to(x.device))

    # posterior mean q(x_{t-1} | x_t, x0)
    model_mean = (schedule.extract("posterior_mean_coef1", t, x.shape) * x0
                  + schedule.extract("posterior_mean_coef2", t, x.shape) * x)

    if t_index == 0:
        return model_mean
    noise = torch.randn_like(x)
    return model_mean + torch.sqrt(schedule.extract("posterior_variance", t, x.shape)) * noise

@torch.inference_mode()
def p_sample_loop(model, shape, schedule, static_cat, static_cont, static_bool,
                  dyn=None, clip_range=None, return_trajectory=False,cond=None, keep=None, scale=1.0):
    device = next(model.parameters()).device
    schedule = schedule.to(device)
    b = shape[0]
    x = torch.randn(shape, device=device)
    traj = []

    for i in tqdm(reversed(range(schedule.timesteps)), desc="sampling", total=schedule.timesteps):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        x = p_sample(model, x, t, i, schedule, static_cat, static_cont, static_bool,
                     dyn, clip_range, cond, keep, scale)
        if return_trajectory:
            traj.append(x.cpu().numpy())
    return traj if return_trajectory else x.cpu()

def sample_dpm(model, shape, schedule, static_cat, static_cont, static_bool, dyn=None, num_steps=20,
               clip_range=None, cond=None, keep=None, scale=1.0, algorithm="dpmsolver++", progress=False):
    device = next(model.parameters()).device
    solver = DPMSolverMultistepScheduler(
        num_train_timesteps=schedule.timesteps,
        trained_betas=schedule.betas.cpu().numpy(),
        prediction_type="epsilon",
        algorithm_type=algorithm,
        solver_order=2,
        lambda_min_clipped=-5.1,
        timestep_spacing="trailing",
        lower_order_final=True)
    solver.set_timesteps(num_steps, device=device)
    ac = schedule.alphas_cumprod.to(device)
    x = torch.randn(shape, device=device)
    for t in tqdm(solver.timesteps, desc="DPM-Solver", disable=not progress):
        tb = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
        eps = predict_noise(model, x, tb, static_cat, static_cont, static_bool, dyn, cond, keep, scale)
        if clip_range is not None:
            lo, hi = clip_range
            a = ac[int(t)]
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(lo.to(device), hi.to(device))
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
        x = solver.step(eps, t, x).prev_sample
    return x.cpu()

@torch.inference_mode()
def sample1d(model, sequence_length, batch_size, channels, schedule, static_cat,
             static_cont, static_bool, dyn=None, clip_range=None, return_trajectory=False,
             cond=None, keep=None, scale=1.0, sampler="ddpm", num_steps=50):
    if cond is not None and keep is not None:
        keep =cond.keep_from(keep, static_cat)
    shape = (batch_size, channels, sequence_length)
    if sampler == "dpm":
        return sample_dpm(model, shape, schedule, static_cat, static_cont, static_bool, dyn,
                          num_steps, clip_range, cond, keep, scale, progress=False)
    if sampler != "ddpm":
        raise ValueError(f"unknown sampler {sampler}")
    return p_sample_loop(
        model,
        shape=shape,
        schedule=schedule,
        static_cat=static_cat,
        static_cont=static_cont,
        static_bool=static_bool,
        dyn= dyn,
        clip_range =clip_range,
        return_trajectory=return_trajectory,
        cond=cond,
        keep=keep,
        scale=scale,
    )

@torch.inference_mode()
def sample_year(model, schedule, dyn_days, static_cat, static_cont, static_bool, context_steps, n_tgt, length,
                reverse=True, clip_range=None, return_cond=True, return_ctx=False, init_ctx=None ,**sample_kw):
    device = next(model.parameters()).device
    static_cat = static_cat.to(device)
    static_cont = static_cont.to(device)
    static_bool= static_bool.to(device)

    prev = None if init_ctx is None else init_ctx.to(device)
    out = []
    conds = []
    ctxs = []

    for dyn in tqdm(dyn_days, desc="days"):
        b = dyn.shape[0]
        dyn = dyn.to(device)
        conds.append(dyn.cpu())
        if context_steps > 0:
            ctx = torch.zeros(b, n_tgt + 1, length, device=device)
            if prev is not None:
                tail = prev[:, :, -context_steps:]
                if reverse:
                    tail = tail.flip(-1)
                ctx[:, :n_tgt, :context_steps] = tail.to(device)
                ctx[:, n_tgt, :context_steps] = 1.0
            ctxs.append(ctx.cpu())
            dyn = torch.cat([dyn, ctx], dim=1)
        prev = sample1d(model, length, b, n_tgt, schedule, static_cat, static_cont, static_bool,
                        dyn=dyn, clip_range=clip_range, **sample_kw)
        out.append(prev)
    y = torch.cat(out, dim=-1)
    if not return_cond:
        return y
    res = [y, torch.cat(conds, dim=-1)]
    if return_ctx and context_steps > 0:
        res.append(torch.cat(ctxs, dim=-1))
    return tuple(res)