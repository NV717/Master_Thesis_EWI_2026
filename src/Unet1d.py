from __future__ import annotations
from torch import nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange, reduce
from src.DataSets import *
from src.Diffusion import exists,default, SinusoidalPositionEmbeddings, StaticConditionEmbedder

'''The general Layout was based on the DDPM Pytorch implementation from https://huggingface.co/blog/annotated-diffusion
and https://github.com/lucidrains/denoising-diffusion-pytorch. Some helper functions and the noise schedule were adopted as is while the Rest
was heavily modified for 1d timeseries use'''

#Unet building blocks

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

def Downsample1d(dim, dim_out=None):
    return nn.Conv1d(dim,default(dim_out, dim), kernel_size=4,stride=2,padding=1)

def Upsample1d(dim, dim_out=None):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),nn.Conv1d(dim,  default(dim_out, dim), kernel_size=3, padding=1))

class WeightStandardizedConv1d(nn.Conv1d):
    def forward(self,x):
        weight = self.weight
        eps = 1e-5 if self.weight.dtype == torch.float32 else 1e-3
        mean = reduce(weight, "o ... -> o 1 1 ", "mean")
        var = reduce(weight, "o ... -> o 1 1 ", partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv1d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

class Block1d(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv1d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        # Extract feature maps using learned convolutional filters
        x = self.proj(x)
        # Normalize the feature activations
        x = self.norm(x)
        # Adaptively modulate the normalized feature activations
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        # Apply a nonlinear activation function
        x = self.act(x)
        return x

class ResnetBlock1d(nn.Module):
    def __init__(self,dim,dim_out,*,time_emb_dim=None,groups=8):
        super().__init__()

        self.mlp = (
            nn.Sequential(nn.SiLU(),nn.Linear(time_emb_dim, dim_out * 2))
            if exists(time_emb_dim)
            else None
        )

        self.block1 = Block1d(dim,dim_out,groups=groups)

        self.block2 = Block1d(dim_out,dim_out,groups=groups)

        self.res_conv = (nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity())

    def forward(self, x, time_emb=None): #todo rename time_emd to something less contradictory

        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)

            time_emb = rearrange(time_emb,"b c -> b c 1")

            scale_shift = time_emb.chunk(2,dim=1)

        h = self.block1(x,scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)

class Attention1d(nn.Module):
    def __init__(self,dim,heads=4,dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim,hidden_dim * 3,1,bias=False)

        self.to_out = nn.Conv1d(hidden_dim,dim,1)

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3,dim=1)

        q, k, v = map(lambda t: rearrange(t,"b (h d) n -> b h d n",h=self.heads),qkv)

        q = q * self.scale

        sim = torch.einsum("b h d i, b h d j -> b h i j",q,k)

        sim = sim - sim.amax(dim=-1,keepdim=True).detach()

        attn = sim.softmax(dim=-1)

        out = torch.einsum("b h i j, b h d j -> b h i d",attn,v)

        out = rearrange(out,"b h n d -> b (h d) n")
        return self.to_out(out)

class LinearAttention1D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(nn.Conv1d(hidden_dim, dim, 1),
                                    nn.GroupNorm(1, dim))

    def forward(self, x):
        #b, c, n = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, "b (h c) n -> b h c n", h=self.heads), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)

        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c n -> b (h c) n", h=self.heads)
        return self.to_out(out)

class PreNorm1d(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x):
        return self.fn(self.norm(x))

def attention_ctrl_1d(type, dim):
    if type == "full":
        return Residual(PreNorm1d(dim, Attention1d(dim)))
    if type == "linear":
        return Residual(PreNorm1d(dim, LinearAttention1D(dim)))
    if type in ("none", None):
        return nn.Identity()
    raise ValueError("invalid attention type")

#Unet

class Unet1D(nn.Module):
    def __init__(
        self,
        dim=32,
        channels=1,
        dim_mults=(1, 2, 4),
        resnet_block_groups=8,
        cat_cardinalities=None,
        n_cont=0,
        n_bool=0,
        n_dyn_cond_cols = 0,
        steps_per_day = 1440,
        use_day_index = False,
        mid_attn="full",
        level_attn="none",

    ):
        super().__init__()

        self.channels = channels
        self.n_dyn_cond_cols = n_dyn_cond_cols
        self.steps_per_day = steps_per_day
        self.use_day_index = use_day_index
        extra = 1 if use_day_index else 0

        self.init_conv = nn.Conv1d(channels +2 + extra+ n_dyn_cond_cols, dim,kernel_size=3, padding=1) #+2 because extra sin/cos

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock1d,groups=resnet_block_groups) #partial constructor for resnet block

        time_dim = dim * 4 #design convention: widening of conditioning dims

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.cond_embedder = StaticConditionEmbedder(
        cat_cardinalities=cat_cardinalities,
        n_cont=n_cont,
        n_bool=n_bool,
        cond_dim=16, #todo make constructor argument
        out_dim=time_dim,
    )

        # down path
        self.downs = nn.ModuleList([])

        for dim_in, dim_out in in_out:
            self.downs.append(nn.ModuleList([block_klass(dim_in,dim_in,time_emb_dim=time_dim), Downsample1d(dim_in,dim_out)]))

        # Bottleneck
        mid_dim = dims[-1]

        self.mid_block1 = block_klass(mid_dim,mid_dim,time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm1d(mid_dim,Attention1d(mid_dim)))
        self.mid_block2 = block_klass(mid_dim,mid_dim,time_emb_dim=time_dim)


        # Up path
        self.ups = nn.ModuleList([])
        for dim_in, dim_out in reversed(in_out):

            self.ups.append(nn.ModuleList([Upsample1d(dim_out,dim_in),block_klass(dim_in * 2,dim_in,time_emb_dim=time_dim)])) #dim_in * 2 cause cat with skip cons

        # Attention
        n_levels = len(in_out)
        if isinstance(level_attn, str):
            level_attn = (level_attn,) * n_levels
        else:
            level_attn = tuple(level_attn)

        self.mid_attn = attention_ctrl_1d(mid_attn, mid_dim)
        self.down_attn = nn.ModuleList([attention_ctrl_1d(k, d_in) for k, (d_in, _) in zip(level_attn, in_out)])
        self.up_attn = nn.ModuleList([attention_ctrl_1d(k, d_in) for k, (d_in, _) in zip(reversed(level_attn), reversed(in_out))])

        # Final output
        self.final_block = block_klass(dim,dim,time_emb_dim=time_dim)
        self.final_conv = nn.Conv1d(dim,channels,kernel_size=1)

    def forward(self, x, time, static_cat, static_cont, static_bool, dyn=None):

        b, c, length = x.shape
        S = self.steps_per_day
        positions = torch.arange(length,device=x.device,dtype=x.dtype)

        time_sin = torch.sin(2 * math.pi * positions / S) #todo check for problem on different res
        time_cos = torch.cos(2 * math.pi * positions / S)
        #todo make it like the 2d version and maybe add a day index channel
        time_sin = time_sin[None, None, :].expand(b, 1, length)
        time_cos = time_cos[None, None, :].expand(b, 1, length)

        parts= [x]

        if self.use_day_index:
            n_days = max(length // S, 1)
            day = (positions // S) / max(n_days - 1, 1)
            parts.append(day[None, None, :].expand(b, 1, length))

        if self.n_dyn_cond_cols >0:
            parts.append(dyn)
        parts += [time_sin, time_cos]
        x = torch.cat(parts,dim=1)

        x = self.init_conv(x)

        t = self.time_mlp(time) + self.cond_embedder(static_cat, static_cont, static_bool)

        skips = []
        # DownPath
        for (block, downsample), attn in zip(self.downs, self.down_attn):

            x = block(x, t)
            x = attn(x)
            skips.append(x)
            x = downsample(x)

        # Bottleneck
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # Up path
        for (upsample, block), attn in zip(self.ups, self.up_attn):
            x = upsample(x)
            skip = skips.pop()

            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode="nearest")

            x = torch.cat((x, skip),dim=1)
            x = block(x, t)
            x = attn(x)

        # Final
        x = self.final_block(x, t)
        return self.final_conv(x)