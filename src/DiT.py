"""Based on the https://github.com/facebookresearch/dit, the originial DiT paper from Facebook
as well as this blogpost https://soveshmohapatra.com/projects/dit-live-code/ and
https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/attention.py"""
import math
import torch
from torch import nn
import torch.nn.functional as F

from src.Diffusion import SinusoidalPositionEmbeddings, StaticConditionEmbedder

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class Attention(nn.Module): #todo unify Attention and Attention1d
    def __init__(self, dim, num_heads, attn_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0 #dim should be divisible by num_heads
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape # B Batchsize, N number of tokens, C Channels
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v,dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,  dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, attn_drop=dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )


    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6) #todo check what elementwise affine means
        self.linear = nn.Linear(hidden_size, patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class PatchEmbed1D(nn.Module):
    """1D analogue of timm's PatchEmbed: non-overlapping patches -> tokens."""
    def __init__(self, input_channels, hidden_size, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv1d(input_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                      # x: (b, in_ch, L), L divisible by patch_size
        return self.proj(x).transpose(1, 2)    # (b, L/patch_size, hidden)

class DiT1d(nn.Module):
    def __init__(self,
                 channels=1,
                 steps_per_day=1440,
                 cat_cardinalities=None,
                 n_cont=0,
                 n_bool=0,
                 n_dyn_cond_cols=0,
                 use_day_index=False,
                 hidden_size=256,
                 depth=6,
                 num_heads=8,
                 patch_size=15,
                 mlp_ratio=4.0,
                 dropout=0.0,
                 cond_dim=16,  # todo make constructor argument
                 out_conv=True,
                 ):
        super().__init__()
        self.channels = channels
        self.steps_per_day = steps_per_day
        self.n_dyn_cond_cols = n_dyn_cond_cols
        self.use_day_index = use_day_index
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        extra = 1 if use_day_index else 0
        input_channels = channels + 2 + extra + n_dyn_cond_cols
        # toDo position embedding for timestep in every timeseries?
        self.x_embedder = PatchEmbed1D(input_channels, hidden_size, patch_size)
        self.time_embedder = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.cond_embedder = StaticConditionEmbedder(cat_cardinalities=cat_cardinalities, n_cont=n_cont,
                                                     n_bool=n_bool,cond_dim=cond_dim, out_dim=hidden_size)

        self.position_embedder = SinusoidalPositionEmbeddings(hidden_size)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, channels)

        self.out_conv = (nn.Conv1d(channels, channels, kernel_size=3, padding=1)
                         if out_conv else nn.Identity())

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                if module.weight.numel() > 0:
                    torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.time_embedder[1].weight, std=0.02)
        nn.init.normal_(self.time_embedder[3].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        if isinstance(self.out_conv, nn.Conv1d):
            nn.init.constant_(self.out_conv.weight, 0)
            nn.init.constant_(self.out_conv.bias, 0)

            with torch.no_grad():
                for i in range(self.channels):
                    self.out_conv.weight[i, i, 1] = 1.0

    def unpatchify(self, x, length):
        """
        x: (b, n_tokens, patch_size * C)
        returns: (b, C, length)
        """
        b, n, _ = x.shape
        p, c = self.patch_size, self.channels
        x = x.view(b, n, p, c)  # split each token into p steps × C channels
        x = x.permute(0, 3, 1, 2)  # (b, C, n, p)
        x = x.reshape(b, c, n * p)  # concatenate patches in time order
        return x[..., :length]  # remove right padding, if any

    def forward(self, x, time, static_cat, static_cont, static_bool, dyn=None):
        """
                Forward pass of DiT.
                x: (N, C, H, W) tensor of spatial inputs
                t: (N,) tensor of diffusion timesteps
                y: (N,) tensor of class labels
                """
        B, C, L = x.shape # Batch size, channels, sequence length

        positions = torch.arange(L, device=x.device, dtype=x.dtype)

        parts = [x]

        if self.use_day_index:
            n_days = max(L // self.steps_per_day, 1)
            # Days in the window (1 currently)
            day = (positions // self.steps_per_day) / max(n_days - 1, 1)
            parts.append(day[None, None, :].expand(B, 1, L))

        if self.n_dyn_cond_cols > 0:
            parts.append(dyn)

        parts += [torch.sin(2 * math.pi * positions / self.steps_per_day)[None, None, :].expand(B, 1, L),
                  torch.cos(2 * math.pi * positions / self.steps_per_day)[None, None, :].expand(B, 1, L)]

        h = torch.cat(parts, dim=1)
        pad = (-L) % self.patch_size
        if pad:
            h = F.pad(h, (0, pad), mode="replicate")

        h = self.x_embedder(h)
        h = h + self.position_embedder(torch.arange(h.shape[1], device=h.device))
        conditioning_vector = self.time_embedder(time) + self.cond_embedder(static_cat, static_cont, static_bool)

        for block in self.blocks:
            h = block(h, conditioning_vector)
        # unpatchification
        h = self.final_layer(h, conditioning_vector)
        h = self.unpatchify(h, L)
        return self.out_conv(h)
