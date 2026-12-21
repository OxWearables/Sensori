import math
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf


class Conv1DEncoder(nn.Module):
    """wav2vec 2.0 feature encoder for channel-last windows: Conv1d -> norm -> GELU blocks.

    Only the first block is normalised, by a GroupNorm with one group per channel.
    """

    def __init__(
        self,
        in_channels: int,
        conv_layer_config: Sequence[Sequence[int]],
        conv_bias: bool,
    ):
        super().__init__()
        # Disable cuDNN TF32 globally to protect the first block's FP32 computation.
        torch.backends.cudnn.allow_tf32 = False
        self.conv_layers = nn.ModuleList()
        channels = in_channels
        for index, (out_channels, kernel_size, stride) in enumerate(conv_layer_config):
            conv = nn.Conv1d(
                in_channels=channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                bias=conv_bias,
            )
            nn.init.kaiming_normal_(conv.weight)

            if index == 0:
                norm = nn.GroupNorm(
                    num_groups=out_channels,
                    num_channels=out_channels,
                    affine=True,
                )
            else:
                norm = nn.Identity()

            self.conv_layers.append(nn.ModuleDict({'norm': norm, 'conv': conv}))
            channels = out_channels

    @staticmethod
    def _forward_block(x, layer):
        x = layer['conv'](x)
        x = layer['norm'](x)
        return F.gelu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f'Expected a 3D input (batch, time, channel), found {list(x.shape)}.')

        x = x.transpose(1, 2)  # B x C x T
        # Keep the first block in FP32 to reduce rounding of small motion around the gravity offset.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = self._forward_block(x.float(), self.conv_layers[0])
        for layer in self.conv_layers[1:]:
            x = self._forward_block(x, layer)

        return x.transpose(1, 2)  # B x T x C


class GradMultiply(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by scale in the backward pass (as in wav2vec 2.0)."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class TransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dropout = nn.Dropout(cfg.dropout)

        # Fixed sinusoidal position table as in Vaswani et al.
        max_len = 2000
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, cfg.encoder_dim, 2) * (-math.log(10000.0) / cfg.encoder_dim))
        positional_encoding = torch.zeros(max_len, 1, cfg.encoder_dim)
        positional_encoding[:, 0, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('positional_encoding', positional_encoding)

        self.layers = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    d_model=cfg.encoder_dim,
                    nhead=cfg.encoder_attention_heads,
                    dim_feedforward=cfg.encoder_ffn_dim,
                    dropout=cfg.dropout,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.encoder_layers)
            )
        )

        # Pre-norm layers leave their output unnormalised, so the stack ends with a LayerNorm.
        self.layer_norm = nn.LayerNorm(cfg.encoder_dim)

    def forward(self, x):
        positions = self.positional_encoding[: x.size(1)].transpose(0, 1).to(dtype=x.dtype)
        x = self.dropout(x + positions)
        return self.layer_norm(self.layers(x))


def compute_mask_indices(
    shape: tuple[int, int],
    mask_prob: float,
    mask_length: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Sample fixed-length spans that may overlap and return sorted token indices.

    Span starts are unique. Randomly trim individual tokens to the smallest masked count in the batch,
    so every row has the same count; this can shorten or split spans.
    """
    batch_size, token_count = shape
    if mask_length > token_count:
        raise ValueError(f'mask_length={mask_length} exceeds the token count {token_count}.')

    num_starts = token_count - mask_length + 1
    num_spans = min(
        num_starts,
        max(1, math.floor(mask_prob * token_count / mask_length + 0.5)),
    )
    start_indices = torch.rand((batch_size, num_starts), device=device).topk(num_spans, dim=1, sorted=False).indices

    span_indices = start_indices.unsqueeze(-1) + torch.arange(mask_length, device=device)
    mask = torch.zeros((batch_size, token_count), dtype=torch.bool, device=device)
    mask.scatter_(1, span_indices.flatten(1), True)

    # Overlaps give rows different counts; trim them for the dense loss.
    target_count = int(mask.sum(dim=1).amin().item())
    keep_order = (
        torch.rand((batch_size, token_count), device=device)
        .masked_fill(~mask, -torch.inf)
        .topk(min(token_count, num_spans * mask_length), dim=1)
        .indices
    )
    return keep_order[:, :target_count].sort(dim=1).values


class Sensori(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.minutes_per_token = int(cfg.minutes_per_token)
        # Scales only the gradients that reach the CNN (its convolutions and first-block GroupNorm).
        self.feature_grad_mult = float(cfg.get('feature_grad_mult', 1.0))
        if self.minutes_per_token < 1:
            raise ValueError(f'minutes_per_token must be positive, got {self.minutes_per_token}')

        encoder_dim = cfg.encoder_dim
        conv_dim = cfg.conv_layer_config[-1][0]
        self.minute_norm = nn.LayerNorm(conv_dim)  # each minute's CNN features, before pooling into tokens

        self.feat_encoder = Conv1DEncoder(
            in_channels=3,
            conv_layer_config=cfg.conv_layer_config,
            conv_bias=cfg.conv_bias,
        )

        self.token_projection = nn.Linear(conv_dim, encoder_dim)
        # Drawn from the CPU generator, also under Lightning's CUDA initialisation, as for the released model.
        self.mask_embedding = nn.Parameter(torch.FloatTensor(encoder_dim).uniform_())
        self.encoder = TransformerEncoder(cfg)

        self.masked_projection = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim), nn.ReLU(), nn.Linear(encoder_dim, encoder_dim)
        )
        self.contrastive_projection = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim), nn.ReLU(), nn.Linear(encoder_dim, encoder_dim)
        )
        self.local_projection = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim), nn.ReLU(), nn.Linear(encoder_dim, encoder_dim)
        )

    def forward(self, x, output='pretraining'):
        """Run days of shape (days, minutes, 600, 3).

        output='pretraining': (encoded masked sequence, unmasked tokens, masked token indices).
            SensoriModule applies the loss heads; inputs may already be augmented.
        output='embedding': mean encoder features (days, encoder_dim), without masking.
        output='1min': per-minute CNN features after minute_norm, as the tokens are built from them
            (days * minutes, conv_steps, conv_dim); the LayerNorm fixes their scale, which the raw CNN output lacks.
        output='pre_token': the Transformer input, one token per minutes_per_token minutes (days, tokens, encoder_dim).
        output='post_token': the Transformer output of each token, without masking (days, tokens, encoder_dim);
            'embedding' is its mean over tokens.
        """
        if output not in {'pretraining', 'embedding', '1min', 'pre_token', 'post_token'}:
            raise ValueError(f'Unsupported output={output!r}.')

        B, T, W, C = x.shape  # days, minutes, samples per minute (600), axes
        features = self.feat_encoder(x.reshape(B * T, W, C))
        if self.feature_grad_mult != 1.0:
            features = GradMultiply.apply(features, self.feature_grad_mult)

        if output == '1min':
            return self.minute_norm(features)
        if features.size(1) != 1:
            raise ValueError(
                f'The convolutional encoder must return one vector per input window, got {features.size(1)}.'
            )

        features = features.squeeze(1).reshape(B, -1, self.minutes_per_token, features.size(-1))
        tokens = self.token_projection(self.minute_norm(features).mean(dim=2))

        if output == 'pre_token':
            return tokens
        if output in ('post_token', 'embedding'):
            encoded = self.encoder(tokens)
            return encoded if output == 'post_token' else encoded.mean(dim=1)

        masked_token_indices = compute_mask_indices(
            tokens.shape[:2],
            self.cfg.mask_prob,
            self.cfg.mask_length,
            device=tokens.device,
        )
        mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        mask.scatter_(1, masked_token_indices, True)
        encoded = self.encoder(torch.where(mask.unsqueeze(-1), self.mask_embedding, tokens))
        return encoded, tokens, masked_token_indices


def load_sensori(checkpoint_path=None, device='cpu', *, cache_dir=None):
    """Load a checkpoint, which carries its configuration, for inference.

    With checkpoint_path=None, download sensori_pretrained.pt to cache_dir (the Hugging Face cache by default).
    Downloads are reused; set HF_HUB_OFFLINE=1 to skip the version check on machines without internet.
    """
    if checkpoint_path is None:
        checkpoint_path = hf_hub_download(
            repo_id='light156/Sensori', filename='sensori_pretrained.pt', cache_dir=cache_dir,
        )

    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location='cpu', weights_only=True)
    model = Sensori(OmegaConf.create(checkpoint['config']))

    # Lightning checkpoints prefix the weights with 'model.'.
    model.load_state_dict({name.removeprefix('model.'): tensor for name, tensor in checkpoint['state_dict'].items()})
    return model.to(device).eval()
