import torch


def jitter(x, sigma):
    """Add independent Gaussian noise to every sample and channel."""
    return torch.randn_like(x).mul_(sigma).add_(x)


def scale(x, sigma):
    """Independently scale the channels of each batch item, in place."""
    factors = x.new_empty((x.shape[0], x.shape[-1])).normal_(1.0, sigma)
    return x.mul_(factors.reshape((x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],)))


def channel_swap(x):
    """Independently permute the channels of each batch item."""
    permutations = torch.rand((x.shape[0], x.shape[-1]), device=x.device).argsort(dim=-1)
    index_shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],)
    return torch.gather(x, -1, permutations.reshape(index_shape).expand_as(x))


def rotate(x):
    """Apply an independent uniform 3D rotation to each batch item, shaped [B, ..., 3]."""
    # Uniform rotations from normalised Gaussian quaternions.
    quaternion = torch.nn.functional.normalize(torch.randn((x.shape[0], 4), device=x.device), dim=-1)
    qw, qx, qy, qz = quaternion.unbind(dim=-1)
    matrix = torch.stack(
        (
            1 - 2 * (qy.square() + qz.square()),
            2 * (qx * qy - qz * qw),
            2 * (qx * qz + qy * qw),
            2 * (qx * qy + qz * qw),
            1 - 2 * (qx.square() + qz.square()),
            2 * (qy * qz - qx * qw),
            2 * (qx * qz - qy * qw),
            2 * (qy * qz + qx * qw),
            1 - 2 * (qx.square() + qy.square()),
        ),
        dim=-1,
    ).reshape(x.shape[0], 3, 3)
    vectors = x.reshape(x.shape[0], -1, 3)
    # Broadcast each item's rotation across all of its XYZ vectors.
    rotated = vectors[..., :1] * matrix[:, None, 0, :]
    rotated.addcmul_(vectors[..., 1:2], matrix[:, None, 1, :])
    rotated.addcmul_(vectors[..., 2:3], matrix[:, None, 2, :])
    return rotated.reshape(x.shape)


def augment(x, cfg):
    """Apply enabled scale, channel swap, rotation and jitter, in that order.

    Scale, swaps and rotations are drawn per day; jitter is drawn per input value.
    """
    if cfg.scale:
        x = scale(x, cfg.scale_std)
    if cfg.channel_swap:
        x = channel_swap(x)
    if cfg.rotation:
        x = rotate(x)
    if cfg.jitter:
        x = jitter(x, cfg.jitter_std)
    return x
