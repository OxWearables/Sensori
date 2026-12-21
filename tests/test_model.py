"""The Sensori model: per-minute CNN features, CNN-only gradient scaling, mask initialisation, first-block FP32."""

import copy
import math
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sensori.model import Conv1DEncoder, Sensori

CONV = [[8, 10, 5], [8, 3, 2], [8, 3, 2], [8, 3, 2], [8, 2, 2], [8, 3, 2], [8, 3, 2]]  # one vector per minute
TINY = dict(minutes_per_token=5, conv_layer_config=CONV, conv_bias=False, encoder_dim=16, encoder_attention_heads=2,
            encoder_ffn_dim=32, dropout=0.0, encoder_layers=1)
KERNELS_AND_STRIDES = [(kernel, stride) for _, kernel, stride in CONV]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')


def test_1min_features_are_minute_normed_cnn_output():
    torch.manual_seed(0)
    model = Sensori(OmegaConf.create(TINY)).eval()
    days = torch.randn(2, 10, 600, 3)

    with torch.inference_mode():
        features = model(days, output='1min')
        raw = model.feat_encoder(days.reshape(20, 600, 3))
        expected = model.minute_norm(raw)
        raw_var = raw.var(-1, unbiased=False)

    assert features.shape == (20, 1, 8)
    torch.testing.assert_close(features, expected)
    # With minute_norm's initial gain 1 and bias 0, every minute's vector has zero mean and variance
    # var / (var + eps): the raw CNN output's scale is gone.
    torch.testing.assert_close(features.mean(-1), torch.zeros(20, 1), atol=1e-5, rtol=0)
    torch.testing.assert_close(features.var(-1, unbiased=False), raw_var / (raw_var + model.minute_norm.eps))


def test_token_outputs_chain_into_the_embedding():
    torch.manual_seed(0)
    model = Sensori(OmegaConf.create(TINY)).eval()
    days = torch.randn(2, 10, 600, 3)

    with torch.inference_mode():
        pre, post = model(days, output='pre_token'), model(days, output='post_token')
        minutes = model(days, output='1min').reshape(2, 2, 5, 8)  # days, tokens, minutes per token, conv_dim

    assert pre.shape == post.shape == (2, 2, 16)
    torch.testing.assert_close(pre, model.token_projection(minutes.mean(dim=2)))
    torch.testing.assert_close(post, model.encoder(pre))
    torch.testing.assert_close(post.mean(dim=1), model(days, output='embedding'))


def outputs_and_grads(model, days):
    torch.manual_seed(1)  # the same masks for both models
    encoded, tokens, _ = model(days)
    heads = (model.masked_projection(encoded), model.contrastive_projection(encoded.mean(1)),
             model.local_projection(tokens))
    loss = encoded.pow(2).mean() + sum(head.pow(2).mean() for head in heads)
    loss.backward()
    return (encoded, tokens), {name: parameter.grad for name, parameter in model.named_parameters()}


def test_feature_grad_mult_scales_only_cnn_gradients():
    cfg = dict(TINY, mask_prob=0.5, mask_length=1)
    torch.manual_seed(0)
    plain = Sensori(OmegaConf.create(cfg))
    scaled = copy.deepcopy(plain)
    scaled.feature_grad_mult = 0.1
    assert Sensori(OmegaConf.create({**cfg, 'feature_grad_mult': 0.1})).feature_grad_mult == 0.1
    days = torch.randn(2, 20, 600, 3)

    plain_outputs, plain_grads = outputs_and_grads(plain, days)
    scaled_outputs, scaled_grads = outputs_and_grads(scaled, days)

    for plain_output, scaled_output in zip(plain_outputs, scaled_outputs):
        assert torch.equal(plain_output, scaled_output)  # forward pass untouched
    cnn = {name for name in plain_grads if name.startswith('feat_encoder.')}
    # Seven convolution weights (no bias) and the first block's GroupNorm weight and bias.
    assert sorted(cnn) == sorted([f'feat_encoder.conv_layers.{i}.conv.weight' for i in range(7)]
                                 + ['feat_encoder.conv_layers.0.norm.weight', 'feat_encoder.conv_layers.0.norm.bias'])
    for name, grad in plain_grads.items():
        if name in cnn:
            torch.testing.assert_close(scaled_grads[name], grad * 0.1)
        else:  # minute_norm, token_projection, mask_embedding, Transformer and loss heads
            assert torch.equal(scaled_grads[name], grad), name


@needs_cuda
def test_mask_initialization_uses_cpu_rng_inside_cuda_context():
    cfg = OmegaConf.create(dict(TINY, conv_layer_config=[[8, 3, 2]], dropout=0.1))
    with torch.random.fork_rng():
        torch.manual_seed(123)
        expected = torch.rand(16)
        expected_cpu_rng = torch.get_rng_state()
        torch.manual_seed(123)
        with torch.device('cuda'):
            model = Sensori(cfg)
        assert model.mask_embedding.device.type == 'cpu'
        assert torch.equal(model.mask_embedding, expected)
        assert torch.equal(torch.get_rng_state(), expected_cpu_rng)
        # Keep the registration order: existing optimizer state is indexed in this order.
        heads = [name for name, _ in model.named_children() if name.endswith('_projection')]
        assert heads == ['token_projection', 'masked_projection', 'contrastive_projection', 'local_projection']


def make_encoder(width=16):
    return Conv1DEncoder(
        in_channels=3,
        conv_layer_config=[(width, kernel, stride) for kernel, stride in KERNELS_AND_STRIDES],
        conv_bias=False,
    )


def quiet_windows(device='cpu'):
    """Eight one-minute windows: approximately 1 g gravity plus 0.5--10 mg motion."""
    time = torch.arange(600, device=device, dtype=torch.float32).reshape(1, 600, 1) / 10
    frequencies = torch.tensor([0.13, 0.37, 0.71], device=device).reshape(1, 1, 3)
    phases = torch.arange(8, device=device, dtype=torch.float32).reshape(8, 1, 1) * 0.31
    amplitudes = torch.tensor([0.0005, 0.001, 0.002, 0.005, 0.001, 0.002, 0.005, 0.01], device=device)
    gravity = torch.tensor([0.2, -0.3, math.sqrt(0.87)], device=device).reshape(1, 1, 3)
    motion = torch.sin(2 * math.pi * time * frequencies + phases)
    return gravity + amplitudes.reshape(8, 1, 1) * motion


def native_forward(model, inputs):
    """Apply the convolution/norm/GELU sequence under the caller's precision context."""
    values = inputs.transpose(1, 2)
    for layer in model.conv_layers:
        values = F.gelu(layer['norm'](layer['conv'](values)))
    return values.transpose(1, 2)


@contextmanager
def training_backend_precision():
    """Match the training entrypoint and restore process-wide settings afterward."""
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    previous_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('high')
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        torch.set_float32_matmul_precision(previous_matmul_precision)


def assert_finite_gradients(model, inputs):
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert model.conv_layers[0]['conv'].weight.grad.norm() > 0


def test_cpu_forward_is_the_plain_conv_norm_gelu_sequence_and_preserves_inputs():
    torch.manual_seed(77)
    model = make_encoder().eval()
    inputs = quiet_windows()
    original = inputs.clone()
    with torch.inference_mode():
        expected = native_forward(model, inputs)
        actual = model(inputs)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    assert torch.equal(inputs, original)
    assert actual.shape == (8, 1, 16)


@needs_cuda
def test_cuda_autocast_protects_first_block_and_preserves_inputs():
    with training_backend_precision():
        torch.manual_seed(77)
        model = make_encoder().cuda()
        inputs = quiet_windows('cuda').requires_grad_()
        original = inputs.detach().clone()
        observed = []
        hooks = [layer['conv'].register_forward_hook(lambda _module, _args, output: observed.append(output.dtype))
                 for layer in model.conv_layers]
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(inputs)
                loss = output.float().square().mean()
            loss.backward()
        finally:
            for hook in hooks:
                hook.remove()
        assert observed == [torch.float32] + [torch.bfloat16] * (len(KERNELS_AND_STRIDES) - 1)
        assert output.dtype == torch.bfloat16 and inputs.dtype == torch.float32
        assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
        assert torch.equal(inputs, original)
        assert_finite_gradients(model, inputs)


@needs_cuda
def test_full_width_cnn_preserves_quiet_signal_direction():
    with training_backend_precision(), torch.inference_mode():
        torch.manual_seed(77)
        model = make_encoder(width=512).cuda().eval()
        inputs = quiet_windows('cuda')
        reference = native_forward(model, inputs).flatten(1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ordinary_bf16 = native_forward(model, inputs)
            actual = model(inputs)
        assert actual.dtype == torch.bfloat16 and torch.isfinite(actual).all()
        ordinary_error = (1 - F.cosine_similarity(reference, ordinary_bf16.float().flatten(1))).median()
        protected_error = (1 - F.cosine_similarity(reference, actual.float().flatten(1))).median()
        assert protected_error < 1e-3
        assert protected_error < 0.1 * ordinary_error


@needs_cuda
def test_compiled_amp_forward_and_backward_match_eager():
    with training_backend_precision():
        torch.manual_seed(77)
        eager = make_encoder().cuda()
        compiled = copy.deepcopy(eager)
        compiled.compile(dynamic=False)
        # Compiler agreement on a varying signal; the full-width test checks fidelity to FP32 on quiet signals.
        inputs = quiet_windows('cuda')
        eager_input = (inputs + 0.05 * torch.randn_like(inputs)).requires_grad_()
        compiled_input = eager_input.detach().clone().requires_grad_()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            expected = eager(eager_input)
            actual = compiled(compiled_input)
            expected_loss = expected.float().square().mean()
            actual_loss = actual.float().square().mean()
        expected_loss.backward()
        actual_loss.backward()
        torch.testing.assert_close(actual.float(), expected.float(), atol=1e-3, rtol=0.02)
        assert_finite_gradients(compiled, compiled_input)
        gradient_cosine = F.cosine_similarity(eager.conv_layers[0]['conv'].weight.grad.flatten(),
                                              compiled.conv_layers[0]['conv'].weight.grad.flatten(), dim=0)
        assert gradient_cosine > 0.99
