import torch
from models.transformer import (
    ActionTransformer,
    RMSNorm,
    SwiGLU,
    ExpertMLP,
    NoiseRouter,
    SparseExpertLayer,
    Transformer,
    load_balancing_loss,
)
from models.policy import policy

def test_freeze_routers():
    model = ActionTransformer(hidden_dim=32, num_heads=4, num_blocks=2)

    model.freeze_routers()

    for block in model.Transformer.TransformerBlocks:
        assert all(
            not p.requires_grad
            for p in block.noise_router.parameters()
        )

        assert all(
            p.requires_grad
            for p in block.experts.parameters()
        )

def test_frozen_routers_still_sample():
    torch.manual_seed(42)

    model = ActionTransformer(hidden_dim=32, num_heads=4, num_blocks=2)
    model.freeze_routers()
    model.train()

    block = model.Transformer.TransformerBlocks[0]
    router = block.noise_router

    tokens = torch.randn(4, 14, 32)
    noise_embed = torch.randn(4, 1, 32)

    assert router.training

    selections = []
    for _ in range(10):
        _, indices, _, _ = router(tokens, noise_embed)
        selections.append(indices)

    assert any(
        not torch.equal(selections[0], s)
        for s in selections[1:]
    )


def test_lb_aggregation():
    model = Transformer(
        hidden_dim=32, num_heads=4, num_blocks=2
    )
    model.train()

    x = torch.randn(2, 14, 32)
    noise = torch.randn(2, 1, 32, requires_grad=True)

    block_losses = []

    hooks = [
        block.register_forward_hook(
            lambda module, inputs, output: block_losses.append(output[1])
        )
        for block in model.TransformerBlocks
    ]

    try:
        for _ in range(2):
            block_losses.clear()

            output, lb_loss = model(x, noise)

            assert output.shape == (2, 14, 32)
            assert len(block_losses) == 2
            assert torch.allclose(
                lb_loss, torch.stack(block_losses).mean()
            )
            assert lb_loss.requires_grad

        lb_loss.backward()
        assert noise.grad is not None
        assert torch.isfinite(noise.grad).all()

    finally:
        for hook in hooks:
            hook.remove()


def test_action_transformer_inference_interface():
    model = ActionTransformer(
        hidden_dim=32,
        num_heads=4,
        num_blocks=2
    )
    model.eval()

    x = torch.randn(1, 10, 7)
    sigma = torch.ones(1)
    s = torch.randn(1, 2048)
    g = torch.randn(1, 2048)
    l = torch.randn(1, 512)

    with torch.no_grad():
        actions = model(x, sigma, s, g, l)

    assert isinstance(actions, torch.Tensor)
    assert actions.shape == (1, 10, 7)
    assert torch.isfinite(actions).all()


def test_load_balancing_loss():
    mask = torch.tensor([[
        [1., 1., 0., 0.],
        [0., 0., 1., 1.]
    ]])

    weights = torch.tensor([[
        [0.5, 0.5, 0., 0.],
        [0., 0., 0.5, 0.5]
    ]])

    loss = load_balancing_loss(mask, weights)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert torch.allclose(loss, torch.tensor(2.0), atol=1e-6)


def test_load_balancing_gradients():
    mask = torch.tensor([[
        [1., 1., 0., 0.],
        [1., 0., 1., 0.]
    ]])

    weights = torch.tensor([[
        [0.75, 0.25, 0., 0.],
        [0.30, 0., 0.70, 0.]
    ]], requires_grad=True)

    loss = load_balancing_loss(mask, weights)

    assert torch.allclose(loss, torch.tensor(3.05), atol=1e-6)

    loss.backward()

    assert weights.grad is not None
    assert torch.isfinite(weights.grad).all()
    assert weights.grad.abs().sum() > 0


def test_rms_norm():
    rms_norm_qk = RMSNorm(dim=128)
    rms_norm_transformer = RMSNorm(dim=1024)

    # Transformer Normalization
    x_transformer = torch.randn(2, 14, 1024, dtype=torch.float32)
    x_grad = torch.randn(2, 14, 1024, dtype=torch.float32, requires_grad=True)


    # Q and K normalization
    x_q = torch.randn(2, 8, 14, 128, dtype=torch.float32)
    x_k = torch.randn(2, 8, 14, 128, dtype=torch.float32)

    # Zero input
    x_zero = torch.zeros(2, 14, 1024, dtype=torch.float32)

    # Test expected shapes
    output_q = rms_norm_qk(x_q)
    assert output_q.shape == (2, 8, 14, 128)
    output_k = rms_norm_qk(x_k)
    assert output_k.shape == (2, 8, 14, 128)
    output_transformer = rms_norm_transformer(x_transformer)
    assert output_transformer.shape == (2, 14, 1024)

    # Test finite gradients for input and learned param. 
    output_grad = rms_norm_transformer(x_grad)
    loss = output_grad.square().mean()
    loss.backward()

    assert torch.isfinite(x_grad.grad).all()

    for param in rms_norm_transformer.parameters():
        assert torch.isfinite(param.grad).all()

    # Test 0 inputs produce finite value
    output_zero = rms_norm_transformer(x_zero)
    assert torch.isfinite(output_zero).all()


def test_swiglu():
    # Apply swiglu
    swiglu = SwiGLU(in_dim=1024, out_dim=4096)
    x = torch.randn((2, 14, 1024))

    output = swiglu(x)

    assert output.shape == (2, 14, 4096)
    assert torch.isfinite(output).all()

    loss = output.square().mean()

    loss.backward()

    for param in swiglu.parameters():
        assert torch.isfinite(param.grad).all()

def test_experts():
    # Initialize experts
    expert = ExpertMLP(hidden_dim=1024, output_dim=4096)
    x = torch.randn((2, 14, 1024))

    output = expert(x)

    assert output.shape == (2, 14, 1024)
    assert torch.isfinite(output).all()

    loss = output.square().mean()

    loss.backward()

    for param in expert.parameters():
        assert torch.isfinite(param.grad).all()

def test_router():
    torch.manual_seed(42)
    router = NoiseRouter()
    router.eval()

    x = torch.randn(2, 14, 1024)
    noise = torch.randn(2, 1, 1024)

    with torch.no_grad():
        expert_probs, expert_indices, mask, weights = router(x, noise)

    assert mask.shape == (2, 14, 4)
    assert weights.shape == (2, 14, 4)
    assert torch.all(mask.sum(dim=-1) == 2)
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(2, 14),
        atol=1e-6
    )
    assert torch.all(weights[mask == 0] == 0)
    assert torch.isfinite(weights).all()

def test_sparse_expert_layer():
    router = NoiseRouter()
    sparse_layer = SparseExpertLayer()

    x = torch.randn(2, 14, 1024)
    noise_embed = torch.randn(2, 1, 1024)

    _, _, router_mask, router_weights = router(x, noise_embed)

    output = sparse_layer(x, router_weights, router_mask)

    assert output.shape == (2, 14, 1024)
    assert torch.isfinite(output).all()


def test_transformer_moe():
    transformer = Transformer(
        num_heads=8,
        hidden_dim=1024,
        num_blocks=12,
        causal=True,
        top_k=2,
        num_experts=4,
        dropout=0.1
    )

    x = torch.randn(2, 14, 1024)
    noise_embed = torch.randn(2, 1, 1024)

    output, lb_loss = transformer(x, noise_embed)

    assert output.shape == (2, 14, 1024)
    assert torch.isfinite(output).all()
    assert lb_loss.ndim == 0
    assert torch.isfinite(lb_loss)

def test_policy_reverse_diffusion_sampling():
    torch.manual_seed(42)

    model = policy(horizon=10, action_dims=7)
    model.eval()

    rgb_static = torch.randint(
        0, 256, (1, 3, 200, 200), dtype=torch.uint8
    )
    rgb_gripper = torch.randint(
        0, 256, (1, 3, 84, 84), dtype=torch.uint8
    )
    instruction = ["Open the drawer."]

    with torch.no_grad():
        actions = model(rgb_static, rgb_gripper, instruction)

    # Correct output dimensions
    assert actions.shape == (1, 10, 7)

    # No NaN or infinite values
    assert torch.isfinite(actions).all()

    # Output is not completely degenerate
    assert actions.abs().sum() > 0

def test_load_balancing_loss_dynamic_experts():
    # Balanced routing with E=8, top_k=1 should give loss = 1.0 
    mask = torch.eye(8).unsqueeze(0)
    weights = torch.eye(8).unsqueeze(0)

    loss = load_balancing_loss(mask, weights)

    assert loss.ndim == 0
    assert torch.allclose(loss, torch.tensor(1.0), atol=1e-6)


def test_router_dynamic_top_k():
    torch.manual_seed(0)
    for k in (1, 3):
        router = NoiseRouter(hidden_dim=32, num_experts=4, top_k=k)
        router.train()
        x = torch.randn(2, 6, 32)
        noise = torch.randn(2, 1, 32)

        _, indices, mask, weights = router(x, noise)

        assert indices.shape == (2, 6, k)
        assert torch.all(mask.sum(dim=-1) == k)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 6), atol=1e-6)
        assert torch.isfinite(weights).all()