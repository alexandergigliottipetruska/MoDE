from models.transformer import Transformer, ActionTransformer
import torch

B = 16
Fv = 2048
Fl = 512

def test_transformer_forward_backward():
    transformer = Transformer()

    x = torch.randn((2, 10, 128), requires_grad=True)
    noise_embed = torch.randn((2, 1, 128))

    # Check causal masking
    x_modified = x.clone()

    # Replace only the final token with random values
    x_modified[:, -1, :] = torch.randn_like(x_modified[:, -1, :])

    transformer.eval()
    output, _ = transformer(x, noise_embed)
    output_modified, _ = transformer(x_modified, noise_embed)

    assert output.shape == (2, 10, 128)
    assert output_modified.shape == (2, 10, 128)
    torch.testing.assert_close(output[:, :9, :], output_modified[:, :9, :])
    assert not torch.allclose(output[:, 9, :], output_modified[:, 9, :])

    loss = output.square().mean()
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for param in transformer.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

def test_action_transformer_forward_backward():
    action_transformer = ActionTransformer()
    x = torch.randn((B, 10, 7))
    s = torch.randn((B, Fv))
    g = torch.randn((B, Fv))
    l = torch.randn((B, Fl))

    noise = torch.rand(B) * 1.99 + 0.01

    # Check causal masking
    x_modified = x.clone()

    # Replace only the final token with random values
    x_modified[:, -1, :] = torch.randn_like(x_modified[:, -1, :])

    action_transformer.eval()
    output = action_transformer(x, noise, s, g, l)
    output_modified = action_transformer(x_modified, noise, s, g, l)

    assert output.shape == (16, 10, 7)
    assert output_modified.shape == (16, 10, 7)
    torch.testing.assert_close(output[:, :9, :], output_modified[:, :9, :])
    assert not torch.allclose(output[:, 9, :], output_modified[:, 9, :])

    loss = output.square().mean()
    loss.backward()

    assert action_transformer.action_head.weight.grad.abs().sum() > 0
    for param in action_transformer.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

def test_noise_conditioning():
    noise = torch.tensor([0.1, 10.0])

    model = ActionTransformer(hidden_dim=128, num_heads=4, num_blocks=1)
    noise_proj = model.noise_proj

    s = torch.log(noise) / 4
    s = s.unsqueeze(dim=-1)
    assert s.shape == (2, 1)

    noise_embed = noise_proj(s).unsqueeze(dim=1) # shape is [B, 1, 128]
    assert noise_embed.shape == (2, 1, 128)

    assert not torch.equal(noise_embed[0, :, :], noise_embed[1, :, :])

def test_action_transformer_conditioning():
    action_transformer = ActionTransformer()
    x = torch.randn((B, 10, 7))
    s1 = torch.randn((B, Fv))
    g1 = torch.randn((B, Fv))
    l1 = torch.randn((B, Fl))

    s2 = torch.randn((B, Fv))
    g2 = torch.randn((B, Fv))
    l2 = torch.randn((B, Fl))

    noise = torch.rand(B) * 1.99 + 0.01

    action_transformer.eval()
    output = action_transformer(x, noise, s1, g1, l1)
    output_modified = action_transformer(x, noise, s2, g2, l2)

    assert not torch.allclose(output, output_modified)