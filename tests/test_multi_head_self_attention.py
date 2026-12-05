import torch
from models.transformer import MultiHeadSelfAttention

def test_output_shapes():
    x = torch.randn(2, 10, 128)

    mha = MultiHeadSelfAttention()
    output = mha(x)

    assert output.shape == (2, 10, 128)

def test_causal_masking():
    mha = MultiHeadSelfAttention()
    mha.eval() 

    x1 = torch.randn(2, 10, 128)
    x2 = x1.clone()
    x2[:, -1, :] = torch.randn(2, 128)

    out1 = mha(x1)
    out2 = mha(x2)

    # Earlier tokens should not depend on the last token
    assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-6)
    assert not torch.allclose(out1[:, -1, :], out2[:, -1, :])

def test_numerical_stability():
    x = torch.randn(2, 10, 128) * 10

    mha = MultiHeadSelfAttention()
    output = mha(x)

    assert torch.isfinite(output).all()

def test_gradient_propagation():
    x = torch.randn(2, 10, 128, requires_grad=True)
    
    mha = MultiHeadSelfAttention()
    optimizer = torch.optim.AdamW(mha.parameters(), lr=1e-3, weight_decay=0.0)
    old_params = []

    for param in mha.parameters():
        old_params.append(param.detach().clone())

    output = mha(x)
    loss = output.square().mean()
    loss.backward()
    optimizer.step()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for i, param in enumerate(mha.parameters()):
        # Check if gradients are finite
        assert torch.isfinite(param.grad).all()

        # Check if parameters change
        assert not torch.equal(param, old_params[i])
