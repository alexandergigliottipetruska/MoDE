import torch
from models.transformer import TransformerBlock

def test_transformer_block_forward_backward():
    torch.manual_seed(0)
    x = torch.randn(2, 10, 128, requires_grad=True)
    noise_embed = torch.randn(2, 1, 128, requires_grad=True)

    transformer = TransformerBlock()
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=1e-3, weight_decay=0.0)

    old_params = []
    for param in transformer.parameters():
        old_params.append(param.detach().clone())

    output, lb_loss = transformer(x, noise_embed)
    assert torch.isfinite(lb_loss)

    assert output.shape == (2, 10, 128)
    assert torch.isfinite(output).all()

    loss = output.square().mean()
    loss.backward()
    optimizer.step()

    for i, param in enumerate(transformer.parameters()):
        assert torch.isfinite(param.grad).all() # check if gradients are finite

        assert not torch.equal(param, old_params[i])

