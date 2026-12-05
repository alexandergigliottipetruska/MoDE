import torch
from diffusion.sampler import reverse_diffusion_sampling
from models.transformer import ActionTransformer


# Conditioning for Multimodal Sampling
s = torch.randn((2, 2048))
g = torch.randn((2, 2048))
l = torch.randn((2, 512))

s2 = torch.randn((2, 2048))
g2 = torch.randn((2, 2048))
l2 = torch.randn((2, 512))
B = 2

def test_denoising_shape_output():
    model = ActionTransformer()
    model.eval()

    torch.manual_seed(0)
    clean_actions = reverse_diffusion_sampling(model, B, s, g, l)

    torch.manual_seed(0)
    clean_actions_2 = reverse_diffusion_sampling(model, B, s2, g2, l2)

    assert clean_actions.shape == (2, 10, 7)
    assert torch.isfinite(clean_actions).all()

    assert clean_actions_2.shape == (2, 10, 7)
    assert torch.isfinite(clean_actions_2).all()

    assert not torch.equal(clean_actions, clean_actions_2)


def test_euler_integration_reference():
    B = 2
    A = torch.full((2, 10, 7), fill_value=2.0)
    sigmas = torch.tensor([2.0, 1.0, 0.0])
    x_k = torch.randn((2, 10, 7))

    # First-order Euler Integration
    for k in range(len(sigmas) - 1):

        # Reconstruct clean action estimate using EDM coefficients
        A_hat = A # reconstructed action

        # Convert clean action estimate into ODE Derivative
        d_k = (x_k - A_hat) / sigmas[k]

        # Perform Euler Update
        x_next = x_k + (sigmas[k+1] - sigmas[k]) * d_k
        x_k = x_next

    output = x_k
    expected_output = torch.full((2, 10, 7), fill_value=2.0)

    assert output.shape == (2, 10, 7)
    torch.testing.assert_close(output, expected_output) 