"""EDM diffusion components and MoDE training objective.

Defines noise-level sampling, forward corruption, EDM preconditioning
coefficients, target construction, and the combined MSE + load-balancing loss.
"""
import torch
from math import sqrt
import torch.nn as nn
from math import log

def logistic_cdf(sigma, mu, s):
    """Compute the log-logistic CDF at a scalar noise level."""
    z = (log(sigma) - mu) / s
    return torch.sigmoid(torch.tensor(z))
 
def noise_sampler(B, device, min_noise=0.001, max_noise=80):
    """Sample noise levels from a truncated log-logistic distribution.
    
    Args:
        B (int): Batch size.
        device (torch.device): Target device for the sampled tensor.
        min_noise (float): Lower bound of the noise range.
        max_noise (float): Upper bound of the noise range.

    Returns:
        torch.Tensor: Sampled noise levels of shape (B,).
    """
    mu = log(0.5)
    s = 0.5

    u_min = logistic_cdf(min_noise, mu, s)
    u_max = logistic_cdf(max_noise, mu, s)

    r = torch.rand((B,)).to(device=device)

    # Enforce truncation without clipping via rescaling
    u = u_min + r * (u_max - u_min)

    # Apply inverse CDF
    sigma = torch.exp(mu + s * torch.log (u / (1 - u)))

    assert sigma.shape == (B,)

    return sigma

def add_noise(A, sigma):
    """Forward diffusion process. Add scaled Gaussian noise to clean action chunks to produce noisy action chunks. 

    Args:
        A (torch.Tensor): Clean action chunks, (B, H, D)
        sigma (torch.Tensor): Noise level for each action chunk (B,)
    Returns:
        torch.Tensor: Noisy action chunk (B, H, D)
    """
    B, H, D = A.shape[0], A.shape[1], A.shape[2]

    noise = torch.empty((B, H, D), device=A.device)
    noise.normal_(mean=0, std=1)

    sigma = sigma.reshape(B, 1, 1)

    # Forward corruption equation
    noisy_actions = A + sigma * noise

    return noisy_actions 

def get_scalings(sigma):
    """Return EDM preconditioning coefficients for input scaling and constructing training targets.

    sigma_data = 0.5 and coefficients are in order (c_skip, c_in, c_out).

    Args:
        sigma (torch.Tensor): noise level (B,)
    Returns:
        torch.Tensor: EDM skip coefficient (B,)
        torch.Tensor: EDM input coefficient (B,)
        torch.Tensor: EDM output coefficient (B,)
    """
    sigma_data = 0.5

    c_skip = (sigma_data**2) / (sigma ** 2 + sigma_data ** 2)
    c_out = (sigma * sigma_data) / torch.sqrt(sigma ** 2 + sigma_data ** 2)
    c_in = 1 / (torch.sqrt(sigma ** 2 + sigma_data ** 2))
    return c_skip, c_in, c_out

def edm_loss(model, A, s, g, l):
    """Compute the Mixture-of-Denoising Experts (MoDE) EDM training loss.

    Samples noise levels, corrupts clean action chunks, and applies EDM
    preconditioning before computing the MSE against the preconditioned target
    plus the weighted auxiliary load-balancing loss.

    Args:
        model (nn.Module): ActionTransformer policy network.
        A (torch.Tensor): Clean action chunks of shape (B, H, D).
        s (torch.Tensor): Static camera feature embeddings of shape (B, fv).
        g (torch.Tensor): Gripper camera feature embeddings of shape (B, fv).
        l (torch.Tensor): Language instruction embeddings of shape (B, fl).

    Returns:
        torch.Tensor: Scalar training loss (MSE + 0.01 * lb_loss).
    """
    B, _, _ = A.shape[0], A.shape[1], A.shape[2]

    sigma = noise_sampler(B, A.device)
    sigma = sigma.to(device=A.device)

    c_skip, c_in, c_out = get_scalings(sigma)

    noisy_actions = add_noise(A, sigma)

    x_in = c_in.reshape(B, 1, 1) * noisy_actions

    # Construct EDM training targets
    y_target = (A - c_skip.reshape(B, 1, 1) * noisy_actions) / c_out.reshape(B, 1, 1)

    output, lb_loss = model(x_in, sigma, s, g, l, return_aux_loss=True)

    MSE_loss = (output - y_target).square().mean()

    return MSE_loss + 0.01 * lb_loss