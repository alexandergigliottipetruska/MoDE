"""EDM reverse diffusion sampling for action chunk generation."""
import torch
import torch.nn as nn
from diffusion.edm import get_scalings

@torch.no_grad()
def reverse_diffusion_sampling(model, B, s, g, l, H=10, D=7, noise_min=0.001, noise_max=80.0, sampling_steps=10, sigmas=None):
    """Generate clean action chunks via first-order Euler integration of the EDM ODE.

    The model must be in evaluation mode to ensure deterministic expert selection and disable training-time dropout.

    Args:
        model (nn.Module): ActionTransformer denoising network.
        B (int): Batch size.
        s (torch.Tensor): Static camera features of shape (B, fv).
        g (torch.Tensor): Gripper camera features of shape (B, fv).
        l (torch.Tensor): Language instruction embeddings of shape (B, fl).
        H (int): Action chunk horizon.
        D (int): Action dimension.
        noise_min (float): Minimum noise level for the default schedule.
        noise_max (float): Maximum noise level (also scales the initial Gaussian sample).
        sampling_steps (int): Number of denoising steps when sigmas is None.
        sigmas (torch.Tensor, optional): Custom descending noise schedule of shape (N,).
            A final 0.0 step is appended automatically.

    Returns:
        torch.Tensor: Denoised action chunks of shape (B, H, D).
    """
    sigma_max = torch.tensor(noise_max)
    sigma_min = torch.tensor(noise_min)
    # Sample Gaussian Noise
    noise = torch.empty((B, H, D)).to(s.device)
    noise.normal_(mean=0.0, std=1.0)

    # Default exponential noise schedule from sigma_max down to sigma_min
    k = torch.arange(0, sampling_steps, 1).to(device=s.device)
    N = sampling_steps

    if sigmas is None:
        sigmas = (sigma_max * (sigma_min / sigma_max) ** (k / (N - 1))).to(device=s.device)
    else:
        sigmas = sigmas.to(device=s.device)

    x_k = sigma_max * noise

    # Append sigma = 0 for the final Euler step
    sigmas = torch.cat([sigmas, sigmas.new_zeros(1)], dim=-1)

    # First-order Euler Integration
    for k in range(len(sigmas) - 1):
        sigma_k = sigmas[k].expand(B)
        
        c_skip, c_in, c_out = get_scalings(sigma_k)
        c_skip = c_skip.reshape(B, 1, 1)
        c_in = c_in.reshape(B, 1, 1)
        c_out = c_out.reshape(B, 1, 1)

        F_theta =  model(c_in * x_k, sigma_k, s, g, l)

        # EDM denoised action estimate and probability flow ODE derivative
        A_hat = c_skip * x_k + c_out * F_theta 
        d_k = (x_k - A_hat) / sigmas[k]

        x_k = x_k + (sigmas[k+1] - sigmas[k]) * d_k

    output = x_k

    return output