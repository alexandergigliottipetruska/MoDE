"""Inference wrapper combining observation encoding and EDM action sampling."""
import torch.nn as nn
import torch
from models.transformer import ActionTransformer
from diffusion.sampler import reverse_diffusion_sampling
from models.observation_encoder import ObservationEncoder

class policy(nn.Module):
    """End-to-end MoDE diffusion policy for single-batch action chunk inference.

    The policy must be in evaluation mode (`model.eval()`) during inference
    to disable stochastic expert routing, language dropout, and image augmentation.
    
    Args:
        horizon (int): action-chunking horizon.
        action_dims (int): number of action dimensions.

    Note: The underlying ActionTransformer is initialized with a fixed action horizon of 10 and an action dimension of 7. 
    Changing the policy wrapper's parameters alone does not modify these dimensions.
    """
    def __init__(self, horizon=10, action_dims=7):
        super().__init__()
        self.obs_encoder = ObservationEncoder()
        self.diffusion_transformer = ActionTransformer()
        self.H = horizon
        self.D = action_dims
        self.B = 1

    def forward(self, rgb_static, rgb_gripper, language_instruction):
        """Encode multimodal observations and sample a denoised action chunk.

        Args:
            rgb_static (torch.Tensor): RGB static image in [0, 255] of shape (1, 3, 200, 200)
            rgb_gripper (torch.Tensor): RGB gripper image in [0, 255] of shape (1, 3, 84, 84)
            language_instruction (list[str]): Single-element list containing the language instruction.
        Returns:
            torch.Tensor: clean denoised action chunk (1, H, D)
        """
        s, g, l = self.obs_encoder(rgb_static, rgb_gripper, language_instruction)
        clean_action_chunk = reverse_diffusion_sampling(self.diffusion_transformer, self.B, s, g, l, H=self.H, D=self.D, sampling_steps=10)

        assert clean_action_chunk.shape == (self.B, self.H, self.D)

        return clean_action_chunk

