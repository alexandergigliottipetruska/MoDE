"""Exponential Moving Average (EMA) wrapper for model weights during evaluation."""
import torch
import copy

class ModelEMA:
    """Maintain an exponential moving average of model parameters and floating-point buffers for evaluation.

    Args:
        model (nn.Module): Source model whose parameters will be tracked.
        device (torch.device): Device to store the EMA model on.
    """
    def __init__(self, model, device):
        self.ema_model = copy.deepcopy(model).to(device)
        self.ema_model.requires_grad_(False)
        self.device = device

    def get_decay(self, t):
        """Compute EMA decay factor beta for step t using a power-law schedule."""
        beta = torch.tensor(1 - max(1, t) ** (-2/3))
        beta = torch.clamp(beta, min=0, max=0.9999)
        return beta

    @torch.no_grad()
    def update(self, model, t):
        """Update EMA weights from the training model at step t."""
        
        beta = self.get_decay(t).to(device=self.device)
        model_state = model.state_dict()
        ema_state = self.ema_model.state_dict()

        for name, params in model_state.items():
            ema_params = ema_state[name]

            if torch.is_floating_point(ema_params):
                updated_ema_params = (1 - beta) * params + beta * ema_params
                ema_params.copy_(updated_ema_params)

            else:
                ema_params.copy_(params)
            

