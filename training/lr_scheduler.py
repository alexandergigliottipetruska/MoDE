"""Tri-stage learning rate scheduler (warmup, constant, cosine decay)."""
from math import cos, pi

class TriStageLRScheduler():
    """Three-stage learning rate scheduler for MoDE training.

    Schedule: linear warmup from 1e-5 to 1e-4 (steps 0-900), constant at 1e-4
    (steps 901-4500), cosine decay to 1e-10 (steps 4501-45000), then fixed at 1e-10.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer to schedule.
    """
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.t = 0
        self.linear_warmup_threshold = 900
        self.constant_threshold = 4500
        self.cosine_decay = 45000

        self.lr_min = 1e-10
        self.lr_max = 1e-4

    def step(self):
        """Update the optimizer learning rate and increment the step counter."""
        if self.t <= self.linear_warmup_threshold:
            learning_rate = 1e-5 + (self.t/ 900) * (1e-4 - 1e-5)
        if self.t > self.linear_warmup_threshold and self.t <= self.constant_threshold:
            learning_rate = 1e-4
        elif self.t > self.constant_threshold and self.t <= self.cosine_decay:
            learning_rate = self.lr_min + ((self.lr_max - self.lr_min) / 2) * (1 + cos(pi * ((self.t - self.constant_threshold) / (self.cosine_decay - self.constant_threshold))))
        elif self.t > self.cosine_decay:
            learning_rate = self.lr_min

        for i in range(len(self.optimizer.param_groups)):
            self.optimizer.param_groups[i]["lr"] = learning_rate

        self.t += 1

    def state_dict(self):
        return {"current_step": self.t}

    def load_state_dict(self, state_dict):
        self.t = state_dict["current_step"]


