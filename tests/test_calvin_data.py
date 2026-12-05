from data.calvin_dataset import CALVINDataset
from models.observation_encoder import ObservationEncoder
from models.transformer import ActionTransformer
from pathlib import Path
from torch.utils.data import DataLoader
import torch
from diffusion.edm import edm_loss
import os
import pytest


def test_calvin_data_pipeline():
    dataset_dir = Path(os.environ.get("CALVIN_DATASET_ROOT", "./calvin_data/training"))
    if not (dataset_dir / "lang_annotations/auto_lang_ann.npy").exists():
        pytest.skip(f"CALVIN dataset not found at {dataset_dir}")
        
    calvin = CALVINDataset(dataset_dir)
    B = 16
    calvin_dataloader = DataLoader(calvin, batch_size=B)
    model = ActionTransformer()
    observation_encoder = ObservationEncoder()

    batch_action_chunk, batch_robot_obs, batch_rgb_static, batch_rgb_gripper, batch_instructions = next(iter(calvin_dataloader))
    assert batch_action_chunk.shape == (B, 10, 7)
    assert batch_robot_obs.shape == (B, 15)
    assert batch_rgb_static.shape == (B, 3, 200, 200)
    assert batch_rgb_gripper.shape == (B, 3, 84, 84)
    assert len(batch_instructions) == B

    s, g, l = observation_encoder(batch_rgb_static, batch_rgb_gripper, batch_instructions)
    
    # check for correct shapes
    assert s.shape == (B, 2048)
    assert g.shape == (B, 2048)
    assert l.shape == (B, 512)
    # check for finite values
    assert torch.isfinite(s).all()
    assert torch.isfinite(g).all()
    assert torch.isfinite(l).all()


    # Calculate EDM Loss
    loss = edm_loss(model, batch_action_chunk, s, g, l)

    assert torch.isfinite(loss).all()

    loss.backward()

    assert model.action_head.weight.grad.abs().sum() > 0
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

