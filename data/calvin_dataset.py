"""PyTorch Dataset for loading language-annotated CALVIN trajectories and action chunks."""

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

dataset_dir = Path(os.environ.get("CALVIN_DATASET_ROOT", "./calvin_data/training"))


class CALVINDataset(Dataset):
    """Dataset of language-conditioned RGB observations and relative action chunks from CALVIN.

    Expects root_dir to contain lang_annotations/auto_lang_ann.npy and
    per-frame episode_XXXXXXX.npz files.

    Args:
        root_dir (str or Path): Directory containing the CALVIN split data.
        horizon (int): Number of consecutive relative actions per chunk (H).
        transform (callable, optional): Reserved for optional transforms; currently unused.
    """

    def __init__(self, root_dir, horizon=10, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.horizon = horizon

        # Maps each language instruction to its inclusive [start_frame, end_frame] range
        file_path = self.root_dir / "lang_annotations/auto_lang_ann.npy"
        lang_ann = np.load(file_path, allow_pickle=True).item()

        self.language_instructions = lang_ann["language"]["ann"]
        instruction_index = list(range(0, len(self.language_instructions)))
        self.frame_annotations = lang_ann["info"]["indx"]

        # Valid (frame_number, instruction_idx) pairs where a full action chunk stays within the segment
        self.valid_frame_annotations = []

        for i in range(len(instruction_index)):
            start_frame = self.frame_annotations[i][0]
            end_frame = self.frame_annotations[i][-1]
            for j in range(start_frame, end_frame + 1):
                # Require (horizon - 1) future frames so the action chunk stays within the instruction segment
                if j <= end_frame - (self.horizon - 1):
                    self.valid_frame_annotations.append((j, i))

    def __len__(self):
        return len(self.valid_frame_annotations)

    def __getitem__(self, idx):
        """Load the observations, language instruction, and relative action chunk for a valid frame.

        Args:
            idx (int): Index into valid_frame_annotations.

        Returns:
            torch.Tensor: Relative action chunk of shape (H, 7), float32.
            torch.Tensor: Proprioceptive robot state of shape (15,), float32.
            torch.Tensor: Static camera RGB image of shape (3, 200, 200) in [0, 255].
            torch.Tensor: Gripper camera RGB image of shape (3, 84, 84) in [0, 255].
            str: Language instruction for the episode segment.
        """
        frame, annotation_idx = self.valid_frame_annotations[idx]
        current_instruction_frame_range = self.frame_annotations[annotation_idx]
        start_frame = current_instruction_frame_range[0]
        end_frame = current_instruction_frame_range[-1]

        # Store initial frame of the action window
        t = frame
        assert start_frame <= t

        frame_path = self.root_dir / f"episode_{frame:07d}.npz"
        with np.load(frame_path, allow_pickle=True) as data:
            robot_obs = data["robot_obs"]
            rgb_static = data["rgb_static"]
            rgb_gripper = data["rgb_gripper"]
            language_instruction = self.language_instructions[annotation_idx]

        # Convert images from (H, W, C) to (C, H, W)
        rgb_static = torch.from_numpy(np.transpose(rgb_static, (2, 0, 1)))
        rgb_gripper = torch.from_numpy(np.transpose(rgb_gripper, (2, 0, 1)))
        robot_obs = torch.from_numpy(robot_obs).to(torch.float32)

        action_chunk = []
        assert t + (self.horizon - 1) <= end_frame
        for _ in range(self.horizon):
            with np.load(self.root_dir / f"episode_{frame:07d}.npz", allow_pickle=True) as data:
                rel_actions = torch.from_numpy(data["rel_actions"]).to(torch.float32)
                action_chunk.append(rel_actions)

            frame += 1

        action_chunk = torch.stack(action_chunk, dim=0)

        return action_chunk, robot_obs, rgb_static, rgb_gripper, language_instruction


if __name__ == "__main__":
    B = 1
    calvin = CALVINDataset(dataset_dir)
    calvin_dataloader = DataLoader(calvin, batch_size=B)

    batch_action_chunk, batch_robot_obs, batch_rgb_static, batch_rgb_gripper, batch_instructions = next(iter(calvin_dataloader))
    assert batch_action_chunk.shape == (B, calvin.horizon, 7)
    assert batch_robot_obs.shape == (B, 15)
    assert batch_rgb_static.shape == (B, 3, 200, 200)
    assert batch_rgb_gripper.shape == (B, 3, 84, 84)
    assert len(batch_instructions) == B