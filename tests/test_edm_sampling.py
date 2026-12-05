from models.observation_encoder import ObservationEncoder
import torch
from diffusion.edm import add_noise, edm_loss, get_scalings, noise_sampler
from models.transformer import ActionTransformer


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def test_noise_sampling():
    B = 1000
    sigma = noise_sampler(B, device)
    # Get median
    median = torch.median(sigma).item()

    assert torch.isfinite(sigma).all()
    assert sigma.shape == (B,)
    assert sigma.max() <= 80
    assert sigma.min() >= 0.001

    assert abs(median - 0.5) < 0.1 # check median is around 0.5.

    # verify samples aren't all identical 
    assert sigma.min() < sigma.max()


def test_out_shape_forward_process():
    actions = torch.randn((2, 10, 7))
    sigma = torch.tensor([0.1, 10.0])

    noisy_actions = add_noise(actions, sigma)

    assert noisy_actions.shape == (2, 10, 7)

def test_scaling_coefficients():
    sigma = torch.full((2,), fill_value=0.5)
    c_skip, c_in, c_out = get_scalings(sigma)

    torch.testing.assert_close(c_skip, torch.full_like(c_skip, fill_value=0.5))
    torch.testing.assert_close(c_out, torch.full_like(c_out, fill_value=0.353553))
    torch.testing.assert_close(c_in, torch.full_like(c_in, fill_value=1.414214))

def test_training_target():
    # reference-value check for the EDM preconditioned target formula, uses get_scalings. 
    A = torch.zeros((2, 10, 7))
    sigma = torch.full((2,), fill_value=0.5)
    noise = torch.full((2, 10, 7), fill_value=1.0)

    
    noisy_actions = A + sigma.reshape(2, 1, 1) * noise
    c_skip, c_in, c_out = get_scalings(sigma)

    y_target = (A - c_skip.reshape(2, 1, 1) * noisy_actions) / c_out.reshape(2, 1, 1)

    torch.testing.assert_close(y_target, torch.full_like(y_target, fill_value=-0.707107))

def test_full_training_pipeline():
    torch.manual_seed(42)

    encoder = ObservationEncoder()
    model = ActionTransformer()

    encoder.train()
    model.train()

    B = 1

    rgb_static = torch.randint(
        0, 256, (B, 3, 200, 200), dtype=torch.uint8
    )
    rgb_gripper = torch.randint(
        0, 256, (B, 3, 84, 84), dtype=torch.uint8
    )
    instructions = ["Open the drawer."]
    actions = torch.randn(B, 10, 7)

    # Encode observations
    s, g, l = encoder(rgb_static, rgb_gripper, instructions)

    assert s.shape == (B, 2048)
    assert g.shape == (B, 2048)
    assert l.shape == (B, 512)

    # Compute training objective
    loss = edm_loss(model, actions, s, g, l)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    # Backpropagate through the entire pipeline
    loss.backward()

    # Check gradients in both vision encoders
    for vision in [
        encoder.vision_encoder_static_rgb,
        encoder.vision_encoder_gripper,
    ]:
        grad = vision.resnet50_encoder.conv1.weight.grad

        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0

    # Check Transformer gradients
    grad = model.action_head.weight.grad

    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0

    # CLIP should remain frozen
    assert all(
        p.grad is None
        for p in encoder.language_encoder.parameters()
    )