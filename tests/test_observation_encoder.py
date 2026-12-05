import torch
from models.transformer import ActionTransformer
from models.observation_encoder import ObservationEncoder, RandomShiftsAug

def test_dual_camera_encoders():
    encoder = ObservationEncoder()

    rgb_static = torch.randn(2, 3, 224, 224)
    gripper_images = torch.randn(2, 3, 112, 112)
    language_embed = torch.randn(2, 512)

    s, g = encoder.encode_images(rgb_static, gripper_images, language_embed)

    # Test 1: Output shapes
    assert s.shape == (2, 2048)
    assert g.shape == (2, 2048)

    # Test 2: Independent encoder parameters
    assert encoder.vision_encoder_static_rgb is not encoder.vision_encoder_gripper

def test_observation_encoder():
    action_transformer = ActionTransformer()
    encoder = ObservationEncoder()

    rgb_static = torch.randn((2, 3, 200, 200))
    gripper_images = torch.randn((2, 3, 84, 84))
    lang_ins = ["Move block over to table",
                "Pick up the cube"]

    rgb_static2 = torch.randn((2, 3, 200, 200))
    gripper_images2 = torch.randn((2, 3, 84, 84))
    lang_ins2 = ["Move banana over to table",
                "Lift up the spoon"]

    with torch.no_grad():
        s, g, l = encoder(rgb_static, gripper_images, lang_ins)
        s2, g2, l2 = encoder(rgb_static2, gripper_images2, lang_ins2)

    # Check output shapes correct. 
    assert s.shape == (2, 2048)
    assert g.shape == (2, 2048)
    assert l.shape == (2, 512)

    assert s2.shape == (2, 2048)
    assert g2.shape == (2, 2048)
    assert l2.shape == (2, 512)

    # Check if features finite
    assert torch.isfinite(s).all()
    assert torch.isfinite(g).all()
    assert torch.isfinite(l).all()
    assert torch.isfinite(s2).all()
    assert torch.isfinite(g2).all()
    assert torch.isfinite(l2).all()

    # Check if different images and instructions produce different embeddings
    assert not torch.equal(s, s2)
    assert not torch.equal(l, l2)
    assert not torch.equal(g, g2)

    # Pass into Action Transformer
    noise_level = torch.tensor([0.1, 1.0])
    x = torch.randn((2, 10, 7))

    with torch.no_grad():
        output = action_transformer(x, noise_level, s, g, l)

    assert output.shape == (2, 10, 7)


def test_clip_language_encoder():
    encoder = ObservationEncoder()

    instructions = [
        "Open the drawer.",
        "Pick up the red block."
    ]

    l = encoder.encode_language(instructions)

    assert l.shape == (2, 512)
    assert torch.isfinite(l).all()


def test_random_shifts_aug():
    static_aug = RandomShiftsAug(padding=10)
    gripper_aug = RandomShiftsAug(padding=4)

    static = torch.randn(2, 3, 224, 224)
    gripper = torch.randn(2, 3, 112, 112)

    static_output = static_aug(static)
    gripper_output = gripper_aug(gripper)

    # Test 1: Output shapes
    assert static_output.shape == (2, 3, 224, 224)
    assert gripper_output.shape == (2, 3, 112, 112)

    # Test 2: Finite outputs
    assert torch.isfinite(static_output).all()
    assert torch.isfinite(gripper_output).all()

    # Test 3: Zero padding should preserve the input
    no_shift = RandomShiftsAug(padding=0)
    output = no_shift(static)

    assert torch.allclose(output, static, atol=1e-4, rtol=1e-5)

def test_observation_encoder_training():
    encoder = ObservationEncoder()
    encoder.train()

    # Both ResNets remain trainable
    assert all(p.requires_grad for p in encoder.vision_encoder_static_rgb.parameters())
    assert all(p.requires_grad for p in encoder.vision_encoder_gripper.parameters())

    # BatchNorm uses training mode
    assert encoder.vision_encoder_static_rgb.resnet50_encoder.bn1.training
    assert encoder.vision_encoder_gripper.resnet50_encoder.bn1.training

    # CLIP remains frozen
    assert all(not p.requires_grad for p in encoder.language_encoder.parameters())


def test_observation_encoder_forward():
    encoder = ObservationEncoder()
    encoder.eval()

    rgb_static = torch.randint(0, 256, (1, 3, 200, 200), dtype=torch.uint8)
    gripper_images = torch.randint(0, 256, (1, 3, 84, 84), dtype=torch.uint8)
    instructions = ["Open the drawer."]

    with torch.no_grad():
        s, g, l = encoder(rgb_static, gripper_images, instructions)

    assert s.shape == (1, 2048)
    assert g.shape == (1, 2048)
    assert l.shape == (1, 512)

    assert torch.isfinite(s).all()
    assert torch.isfinite(g).all()
    assert torch.isfinite(l).all()
