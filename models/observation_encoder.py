"""Multimodal observation encoders for language-conditioned visual features.

Implements FiLM-conditioned ResNet-50 vision encoders, random shift image
augmentation, and frozen CLIP text encoding via ObservationEncoder.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, CLIPTextModelWithProjection, AutoTokenizer
from torchvision.transforms import v2, Resize, InterpolationMode
from torchvision.models import resnet50

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (FiLM) layer conditioned on language embeddings.

    Zero-initialized scale and shift projections make FiLM an identity transformation at initialization.
    
    Args:
        channel_dims (int): Input feature channel dimensions.
        lang_dim (int): Language embedding dimensions.
    """
    def __init__(self, channel_dims=256, lang_dim=512):
        super().__init__()
        self.channel_dims = channel_dims
        self.lang_dim = lang_dim

        self.scale_proj = nn.Linear(self.lang_dim, self.channel_dims)

        for layer in self.scale_proj.parameters():
            nn.init.zeros_(layer)

        self.shift_proj = nn.Linear(self.lang_dim, self.channel_dims)

        for layer in self.shift_proj.parameters():
            nn.init.zeros_(layer)

    def forward(self, x, l):
        """Apply language-conditioned scaling and shifting to intermediate ResNet feature maps.
        
        Args:
            x (torch.Tensor): Feature map produced by ResNet (B, C, H, W)
            l (torch.Tensor): Language Embedding (B, lang_dim)
        Returns:
            torch.Tensor: feature map after shift and scale operation (B, C, H, W)
        """
        gamma = self.scale_proj(l)
        beta = self.shift_proj(l)

        y = (torch.ones_like(gamma[:, :, None, None]) + gamma[:, :, None, None]) * x + beta[:, :, None, None]

        return y

class FiLMResNet50Encoder(nn.Module):
    """ResNet50 Encoder with FiLM conditioning applied after each residual stage."""
    def __init__(self):
        super().__init__()

        self.resnet50_encoder = resnet50(weights=None)
        self.film_lay1 = FiLMLayer(channel_dims=256)
        self.film_lay2 = FiLMLayer(channel_dims=512)
        self.film_lay3 = FiLMLayer(channel_dims=1024)
        self.film_lay4 = FiLMLayer(channel_dims=2048)

        self.relu = self.resnet50_encoder.relu
        self.maxpool = self.resnet50_encoder.maxpool
        self.avg_pool = self.resnet50_encoder.avgpool
        self.resnet50_encoder.fc = nn.Identity()

    def forward(self, x, l):
        """Encode visual observations with language-conditioned FiLM layers.

        Args:
            x (torch.Tensor): Visual observation (B, 3, H, W)
            l (torch.Tensor): Language instruction embedding (B, fl)
        Returns:
            torch.Tensor: Pooled visual feature embedding (B, fv)
        """
        # ResNet Stem
        x_1 = self.maxpool(self.relu(self.resnet50_encoder.bn1(self.resnet50_encoder.conv1(x))))

        # ResNet + FiLM stack
        H_1 = self.film_lay1(self.resnet50_encoder.layer1(x_1), l)
        H_2 = self.film_lay2(self.resnet50_encoder.layer2(H_1), l)
        H_3 = self.film_lay3(self.resnet50_encoder.layer3(H_2), l)
        H_4 = self.film_lay4(self.resnet50_encoder.layer4(H_3), l)

        y = self.avg_pool(H_4)
        return y.flatten(1)

class RandomShiftsAug(nn.Module):
    """Random spatial shift augmentation for training-time image preprocessing.
    
    Args:
        padding (int): Border padding in pixels (also sets the max shift range in [-p, p]).
    """
    def __init__(self, padding):
        super().__init__()

        self.p = padding

    def forward(self, image):
        """Apply replicate padding and a random integer-pixel shift per image.

        Args:
            image (torch.Tensor): Image observation (B, 3, H, W)
        Returns:
            torch.Tensor: Preprocessed image after random shift augmentation (B, 3, H, W)
        """
        B, _, H, W = image.shape

        padded_image = torch.nn.functional.pad(image, (self.p, self.p, self.p, self.p), mode="replicate")

        # Unshifted sampling grid (normalized coordinates of pixel centers)
        i = torch.arange(self.p, self.p + H).to(device=image.device)
        j = torch.arange(self.p, self.p + W).to(device=image.device)

        y_coord = 2 * ((i + 0.5) / (H + 2 * self.p)) - 1
        x_coord = 2 * ((j + 0.5) / (W + 2 * self.p)) - 1

        Y, X = torch.meshgrid(y_coord, x_coord, indexing="ij")

        sampling_grid = torch.stack([X, Y], dim=-1)
        assert sampling_grid.shape == (H, W, 2)

        # Sample per-image integer offsets and normalize to grid coordinates
        delta_x = torch.randint(low=-self.p, high=self.p+1, size=(B,), device=image.device)
        delta_y = torch.randint(low=-self.p, high=self.p+1, size=(B,), device=image.device)

        delta_x_norm = 2 * delta_x / (W + 2 * self.p)
        delta_y_norm = 2 * delta_y / (H + 2 * self.p)

        norm_offsets = torch.stack([delta_x_norm, delta_y_norm], dim=-1)

        assert norm_offsets.shape == (B, 2)

        shifted_grid = sampling_grid.expand(B, -1, -1, -1) + norm_offsets[:, None, None, :]

        shifted_image = torch.nn.functional.grid_sample(padded_image, grid = shifted_grid, mode="bilinear", align_corners=False)

        assert shifted_image.shape == (B, 3, H, W)

        return shifted_image

class ObservationEncoder(nn.Module):
    """Encodes static/gripper RGB images and language instructions into multimodal embeddings."""
    def __init__(self):
        super().__init__()
        self.vision_encoder_gripper = FiLMResNet50Encoder()
        self.vision_encoder_static_rgb = FiLMResNet50Encoder()
        self.language_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

        # Freeze parameters
        for param in self.language_encoder.parameters():
            param.requires_grad = False

        self.transforms = v2.Compose([
            v2.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711])
        ])

        self.rgb_transform = Resize((224, 224), interpolation=InterpolationMode.BILINEAR, antialias=True)
        self.gripper_transform = Resize((112, 112), interpolation=InterpolationMode.BILINEAR, antialias=True)

        self.rgb_shift = RandomShiftsAug(padding=10)
        self.gripper_shift = RandomShiftsAug(padding=4)

    def forward(self, rgb_static, gripper_images, lang_ins):
        """Encodes images and language instructions into visual and language embeddings.

        Args:
            rgb_static (torch.Tensor): Static camera RGB images in [0, 255] of shape (B, 3, H, W).
            gripper_images (torch.Tensor): Gripper camera RGB images in [0, 255] of shape (B, 3, H, W).
            lang_ins (list[str]): language instructions list, length B.
        Returns: 
            torch.Tensor: RGB static camera visual embedding (B, fv)
            torch.Tensor: Gripper camera visual embedding (B, fv)
            torch.Tensor: Language instruction embedding (B, fl)
        """

        B = rgb_static.shape[0]

        self.language_encoder.eval()

        l = self.encode_language(lang_ins)
        s, g = self.encode_images(rgb_static, gripper_images, l)
        
        assert s.shape == (B, 2048)
        assert g.shape == (B, 2048)
        assert l.shape == (B, 512)

        return s, g, l

    def encode_images(self, rgb_static, gripper_images, language_embed):
        """Preprocess and encode static and gripper RGB images with language-conditioned FiLM-ResNet50s.

        Resizes images, casts to float32, applies random shift augmentation during training,
        scales to [0, 1], normalizes with CLIP statistics, and passes each view through its
        dedicated FiLMResNet50Encoder.

        Args:
            rgb_static (torch.Tensor): RGB static camera images (B, 3, 200, 200)
            gripper_images (torch.Tensor): gripper camera images (B, 3, 84, 84)
            language_embed (torch.Tensor): language embedding (B, fl)
        Returns: 
            torch.Tensor: RGB static camera visual embedding (B, fv)
            torch.Tensor: Gripper camera visual embedding (B, fv)
        """
        B = rgb_static.shape[0]

        # Resize static and gripper images to 224x224 and 112x112. Bilinear Mode, Antialias true
        resized_rgb = self.rgb_transform(rgb_static)
        resized_gripper = self.gripper_transform(gripper_images)

        resized_rgb = resized_rgb.to(torch.float32)
        resized_gripper = resized_gripper.to(torch.float32)

        if self.training:
            # Random Shifts Augment (Training time Spatial Augmentation)
            resized_rgb = self.rgb_shift(resized_rgb)
            resized_gripper = self.gripper_shift(resized_gripper)

        # Scale images to values between [0, 1]
        rgb_scaled = (resized_rgb / 255.0)
        gripper_scaled = (resized_gripper / 255.0)

        # Normalize using CLIP statistics
        rgb_normalized = self.transforms(rgb_scaled)
        gripper_normalized = self.transforms(gripper_scaled)

        assert rgb_normalized.shape == (B, 3, 224, 224)
        assert gripper_normalized.shape == (B, 3, 112, 112)

        assert rgb_normalized.dtype == torch.float32
        assert gripper_normalized.dtype == torch.float32

        assert torch.isfinite(rgb_normalized).all()
        assert torch.isfinite(gripper_normalized).all()

        # Pass into ResNet50 Encoders
        gripper_features = self.vision_encoder_gripper(gripper_normalized, language_embed)
        static_features = self.vision_encoder_static_rgb(rgb_normalized, language_embed)

        # Each is [B, 2048]
        return static_features, gripper_features

    def encode_language(self, language_instructions):
        """Encode language instructions into frozen CLIP text embeddings.

        Args:
            language_instructions (list[str]): language instructions list, length B.
        Returns: 
            torch.Tensor: language embedding (B, fl)
        """
        B = len(language_instructions)

        # Tokenize with AutoTokenizer, padding/truncation to 77 tokens. 
        tokens = self.tokenizer(language_instructions, return_tensors="pt", padding="max_length", truncation=True, max_length=77)
        tokens = tokens.to(self.language_encoder.device)

        # Obtain token IDs and attention masks, each [B,77]. 
        ids = tokens["input_ids"]
        attention_mask = tokens["attention_mask"]
        assert ids.shape == (B, 77)
        assert attention_mask.shape == (B, 77)
        
        # Pass them through the frozen CLIPTextModel. 
        outputs = self.language_encoder(ids, attention_mask)
        
        # Extract .text_embeds, which is [B,512].
        language_features = outputs.text_embeds

        assert language_features.shape == (B, 512)

        return language_features
    