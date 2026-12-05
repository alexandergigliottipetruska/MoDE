# Third-party notices

This repository does not vendor third-party source code or model weights. The following components are downloaded or
installed separately and remain under their own licenses.

| Component | Used for | License (as declared upstream) |
|---|---|---|
| [MoDE_Diffusion_Policy](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) (Reuss et al.) | Reference for the architecture and protocol | MIT, © 2024 Moritz Reuss |
| [CALVIN](https://github.com/mees/calvin) benchmark and dataset (Mees et al.) | Training data and dataset format | MIT, © 2021 Oier Mees |
| OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | Frozen language encoder | MIT ([openai/CLIP](https://github.com/openai/CLIP)) |
| PyTorch, torchvision | Framework; ResNet-50 architecture definition | BSD-3-Clause |
| Hugging Face `transformers`, `tokenizers` | CLIP text model and tokenizer | Apache-2.0 |

The MIT licenses above require that their copyright notice and permission notice be kept in copies or substantial
portions of their software. No such copies are included here. Anyone who redistributes this repository together with
those components must include the upstream notices.
