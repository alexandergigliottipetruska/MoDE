# Mixture-of-Denoising Experts (MoDE) (Independent PyTorch Implementation)

## 1. Overview

This repository contains an independent implementation of the Mixture-of-Denoising Experts Diffusion Transformer (MoDE) in PyTorch for language-conditioned robotic manipulation.
Employing noise-conditioning for sparse expert selection, the architecture incorporates a routing strategy to select two of four experts which then produce weighted expert outputs which 
are subsequently aggregated. By selecting experts according to the current noise level, the architecture encourages them to specialize in different stages of the denoising process.
The diffusion noise level also conditions self-attention, allowing token interactions to adapt throughout the denoising process. 

## 2. Results and Demonstrations

The MoDE implementation was fine-tuned on simulation benchmarks such as CALVIN D->D and compared with released pretrained and CALVIN fine-tuned checkpoints on the same architecture.

### 2.1 CALVIN D→D Results

| Model | Mean Subtasks (↑) | ≥1 (%) | ≥2 (%) | ≥3 (%) | ≥4 (%) | 5/5 (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Our MoDE (20k steps, EMA)** | **4.076** | **95.1** | **88.2** | **81.1** | **75.2** | **68.0** |
| MoDE_Pretrained | 3.731 | 93.6 | 84.6 | 75.6 | 64.6 | 54.7 |
| MoDE_CALVIN_D | 3.549 | 92.9 | 81.5 | 69.2 | 60.1 | 51.2 |

Closed-loop simulation over 1,000 five-subtask sequences was used to evaluate the performance of each model, with the subtask completion metrics recorded in the table above. Our fine-tuned MoDE
completed a mean of 4.076 out of 5 subtasks, compared to the pretrained MoDE's 3.731, resulting in an improvement of 0.345 subtasks per sequence. Moreover, the percentage of sequences completing all five subtasks
for our implementation after fine-tuning was 68.0%, whereas for the pretrained MoDE it was 54.7%, leading to an increase of 13.3 percentage points.

### 2.2 CALVIN Demonstrations

<p align="center">
  <img src="assets/calvin_5task_demo.gif" width="49%" alt="CALVIN rollout seq0012">
  <img src="assets/seq90_demo.gif" width="49%" alt="CALVIN rollout seq90">
</p>

<p align="center">
  <em>Figure 1: Two successful five-subtask CALVIN D→D rollouts using our fine-tuned MoDE policy, shown at 2× speed.</em>
</p>

### 2.3 LIBERO-10 Results

### 2.4 LIBERO-10 Demonstrations

## 3. Architecture

### 3.1 Multimodal Observation Encoding

 The robotic diffusion policy uses multimodal observation encoding to condition the denoising process on visual inputs and language instructions when generating the action chunk. A frozen CLIP text encoder converts tokenized language instructions into 512-dimensional language embeddings. For visual observations, the static camera images of size [B, 3, 200, 200] and gripper camera images of size [B, 3, 84, 84] are processed by two independent ResNet-50 visual encoder backbones. At four intermediate layers of the visual encoders, FiLM layers apply feature-wise scaling and shifting at four stages of each visual encoder. Finally, these feature maps are pooled into two 2048-dimensional visual representations.

$$
\mathrm{FiLM}(x,l) = (1+\gamma(l))\odot x+\beta(l)
$$

 
Here, $x$ denotes an intermediate visual feature map, $l$ is the language embedding, and $\gamma$ and $\beta$ are learned functions that produce feature-wise scaling and shifting parameters. The multimodal representations are then passed to the Diffusion Transformer.

### 3.2 Noise-Conditioned Transformer

Each sample is represented using 14 tokens, each in a 1024-dimensional embedding space, comprising the noise token, language token, static camera token, gripper camera token, and ten noisy action tokens. These input tokens are then passed into a Transformer architecture consisting of 12 Transformer blocks with 8 attention heads per block. In each Transformer block, the input representations are normalized using RMSNorm and conditioned on the diffusion noise level $\sigma$ through a learned noise embedding. Queries and keys undergo additional normalization before causal self-attention is applied, preventing tokens from attending to subsequent positions. This conditioning allows the Transformer to adapt its attention computations throughout the denoising process. 

$$
e_\sigma = \mathrm{projection}\left(\frac{\log \sigma}{4}\right),
\qquad
\widetilde{H} = \mathrm{RMSNorm}(H) + e_\sigma
$$

Finally, the Transformer produces ten 7-dimensional action predictions, which are used by the diffusion sampling procedure to generate the final action chunk.

### 3.3 Sparse Mixture-of-Experts

 In each Transformer block, the conventional dense feed-forward network is replaced with a sparse Mixture-of-Experts layer containing four SwiGLU expert networks, each with a hidden dimension of 4096. A routing network $R$ takes the noise embedding $e_{\sigma}$ and uses it to compute the expert selection probabilities, as selecting experts according to the diffusion noise level $\sigma$ encourages specialization at different stages of denoising. 
 
$$
p(\sigma) = \mathrm{softmax}(R(e_\sigma))
$$

Two experts are selected for each token. During training, selection is stochastic, and the router samples expert selection independently for each token. However, during inference, the router uses a deterministic top-2 selection to choose the highest-probability experts.  The selected experts' outputs are aggregated:

$$
y_t = \sum_{i \in S_t} w_{t,i} E_i(h_t)
$$

Here, $S_t$ contains the two selected experts, $E_i$ is expert i, $w_{t, i}$ is its normalized routing weight, and $h_t$ is the input representation of token t. To obtain the normalized routing weights $w_{t, i}$, the selected experts' probabilities are renormalized before aggregation. Only the two selected experts are evaluated per token to reduce active expert computation. 


### 3.4 EDM Training and Sampling
The implementation is based on the *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM) framework. Clean action chunks with a shape of [B, 10, 7] are corrupted by adding Gaussian noise at a noise level $\sigma$, sampled from a truncated log-logistic distribution over [0.001, 80]. Let $x_0$ denote the clean action chunk, $x_{\sigma}$ the noisy action chunk, and $\epsilon$ standard Gaussian noise. The forward diffusion process is expressed as:

$$
x_\sigma = x_0 + \sigma\epsilon, \qquad \epsilon \sim \mathcal{N}(0,I)
$$


The noisy inputs are scaled and combined with the network's predictions through a skip connection to construct the denoised action prediction. Here, $F_{\theta}$ denotes the Transformer-based denoising network, $c$ represents the multimodal observations, and the three coefficients are EDM preconditioning functions.

$$
D_{\theta}(x_{\sigma},\sigma,c) = c_{\mathrm{skip}}(\sigma)x_{\sigma} + c_{\mathrm{out}}(\sigma)F_{\theta}(c_{\mathrm{in}}(\sigma)x_{\sigma},\sigma,c)
$$

This preconditioning helps stabilize training across different noise levels by controlling the magnitudes of the network inputs, outputs, and denoising targets. The skip connection preserves more of the noisy input at lower noise levels, while the network's predicted correction becomes more important at higher noise levels.

The model minimizes a denoising mean-squared-error objective by predicting the preconditioned denoising target. An auxiliary expert load-balancing loss, weighted by 0.01, is added to encourage balanced expert utilization.

$$
y_{\mathrm{target}} = \frac{x_0 - c_{\mathrm{skip}}(\sigma)x_\sigma}{c_{\mathrm{out}}(\sigma)}
$$

$$
\mathcal{L}_{\mathrm{train}} = \mathbb{E}\left[\left\|F_\theta(c_{\mathrm{in}}(\sigma)x_\sigma,\sigma,c) - y_{\mathrm{target}}\right\|^2\right] + 0.01\mathcal{L}_{\mathrm{balance}}
$$


During inference, the policy initializes an action chunk from Gaussian noise and iteratively denoises it using an Euler ODE sampler with 10 sampling steps by default. The resulting denoised action chunk has shape [B, 10, 7].

$$
x_{i+1} = x_i + (\sigma_{i+1} - \sigma_i)\frac{x_i - D_{\theta}(x_i,\sigma_i,c)}{\sigma_i}
$$

## 4. Implementation Details

### 4.1 Model Initialization

The implementation uses a pretrained CLIP text encoder with frozen parameters, while the two ResNet-50 visual encoder backbones are instantiated without torchvision pretrained weights. For fine-tuning, the policy is initialized using released MoDE checkpoint weights, with the noise-conditioned routing network kept frozen.

### 4.2 Data Preprocessing and Augmentation

Static camera observations are resized from 200×200 to 224×224, while gripper camera observations are resized from 84×84 to 112×112. Both visual inputs are normalized using CLIP's mean and standard deviation. Random-shift augmentation is applied during training to improve robustness to spatial variations in visual observations. Language instructions are tokenized using the CLIP tokenizer with a maximum sequence length of 77 tokens.

### 4.3 Fine-Tuning Configuration

For the reported CALVIN D→D experiments, the MoDE policy was fine-tuned for 20,000 optimization steps. Exponential moving average (EMA) weights were maintained during training, with the EMA checkpoint used for the reported closed-loop evaluation results.


## 5. Installation and Usage

### 5.1 Requirements

The implementation was verified using Python 3.9.25 with the following dependencies:

| Package | Verified Version |
|---|---|
| PyTorch | 2.2.2 |
| torchvision | 0.17.2 |
| Transformers | 4.44.2 |
| NumPy | 1.26.4 |
| pytest | 8.4.2 |

These versions were successfully tested on macOS with Apple Silicon. Other versions may also be compatible.

### 5.2 Installation

Clone the repository:

```bash
git clone https://github.com/alexandergigliottipetruska/MoDE.git
cd MoDE
```

Create and activate a Python 3.9 virtual environment:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 transformers==4.44.2 numpy==1.26.4 pytest==8.4.2
```

Python 3.9 must be installed beforehand. The CLIP text encoder uses pretrained weights from Hugging Face, which are downloaded automatically during initial model loading if they are not already cached.

### 5.3 Usage and Testing

The repository supports model initialization, multimodal observation encoding, Transformer forward passes, EDM loss computation, and diffusion sampling.

Verify the core imports:

```bash
python -c "from models.policy import policy; from diffusion.edm import edm_loss; print('Imports successful')"
```

Run the Transformer and diffusion regression tests:

```bash
python -m pytest tests/test_transformer_block.py tests/test_transformer.py tests/test_reverse_denoising.py -v
```

To run the CALVIN dataset tests, configure the dataset directory:

```bash
export CALVIN_DATASET_ROOT="/path/to/calvin/training"
python -m pytest tests/test_calvin_data.py -v
```

With a compatible CALVIN dataset configured (without it, `tests/test_calvin_data.py` skips cleanly: 37 tests pass and 1 is skipped), the complete local test suite can be executed using:

```bash
python -m pytest tests/ -v
```

The full suite passed all 38 tests during local verification. Some tests initialize large neural networks and may require substantial system memory.


## 6. Validation and Tests

Model validation covered initialization, multimodal observation encoding, EDM loss computation with synthetic inputs, and backpropagation with finite gradients.

The full local test suite consisted of 38 tests covering Transformer behaviour, action generation, diffusion sampling, and CALVIN data processing. The CALVIN dataset tests were also executed using real debug data. All 38 tests passed.

 ## 7. Repository Scope and Limitations
This repository contains an independent MoDE architecture implementation, multimodal encoders, sparse expert routing, EDM training/sampling components and tests. Users can initialize models, run forward passes, compute EDM loss, and use any included tests. The repository does not include the checkpoint-conversion loader, complete distributed-training infrastructure, or an official CALVIN benchmark evaluation harness.

## 8. References and License

### Research Papers

1. **Efficient Diffusion Transformer Policies with Mixture of Expert Denoisers for Multitask Learning** — Reuss et al. (2025). Original MoDE architecture. [Paper](https://arxiv.org/abs/2412.12953)

2. **CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks** — Mees et al. (2022). CALVIN simulation benchmark. [Paper](https://arxiv.org/abs/2112.03227)

3. **Learning Transferable Visual Models From Natural Language Supervision** — Radford et al. (2021). CLIP language encoder. [Paper](https://arxiv.org/abs/2103.00020)

4. **Elucidating the Design Space of Diffusion-Based Generative Models** — Karras et al. (2022). EDM preconditioning and sampling. [Paper](https://arxiv.org/abs/2206.00364)

### Reference Implementations and Pretrained Models

- **Official MoDE Implementation:** [MoDE Diffusion Policy](https://github.com/intuitive-robots/MoDE_Diffusion_Policy)
- **CALVIN Benchmark:** [Official Repository](https://github.com/mees/calvin)
- **MoDE Pretrained Checkpoint:** [Hugging Face](https://huggingface.co/mbreuss/MoDE_Pretrained)
- **MoDE CALVIN-D Checkpoint:** [Hugging Face](https://huggingface.co/mbreuss/MoDE_CALVIN_D)
- **CLIP Text Encoder:** [Hugging Face](https://huggingface.co/openai/clip-vit-base-patch32)

### Software Dependencies

This implementation uses [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), and [Hugging Face Transformers](https://github.com/huggingface/transformers).

### License

The original source code in this repository is released under the **MIT License**. See [LICENSE](LICENSE) for details.

Third-party software and pretrained model weights remain subject to their respective licenses and terms.

