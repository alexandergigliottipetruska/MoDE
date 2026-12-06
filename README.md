
# Mixture-of-Denoising Experts (MoDE) (Independent PyTorch Implementation)

## 1. Overview

This repository contains an independent implementation of the Mixture-of-Denoising Experts Diffusion Transformer (MoDE) in PyTorch for language-conditioned robotic manipulation.
Employing noise-conditioning for sparse expert selection, the architecture incorporates a routing strategy to select two of four experts which then produce weighted expert outputs which 
are subsequently aggregated. By selecting experts according to the current noise level, the architecture encourages them to specialize in different stages of the denoising process.
The diffusion noise level also conditions self-attention, allowing token interactions to adapt throughout the denoising process. 

## 2. Results and Demonstrations

The MoDE implementation was fine-tuned on simulation benchmarks such as CALVIN D->D, CALVIN ABCD->D and LIBERO-10, and compared with released pretrained and CALVIN fine-tuned checkpoints on the same architecture.

### 2.1 CALVIN D→D Results

| Model | Mean Subtasks (↑) | ≥1 (%) | ≥2 (%) | ≥3 (%) | ≥4 (%) | 5/5 (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Our MoDE (20k steps, EMA)** | **4.076** | **95.1** | **88.2** | **81.1** | **75.2** | **68.0** |
| MoDE_Pretrained | 3.731 | 93.6 | 84.6 | 75.6 | 64.6 | 54.7 |
| MoDE_CALVIN_D | 3.549 | 92.9 | 81.5 | 69.2 | 60.1 | 51.2 |

Our fine-tuned MoDE completed a mean of 4.076 out of 5 subtasks, compared to the pretrained MoDE's 3.731, an improvement of 0.345 subtasks per sequence. Additionally, 68.0% of sequences completed all five subtasks, compared to 54.7% for the pretrained model, an increase of 13.3 percentage points.

All three models were evaluated on 1,000 five-subtask CALVIN D→D sequences under the same closed-loop protocol, using five-step Euler sampling and 10-step action execution. See [Evaluation Protocols](#44-evaluation-protocols) for details.

### 2.2 CALVIN D->D Demonstrations

<p align="center">
  <img src="assets/calvin_5task_demo.gif" width="49%" alt="CALVIN rollout seq0012">
  <img src="assets/seq90_demo.gif" width="49%" alt="CALVIN rollout seq90">
</p>

<p align="center">
  <em>Figure 1: Two successful five-subtask CALVIN D→D rollouts using our fine-tuned MoDE policy, shown at 2× speed.</em>
</p>

### 2.3 CALVIN ABCD→D Results

| Model | Mean Subtasks (↑) | ≥1 (%) | ≥2 (%) | ≥3 (%) | ≥4 (%) | 5/5 (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Our MoDE (ABCD→D, 15k steps, EMA)** | **4.248** | **95.6** | **89.7** | **84.9** | **80.4** | **74.2** |
| MoDE_Pretrained | 3.731 | 93.6 | 84.6 | 75.6 | 64.6 | 54.7 |

Fine-tuned on the multi-environment CALVIN ABCD training split for 15,000 steps (EMA weights), our MoDE policy completed a mean of 4.248 out of 5 subtasks on the held-out Environment D validation split, compared to 3.731 for the pretrained MoDE model—an improvement of 0.517 subtasks per sequence. Additionally, 74.2% of sequences completed all five subtasks, compared to 54.7% for the pretrained model, an increase of 19.5 percentage points.

Evaluation used 1,000 five-subtask sequences under the same closed-loop protocol as CALVIN D→D, using five-step Euler sampling and 10-step action execution. See [Evaluation Protocols](#44-evaluation-protocols) for details.

### 2.4 CALVIN ABCD→D Demonstrations

<p align="center">
  <img src="assets/calvin_envA_demo.gif" width="32%" alt="CALVIN Environment A 5-task rollout">
  <img src="assets/calvin_envB_demo.gif" width="32%" alt="CALVIN Environment B 5-task rollout">
  <img src="assets/calvin_envC_demo.gif" width="32%" alt="CALVIN Environment C 5-task rollout">
</p>

<p align="center">
  <em>Figure 2: Three successful five-subtask rollouts across CALVIN Environments A, B, and C (left to right) using our CALVIN ABCD→D fine-tuned MoDE policy, shown at 2× speed.</em>
</p>

### 2.5 LIBERO-10 (Long-Horizon Manipulation) Results

Our MoDE policy fine-tuned for 15,000 steps (EMA weights) achieved an 87.4% success rate (437/500 episodes) on LIBERO-10, evaluated over 10 tasks with 50 episodes each.

See [Evaluation Protocols](#44-evaluation-protocols) for sampling and action-execution settings.

| Task | Description | Success Rate | Mean Steps to Success |
| :---: | :--- | ---: | ---: |
| 0 | Soup and tomato sauce → basket | 80% (40/50) | 302.6 |
| 1 | Cream cheese and butter → basket | 100% (50/50) | 282.0 |
| 2 | Turn on stove; place moka pot | 96% (48/50) | 263.0 |
| 3 | Black bowl → bottom drawer; close drawer | 96% (48/50) | 246.3 |
| 4 | Two mugs → respective plates | 70% (35/50) | 270.9 |
| 5 | Book → back compartment of caddy | 100% (50/50) | 190.7 |
| 6 | White mug → plate; pudding → right side | 62% (31/50) | 295.7 |
| 7 | Soup and cream cheese → basket | 92% (46/50) | 272.3 |
| 8 | Both moka pots → stove | 84% (42/50) | 414.2 |
| 9 | Yellow-and-white mug → microwave; close door | 94% (47/50) | 287.3 |
| **Overall** | **LIBERO-10 Average** | **87.4% (437/500)** | — |

*Mean steps to success are calculated over successful episodes only.*

### 2.6 LIBERO-10 Demonstrations

<p align="center">
  <img src="assets/libero10_task02_demo.gif" width="32%" alt="LIBERO-10 Task 2: turn on stove and place moka pot">
  <img src="assets/libero10_task03_demo.gif" width="32%" alt="LIBERO-10 Task 3: put black bowl in bottom drawer and close it">
  <img src="assets/libero10_task09_demo.gif" width="32%" alt="LIBERO-10 Task 9: put mug in microwave and close door">
</p>

<p align="center">
  <em>Figure 3: Three successful LIBERO-10 rollouts using our fine-tuned MoDE policy (Tasks 2, 3, and 9, left to right), shown at 2× speed.</em>
</p>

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

For the reported CALVIN D→D experiments, the MoDE policy was fine-tuned for 20,000 optimization steps. Exponential moving average (EMA) weights were maintained during training, with the EMA checkpoint used for the reported closed-loop evaluation results. For the CALVIN ABCD→D and LIBERO-10 experiments, the policy was fine-tuned for 15,000 optimization steps, with the corresponding EMA weights likewise used for evaluation.

### 4.4 Evaluation Protocols

#### CALVIN D→D

All three models were evaluated under the same CALVIN D→D closed-loop protocol, using 1,000 five-subtask sequences with a maximum of 360 environment steps per subtask. Success was determined using the official CALVIN task oracle.

Inference used a **five-step first-order Euler ODE sampler** with an exponential noise schedule from $\sigma = 80.0$ to $\sigma = 1.0$, followed by a final step to $\sigma = 0$. The policy predicted 10-step, 7-dimensional action chunks, executing all 10 actions before replanning (`multistep = 10`).

All evaluations used seed 0 and the Linux EGL renderer. Our fine-tuned model was evaluated using its 20,000-step EMA weights, while both released MoDE checkpoints were evaluated using their provided weights.

#### LIBERO-10

Evaluation used the EDM first-order Euler ODE sampler with 10 denoising steps, noise levels ranging from 0.001 to 80.0, and 10-step open-loop action execution (`replan_steps = 10`).

#### CALVIN ABCD→D

Evaluation followed the same closed-loop protocol as CALVIN D→D on the held-out Environment D validation split (`task_ABCD_D/validation`), using 1,000 five-subtask sequences with a maximum of 360 environment steps per subtask and the official CALVIN task oracle.

Inference used the **five-step first-order Euler ODE sampler** with an exponential noise schedule from $\sigma = 80.0$ to $\sigma = 1.0$, followed by a final step to $\sigma = 0$, executing all 10 predicted actions per chunk before replanning (`multistep = 10`).

Evaluation used seed 0, the Linux EGL renderer, and the 15,000-step EMA weights. Qualitative rollouts in Environments A, B, and C (Figure 2) were generated from the same checkpoint and closed-loop inference settings across `calvin_scene_A`, `calvin_scene_B`, and `calvin_scene_C`.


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
This repository contains an independent MoDE architecture implementation, multimodal encoders, sparse expert routing, EDM training/sampling components and tests. Users can initialize models, run forward passes, compute EDM loss, and use any included tests. The repository does not include fine-tuned model checkpoints, the checkpoint-conversion loader, complete distributed-training infrastructure, or the CALVIN/LIBERO benchmark evaluation harnesses.

## 8. References and License

### Research Papers

1. **Efficient Diffusion Transformer Policies with Mixture of Expert Denoisers for Multitask Learning** — Reuss et al. (2025). Original MoDE architecture. [Paper](https://arxiv.org/abs/2412.12953)

2. **CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks** — Mees et al. (2022). CALVIN simulation benchmark. [Paper](https://arxiv.org/abs/2112.03227)

3. **Learning Transferable Visual Models From Natural Language Supervision** — Radford et al. (2021). CLIP language encoder. [Paper](https://arxiv.org/abs/2103.00020)

4. **Elucidating the Design Space of Diffusion-Based Generative Models** — Karras et al. (2022). EDM preconditioning and sampling. [Paper](https://arxiv.org/abs/2206.00364)

5. 5. **LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning** — Liu et al. (2023). LIBERO simulation benchmark. [Paper](https://arxiv.org/abs/2306.03310)

### Reference Implementations and Pretrained Models

- **Official MoDE Implementation:** [MoDE Diffusion Policy](https://github.com/intuitive-robots/MoDE_Diffusion_Policy)
- **CALVIN Benchmark:** [Official Repository](https://github.com/mees/calvin)
- **LIBERO Benchmark:** [Official Repository](https://github.com/Lifelong-Robot-Learning/LIBERO)
- **MoDE Pretrained Checkpoint:** [Hugging Face](https://huggingface.co/mbreuss/MoDE_Pretrained)
- **MoDE CALVIN-D Checkpoint:** [Hugging Face](https://huggingface.co/mbreuss/MoDE_CALVIN_D)
- **CLIP Text Encoder:** [Hugging Face](https://huggingface.co/openai/clip-vit-base-patch32)

### Software Dependencies

This implementation uses [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), and [Hugging Face Transformers](https://github.com/huggingface/transformers).

### License

The original source code in this repository is released under the **MIT License**. See [LICENSE](LICENSE) for details.

Third-party software and pretrained model weights remain subject to their respective licenses and terms.
