"""Noise-conditioned Mixture-of-Denoising Experts (MoDE) Transformer.

Implements the Transformer-based denoising network for language-conditioned
robotic action generation. The architecture combines causal multi-head
self-attention, RMSNorm, and sparse Mixture-of-Experts feed-forward layers
with noise-dependent expert routing.

ActionTransformer constructs a sequence of noise, language, visual, and
noisy action tokens. Each Transformer block applies noise-conditioned
self-attention followed by top-k expert selection and weighted aggregation,
outputting preconditioned action predictions (F_theta) and an auxiliary load-balancing loss.
"""

import torch
import torch.nn as nn
from math import sqrt

def load_balancing_loss(router_mask, router_weights):
    """Compute the auxiliary load-balancing loss to encourage balanced expert selection.

    Args:
        router_mask (torch.Tensor): A binary mask indicating which experts are selected for each token. (B, N, E)
        router_weights (torch.Tensor): Normalized weights for the selected experts, with zeros for unselected experts. (B, N, E)

    Returns:
        torch.Tensor: Scalar load-balancing loss.
    """
    # Expert assignment frequency
    f_e = router_mask.mean(dim=(0, 1))

    # Mean routing weight per expert.
    P_e = router_weights.mean(dim=(0, 1))

    num_experts = router_mask.shape[-1]
    lb_loss = num_experts * (f_e * P_e).sum()

    return lb_loss

class RMSNorm(nn.Module):
    """Apply Root Mean Square Normalization over the last dimension."""

    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.dim = dim
        self.eps = eps

        self.g = nn.Parameter(torch.ones((self.dim)))
        
    def forward(self, x):
        r_x = torch.clamp(torch.norm(x, dim=-1, keepdim=True) * self.dim ** - 0.5, min=self.eps)
        output = (x / r_x) * self.g

        return output

class SwiGLU(nn.Module):
    """SwiGLU gated linear layer."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.a_proj = nn.Linear(self.in_dim, 2 * self.out_dim, bias=True)
        self.silu = nn.SiLU()

    def forward(self, x):
        x = self.a_proj(x)
        A, G = torch.chunk(x, dim=-1, chunks=2)
        output = A * self.silu(G)

        return output

class ExpertMLP(nn.Module):
    """SwiGLU feed-forward expert block."""
    def __init__(self, hidden_dim=1024, output_dim=4096, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = output_dim
        self.p = dropout # dropout probability

        self.swiglu = SwiGLU(in_dim=self.hidden_dim, out_dim=self.out_dim)
        self.dropout = nn.Dropout(p=self.p)
        self.out_proj = nn.Linear(self.out_dim, self.hidden_dim, bias=False)

    def forward(self, x):
        x = self.out_proj(self.dropout(self.swiglu(x)))
        return x

class NoiseRouter(nn.Module):
    """Noise-routing strategy for sparse expert selection. 

    Args:
        hidden_dim (int): input feature dimension. (D)
        num_experts (int): the number of experts. (E)
        top_k (int): Number of experts selected per token. (K)
    """
    def __init__(self, hidden_dim=1024, num_experts=4, top_k=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.ffn_proj = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.gelu = nn.GELU()
        self.log_proj = nn.Linear(self.hidden_dim * 2, num_experts)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, tokens, noise_embed):
        """Compute expert probabilities, indices, binary mask, and normalized routing weights. 

        Diffusion noise level conditioning is used in the routing network to compute expert probabilities 
        to encourage specialization at different stages of denoising. 

        Since routing depends only on the noise embedding, all tokens within the same sample share the same 
        expert probability distribution, although stochastic sampling during training allows them to select 
        different experts.

        Args:
            tokens (torch.Tensor): Input tokens of shape (B, N, D). Used only for shape. 
            noise_embed (torch.Tensor): Noise conditioning embedding. (B, 1, D)

        Returns:
            torch.Tensor: Expert probabilities per token. (B, N, E)
            torch.Tensor: Expert indices per token, dtype int64. (B, N, K)
            torch.Tensor: Float binary mask indicating which experts are selected per token. (B, N, E)
            torch.Tensor: Normalized router weights for expert output aggregation. (B, N, E)
        """
        # Use sequence length of tokens to expand noise embed to (B, N, D)
        B, N, D = tokens.shape[0], tokens.shape[1], tokens.shape[2]
        x = self.gelu(self.ffn_proj(noise_embed.expand(B, N, D)))

        expert_probs = self.softmax(self.log_proj(x))

        mask = torch.zeros((B, N, self.num_experts)).to(device=expert_probs.device)

        # Choose experts
        if self.training:
            # Stochastic sampling without replacement
            expert_indices = torch.multinomial(expert_probs.reshape(-1, self.num_experts), num_samples=self.top_k, replacement=False).reshape(B, N, self.top_k)
        else:
            # Deterministic top-k selection in inference.
            _, expert_indices = torch.topk(expert_probs, self.top_k, dim=-1)

        # Build binary mask and renormalize probabilities over selected experts.
        router_mask = torch.scatter(mask, 2, expert_indices, 1.0)
        router_weights = expert_probs * router_mask
        means = torch.sum(router_weights, dim=-1, keepdim=True)

        return expert_probs, expert_indices, router_mask, router_weights / means

class SparseExpertLayer(nn.Module):
    """Sparse Mixture-of-Experts layer with weighted token dispatch and aggregation.
    
    Args:
        num_experts (int): Total number of experts (E).
        hidden_dim (int): Input and output feature dimension (D).
        output_dim (int): Intermediate FFN dimension for each expert.
        dropout (float): Dropout probability inside each expert.
        top_k (int): Number of experts selected per token (K).
    """
    def __init__(self, num_experts=4, hidden_dim=1024, output_dim=4096, dropout=0.1, top_k=2):
        super().__init__()

        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.top_k = top_k
        self.experts = nn.ModuleList()

        for _ in range(num_experts):
            self.experts.append(ExpertMLP(hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout))

    def forward(self, x, router_weights, router_mask):
        """Uses binary mask to select experts and aggregates their outputs using normalized router weights. 

        Args:
            x (torch.Tensor): Input tokens of shape (B, N, D).
            router_weights (torch.Tensor): Normalized router weights of shape (B, N, E) 
            router_mask (torch.Tensor): Float binary mask of selected experts (B, N, E)

        Returns:
            torch.Tensor: Aggregated expert outputs of shape (B, N, D)
        """
        B, N, D = x.shape[0], x.shape[1], x.shape[2]

        # Reshape mask, input tokens, and weights to (B * N, *)
        M = torch.where(router_mask == 1.0, True, False).reshape(B * N, self.num_experts)
        x = x.reshape(B * N, self.hidden_dim)
        W  = router_weights.reshape(B * N, self.num_experts)

        total_assignments = 0

        # Accumulates weighted expert outputs via index_add_
        z = torch.zeros((B * N, D)).to(device=x.device)
        
        for i in range(self.num_experts):
            # Get a binary mask for expert i
            m_i = M[:, i]

            # Get tokens assigned to expert i
            x_i = x[m_i]

            total_assignments += x_i.shape[0]

            # Get the output of expert i on the tokens assigned to it.
            o_i = self.experts[i](x_i)

            assert o_i.shape == x_i.shape

            # Get the weights for expert i and multiply them by expert i outputs
            w_i = W[m_i, i]
            y_i = o_i * w_i.unsqueeze(dim=1)

            assert y_i.shape == x_i.shape

            indices = torch.nonzero(m_i.to(torch.int32))

            # Aggregate expert outputs
            z = z.index_add_(dim=0, index=indices.squeeze(1), source=y_i)

        # Determine if total assignments is correct
        assert total_assignments == B * N * self.top_k

        return z.reshape(B, N, D)

class ActionTransformer(nn.Module):
    """Noise-conditioned Transformer policy combining multimodal observations and noisy action tokens.

    Args:
        fl (int): Language embedding dimension.
        fv (int): Visual embedding dimension for static and gripper RGB images.
        num_heads (int): Number of attention heads.
        action_dim (int): Robot action dimension.
        horizon (int): Number of steps in the predicted action chunk (H).
        hidden_dim (int): Transformer feature dimension (D).
        num_blocks (int): Number of Transformer blocks.
        causal (bool): Whether to apply causal attention masking.
        proprio_dim (int): Proprioception embedding dimension. Stored but not used in forward pass. 
        top_k (int): Number of experts selected per token (K).
        num_experts (int): Total number of experts (E).
        dropout (float): Dropout probability.
    """
    def __init__(self, fl=512, fv=2048, num_heads=8, action_dim=7, horizon=10, hidden_dim=1024, num_blocks=12, causal=True, proprio_dim=15, top_k = 2, num_experts = 4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_blocks = num_blocks
        self.action_dim = action_dim
        self.causal = causal
        self.fl = fl 
        self.fv = fv 
        self.p = proprio_dim
        self.top_k = top_k
        self.num_experts = num_experts
        self.dropout = dropout
        self.Transformer = Transformer(self.num_heads, self.hidden_dim, self.num_blocks, self.causal, self.top_k, self.num_experts, self.dropout)
        self.action_embedding = nn.Linear(self.action_dim, self.hidden_dim, bias=False)
        self.action_head = nn.Linear(self.hidden_dim, self.action_dim)
        self.position_embeddings = nn.Parameter(torch.zeros((1, self.horizon + 1, self.hidden_dim)))

        # Condition on noise so the network knows how much denoising is required per noise level.
        self.noise_proj = nn.Sequential(
            nn.Linear(1, self.hidden_dim, bias=True),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        )

        self.s_proj = nn.Linear(self.fv, self.hidden_dim, bias=False)
        self.l_proj = nn.Linear(self.fl, self.hidden_dim, bias=False)

    def forward(self, x, noise_level, s, g, l, return_aux_loss=False):
        """Construct the multimodal conditioning and action token sequence for diffusion-based action prediction.

        Current implementation assumes action chunk horizon of 10. 

        Args:
            x (torch.Tensor): EDM-scaled noisy action chunk of shape (B, H, action_dim).
            noise_level (torch.Tensor): Diffusion noise level of shape (B,).
            s (torch.Tensor): Static camera features of shape (B, fv).
            g (torch.Tensor): Gripper camera features of shape (B, fv).
            l (torch.Tensor): Language embeddings of shape (B, fl).
            return_aux_loss (bool): If True, also return the scalar load-balancing loss.

        Returns:
            torch.Tensor or tuple:
                - actions (torch.Tensor): Network denoising predictions of shape (B, H, action_dim).
                - lb_loss (torch.Tensor): Scalar load-balancing loss (only if return_aux_loss is True).
        """
        # Linearly project actions and add positional embeddings to convert into Transformer tokens
        x = self.action_embedding(x)
        action_embed = x + self.position_embeddings[:, 1:11, :]

        # Use Bernoulli mask to randomly zero individual language features during training to encourage robustness.
        if self.training:
            m = torch.empty_like(l, device=l.device)
            m.bernoulli_(p=0.9)
            l = l * m

        # Static and gripper camera tokens share the first action token's positional embedding,
        # while subsequent action tokens receive distinct positional embeddings.
        s_embed = self.s_proj(s).unsqueeze(1) + self.position_embeddings[:, 1:2, :]
        g_embed = self.s_proj(g).unsqueeze(1) + self.position_embeddings[:, 1:2, :]
        l_embed = self.l_proj(l).unsqueeze(1) + self.position_embeddings[:, 0:1, :]

        noise_level_transformed = (torch.log(noise_level) / 4.0).unsqueeze(1)
        noise_embed = self.noise_proj(noise_level_transformed).unsqueeze(dim=1)

        # Prepend noise and observation tokens before action tokens so causal attention
        # lets actions attend to all conditioning without leaking actions into observations.
        input_tokens = torch.cat([noise_embed, l_embed, s_embed, g_embed, action_embed], dim=1)
        output_tokens, lb_loss = self.Transformer(input_tokens, noise_embed)

        # Action head
        actions = self.action_head(output_tokens[:, 4:self.horizon + 4, :])

        if return_aux_loss:
            return actions, lb_loss
        
        return actions

    def freeze_routers(self):
        """Freeze all noise-router parameters across Transformer blocks."""
        for TransformerBlock in self.Transformer.TransformerBlocks:
            TransformerBlock.noise_router.requires_grad_(False)

class Transformer(nn.Module):
    """Stack of noise-conditioned MoDE Transformer blocks followed by final RMSNorm.

    Args:
        num_heads (int): Number of attention heads per block.
        hidden_dim (int): Feature dimension (D).
        num_blocks (int): Number of stacked Transformer blocks.
        causal (bool): Whether to apply causal attention masking.
        top_k (int): Number of experts selected per token (K).
        num_experts (int): Total number of experts per block (E).
        dropout (float): Dropout probability inside expert MLPs.
    """
    def __init__(self, num_heads=4, hidden_dim=128, num_blocks=2, causal=True, top_k=2, num_experts=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.causal=causal
        self.top_k = top_k
        self.num_experts = num_experts
        self.dropout = dropout

        self.TransformerBlocks = nn.ModuleList()
        
        for _ in range(num_blocks):
            self.TransformerBlocks.append(
                TransformerBlock(num_heads=self.num_heads, hidden_dim=self.hidden_dim, causal=self.causal, top_k = self.top_k, num_experts = self.num_experts, dropout = self.dropout)
            )

        self.rms_norm = RMSNorm(dim=self.hidden_dim, eps=1e-6)

    def forward(self, x, noise_level):
        """Run input tokens through all Transformer blocks and final RMSNorm.

        Args:
            x (torch.Tensor): Input token representations of shape (B, N, D).
            noise_level (torch.Tensor): Learned noise embedding of shape (B, 1, D)
                (not the raw noise level sigma).

        Returns:
            torch.Tensor: Final normalized representations of shape (B, N, D).
            torch.Tensor: Mean load-balancing loss across all blocks (scalar).
        """
        lb_loss_per_block = []

        for TransformerBlock in self.TransformerBlocks:
            x, lb_loss = TransformerBlock(x, noise_level)
            lb_loss_per_block.append(lb_loss)

        final_lb_loss = torch.stack(lb_loss_per_block).mean()
        y = self.rms_norm(x)
        
        return y, final_lb_loss

class TransformerBlock(nn.Module):
    """Single MoDE block combining noise-conditioned self-attention and sparse MoE.

    Args:
        num_heads (int): Number of attention heads.
        hidden_dim (int): Feature dimension (D).
        causal (bool): Whether to apply causal attention masking.
        top_k (int): Number of experts selected per token (K).
        num_experts (int): Total number of experts (E).
        dropout (float): Dropout probability inside expert MLPs.
    """
    def __init__(self, num_heads=4, hidden_dim=128, causal=True, top_k=2, num_experts=4, dropout=0.1):
        super().__init__()
        self.h = num_heads
        self.hidden_dim = hidden_dim
        self.causal = causal
        self.top_k = top_k
        self.num_experts = num_experts
        self.dropout = dropout

        # Multi-Head Self-Attention
        self.mha = MultiHeadSelfAttention(hidden_dim=self.hidden_dim, attn_heads=self.h, causal=self.causal)

        # RMS Norm
        self.rms_norm1 = RMSNorm(dim=self.hidden_dim, eps=1e-6)
        self.rms_norm2 = RMSNorm(dim=self.hidden_dim, eps=1e-6)

        # Noise Router
        self.noise_router = NoiseRouter(
            hidden_dim = self.hidden_dim,
            num_experts = self.num_experts,
            top_k = self.top_k
        )

        # Sparse Expert Layer
        self.experts = SparseExpertLayer(
            num_experts=self.num_experts,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim * 4,
            dropout = self.dropout,
            top_k = self.top_k
        )

    def forward(self, x, noise_embed):
        """Apply noise-conditioned self-attention followed by sparse MoE.

        Args:
            x (torch.Tensor): Input token representations of shape (B, N, D).
            noise_embed (torch.Tensor): Noise-conditioning embedding of shape (B, 1, D).

        Returns:
            torch.Tensor: Updated token representations of shape (B, N, D).
            torch.Tensor: Scalar auxiliary load-balancing loss.
        """
        # X: [B, N, D]
        # Noise-conditioned Self-Attention
        H = self.mha(self.rms_norm1(x) + noise_embed) + x
        U = self.rms_norm2(H)

        # Mixture-of-Experts
        _, _, router_mask, router_weights = self.noise_router(U, noise_embed)
        lb_loss = load_balancing_loss(router_mask, router_weights)
        Y = U + self.experts(U, router_weights, router_mask)

        return Y, lb_loss

class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with QK-Norm and optional causal masking.

    Args:
        hidden_dim (int): Input and output feature dimension (D).
        attn_heads (int): Number of attention heads (h).
        causal (bool): Whether to apply causal attention masking.
        attn_dropout (float): Dropout probability on attention weights.
    """
    def __init__(self, hidden_dim=128, attn_heads=4, causal=True, attn_dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.norm_dim = hidden_dim // attn_heads # normalization dimensions
        self.h = attn_heads
        self.attn_dropout = attn_dropout

        self.qkv_proj = nn.Linear(self.hidden_dim, self.hidden_dim * 3)
        self.softmax = nn.Softmax(dim=-1)
        self.causal = causal

        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        self.rmsnorm_q = RMSNorm(dim=self.norm_dim, eps=1e-6)
        self.rmsnorm_k = RMSNorm(dim=self.norm_dim, eps=1e-6)
        self.attn_dropout = nn.Dropout(p=self.attn_dropout)


    def forward(self, x):
        """Compute multi-head self-attention over input tokens.

        Args:
            x (torch.Tensor): Input tokens of shape (B, N, D).

        Returns:
            torch.Tensor: Attention output of shape (B, N, D).
        """

        B, N, D = x.shape[0], x.shape[1], x.shape[2]

        # Attention Causal Masking
        if self.causal:
            mask = torch.full((1, 1, N, N), fill_value=float("-inf"), device=x.device)
            mask = torch.triu(mask, diagonal=1)
        else:
            mask = torch.zeros((1, 1, N, N), device=x.device)

        # Project to Q, K, V
        x = self.qkv_proj(x)
        Q, K, V = torch.chunk(x, chunks=3, dim=-1)

        # Split across attention heads. [B, h, N, D // h]
        Q = Q.reshape(B, N, self.h, D // self.h).permute((0, 2, 1, 3))
        K = K.reshape(B, N, self.h, D // self.h).permute((0, 2, 1, 3))
        V = V.reshape(B, N, self.h, D // self.h).permute((0, 2, 1, 3))

        # QK-Norm to stabilize attention logits
        Q = self.rmsnorm_q(Q)
        K = self.rmsnorm_k(K)

        # Multi Head Self Attention
        attn_scores =  (Q @ K.transpose(-2, -1) / sqrt(D // self.h)) + mask # apply causal mask
        attn_weights = self.attn_dropout(self.softmax(attn_scores))
        z = attn_weights @ V

        # Concatenate heads:  [B, h, N, D // h] --> [B, N, h, D // h] --> [B, N, D]
        z = z.permute((0, 2, 1, 3)).reshape(B, N, D)

        o = self.out_proj(z)

        return o

class MLP(nn.Module):
    """Two-layer feed-forward network with GELU activation."""
    def __init__(self, embed_dim=128, hidden_dim=512):
        super().__init__()

        self.ffn1 = nn.Linear(embed_dim, hidden_dim)
        self.ffn2 = nn.Linear(hidden_dim, embed_dim)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.ffn2(self.gelu(self.ffn1(x)))

        return x

