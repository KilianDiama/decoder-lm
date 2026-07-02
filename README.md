README — Modern Causal Decoder LM (RoPE NTK, FlashAttention, KV‑Cache, PPO)
Overview
This repository provides a modern, production‑grade implementation of a causal decoder language model, inspired by architectures such as LLaMA‑2/3, Mistral, GPT‑J, and optimized for efficient training, fast inference, and reinforcement learning (RL) fine‑tuning.

The codebase includes:

A full transformer decoder with RoPE NTK‑scaled rotary embeddings

A paged KV‑cache with O(1) indexing and sliding‑window support

FlashAttention‑compatible attention wrapper

RMSNorm + SwiGLU feed‑forward layers (LLaMA‑style)

A complete PPO / REINFORCE implementation for RLHF‑like training

A modular, clean, and extensible architecture suitable for research and production

This project is ideal for anyone building custom LLMs, experimenting with efficient inference, or implementing RLHF / PPO pipelines.

Key Features
Modern Transformer Architecture
Causal decoder‑only model

Parallel residual connections (attention + MLP)

RMSNorm for stability

SwiGLU feed‑forward layers with LLaMA scaling

Advanced Rotary Embeddings
NTK‑scaled RoPE inspired by LLaMA‑2/3

Logarithmic position scaling for long‑context stability

Efficient chunk‑based rotary cache generation

High‑Performance KV‑Cache
Paged KV‑cache with:

O(1) logical indexing

Sliding window truncation

Contiguous output for FlashAttention

BF16‑aware storage

FlashAttention‑Ready Attention
Uses PyTorch’s scaled_dot_product_attention

Supports explicit causal masking

BF16‑safe additive mask

Reinforcement Learning Support
Full PPO / REINFORCE training step

GAE (Generalized Advantage Estimation)

Clipped policy and value losses

KL penalty + entropy regularization

Bootstrap returns for stability

Clean, Modular Design
Easy to extend

Suitable for research, experimentation, and production

Clear separation of concerns

Deterministic and reproducible

Why This Project Matters
Modern LLMs require:

Efficient inference (paged KV‑cache, FlashAttention)

Long‑context stability (NTK‑scaled RoPE)

Stable training (RMSNorm, SwiGLU)

RL fine‑tuning (PPO, KL, entropy, GAE)

Modularity for rapid experimentation

This repository provides all of these components in a minimal, readable, and production‑grade implementation, making it a powerful foundation for:

Custom LLM research

RLHF pipelines

Efficient inference engines

Educational purposes

Prototyping new architectures

Architecture Overview
1. Token Embeddings
Standard embedding layer with optional dropout.

2. Transformer Layers
Each layer includes:

QKV projection

Rotary embeddings (NTK‑scaled)

FlashAttention‑compatible attention

SwiGLU feed‑forward network

Parallel residual connections

RMSNorm

3. KV‑Cache
Efficient paged cache:

Pre‑allocated memory

Sliding window

Wrap‑around indexing

Contiguous output

4. Output Head
Linear projection to vocabulary logits (FP32 for stability).

5. Value Head (RL)
Single linear layer producing scalar values for PPO.

Usage
Forward Pass
python
model = CausalDecoderLM(vocab_size=32000)
input_ids = torch.randint(0, 32000, (1, 128))
logits, kv_caches = model(input_ids)
Incremental Generation
python
kv = model.init_kv_caches(batch_size=1, device=device)
logits, kv = model(input_ids[:, :1], kv)
logits, kv = model(input_ids[:, 1:2], kv)
PPO Training Step
python
loss, advantages = reinforce_step(
    logprobs, old_logprobs, values, rewards, mask
)
loss.backward()
Installation
bash
pip install torch
No external dependencies required.

Project Structure
Code
├── model.py               # Main model implementation
├── rope.py                # NTK-scaled RoPE utilities
├── kv_cache.py            # Paged KV-cache
├── attention.py           # FlashAttention wrapper
├── ppo.py                 # PPO / REINFORCE implementation
└── README.md              # You are here
Roadmap
Triton fused kernels

FP8 / INT4 quantization

Speculative decoding

Multi‑query attention

Multi‑tensor KV‑cache (vLLM‑style)

License
MIT License — free for commercial and research use.

Contributing
Pull requests are welcome.
Feel free to open issues for questions, improvements, or feature requests.
