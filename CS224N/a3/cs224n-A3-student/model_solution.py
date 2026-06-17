"""
A bare-bones GPT-2 style transformer.
"""

import math
from typing import Dict

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from jaxtyping import Float, Int
from torch.nn.functional import softmax
from dataclasses import dataclass
from einops import rearrange
from transformers import GPT2LMHeadModel
import huggingface_hub

from utils import state_dict_converter


# TODO: Add in attention mask to the entire assignment
# TODO: Maybe add KV caching


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    n_layers: int
    context_length: int
    vocab_size: int


class CausalAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        # Using attention dim from attention is all you need
        assert config.d_model % config.n_heads == 0
        self.d_attention = int(config.d_model / config.n_heads)
        self.n_heads = config.n_heads

        self.W_k = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_q = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_v = nn.Linear(config.d_model, self.d_attention * config.n_heads)

        self.W_o = nn.Linear(self.d_attention * config.n_heads, config.d_model)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length)).view(
                1, 1, config.context_length, config.context_length
            ),
            persistent=False
        )

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        batch_size, seq_len, d_model = x.shape
        
        # 计算 Q, K, V
        Q = self.W_q(x)  # (batch, seq_len, n_heads * d_attention)
        K = self.W_k(x)  # (batch, seq_len, n_heads * d_attention)
        V = self.W_v(x)  # (batch, seq_len, n_heads * d_attention)
        
        # 分割成多头: (batch, n_heads, seq_len, d_attention)
        Q = rearrange(Q, 'b s (h d) -> b h s d', h=self.n_heads)
        K = rearrange(K, 'b s (h d) -> b h s d', h=self.n_heads)
        V = rearrange(V, 'b s (h d) -> b h s d', h=self.n_heads)
        
        # 计算注意力分数: (batch, n_heads, seq_len, seq_len)
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_attention)
        
        # 应用因果掩码
        attn_scores = attn_scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0, 
            float('-inf')
        )
        
        # Softmax 归一化
        attn_probs = softmax(attn_scores, dim=-1)
        
        # 加权求和: (batch, n_heads, seq_len, d_attention)
        output = attn_probs @ V
        
        # 合并多头: (batch, seq_len, n_heads * d_attention)
        output = rearrange(output, 'b h s d -> b s (h d)')
        
        # 输出投影
        output = self.W_o(output)
        
        return output



class GELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """

    def forward(self, x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))  # fmt: skip

class MLP(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model)
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model)
        self.gelu = GELU()

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x
        

class DecoderBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.mlp = MLP(config)
        self.attention = CausalAttention(config)
        self.pre_layer_norm = nn.LayerNorm(config.d_model)
        self.post_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        # 预层归一化 + 注意力 + 残差连接
        attn_output = self.attention(self.pre_layer_norm(x))
        x = x + attn_output
        
        # 后层归一化 + MLP + 残差连接
        mlp_output = self.mlp(self.post_layer_norm(x))
        x = x + mlp_output
        
        return x


class Transformer(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embeddings = nn.Embedding(config.context_length, config.d_model)
        self.backbone = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):

        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)

        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("W_o.weight") or pn.endswith("fc2.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * self.config.n_layers)
                )

    def forward(
        self, x: Int[Tensor, "batch_size seq_len"]
    ) -> Float[Tensor, "batch seq_len vocab_size"]:

        batch_size, seq_len = x.shape
        
        # 获取词嵌入和位置嵌入
        token_embeddings = self.embeddings(x)  # (batch, seq_len, d_model)
        position_ids = torch.arange(seq_len, device=x.device)
        position_embeddings = self.position_embeddings(position_ids)  # (seq_len, d_model)
        
        # 合并嵌入
        x = token_embeddings + position_embeddings  # (batch, seq_len, d_model)
        
        # 通过所有解码器块
        for block in self.backbone:
            x = block(x)
        
        # 最终层归一化
        x = self.final_layer_norm(x)
        
        # LM head 输出
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)
        
        return logits

    @torch.no_grad()
    def generate(
        self,
        x: Int[Tensor, "batch_size seq_len"],
        num_new_tokens: int,
    ) -> Int[Tensor, "batch_size seq_len+num_new_tokens"]:

        for _ in range(num_new_tokens):
            # 获取最后一个token的logits
            logits = self(x)  # (batch, seq_len, vocab_size)
            next_token_logits = logits[:, -1, :]  # (batch, vocab_size)
            
            # 贪婪解码：取概率最大的token
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (batch, 1)
            
            # 拼接新token
            x = torch.cat([x, next_token], dim=1)
        
        return x


    def get_loss_on_batch(
        self,
        input_ids: Int[Tensor, "batch_size seq_len"], 
    ) -> Float[Tensor, ""]:

        # 前向传播获取logits
        logits = self(input_ids)  # (batch, seq_len, vocab_size)
        
        # 目标是下一个token
        targets = input_ids[:, 1:]  # (batch, seq_len-1)
        logits = logits[:, :-1, :]  # (batch, seq_len-1, vocab_size)
        
        # 计算交叉熵损失
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),  # (batch * (seq_len-1), vocab_size)
            targets.reshape(-1),  # (batch * (seq_len-1),)
            reduction='mean'
        )
        
        return loss


    @classmethod
    def from_pretrained(cls):
        """
        We simply always load up the GPT-2 model
        """

        # Config for GPT-2
        config = ModelConfig(
            d_model=768,
            n_heads=12,
            n_layers=12,
            context_length=1024,
            vocab_size=50257,
        )

        model = cls(config)

        # Load weights from HuggingFace
        model_hf = GPT2LMHeadModel.from_pretrained("gpt2")
        converted_state_dict: Dict[str, Tensor] = state_dict_converter(model_hf.state_dict())

        model.load_state_dict(converted_state_dict)

        return model


if __name__ == "__main__":

    # Uncomment this if you are not logged in
    # huggingface_hub.login()
    
    model = Transformer.from_pretrained()
