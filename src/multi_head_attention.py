
import torch
import torch.nn as nn
import torch.nn.functional as F


# Hyperparameters
batch_size = 4
block_size = 8
n_embd = 32
num_heads = 4
head_size = n_embd // num_heads


# One Causal Attention Head
class CausalSelfAttentionHead(nn.Module):

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Attention scores
        scores = q @ k.transpose(-2, -1)

        scores = scores * (k.shape[-1] ** -0.5)

        # Causal masking
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ v

        return output


# Multiple Attention Heads
class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()

        head_size = n_embd // num_heads

        # Create multiple attention heads
        self.heads = nn.ModuleList([
            CausalSelfAttentionHead(
                n_embd,
                head_size,
                block_size
            )
            for _ in range(num_heads)
        ])

        # Combine all head outputs
        self.projection = nn.Linear(n_embd, n_embd)

    def forward(self, x):

        # Run all heads in parallel
        head_outputs = [head(x) for head in self.heads]

        # Concatenate outputs
        combined = torch.cat(head_outputs, dim=-1)

        # Final projection
        output = self.projection(combined)

        return output


# Testing
if __name__ == "__main__":

    x = torch.randn(batch_size, block_size, n_embd)

    print("Input shape:", x.shape)

    model = MultiHeadAttention(
        n_embd,
        num_heads,
        block_size
    )

    output = model(x)

    print("Number of heads:", num_heads)
    print("Head size:", head_size)
    print("Output shape:", output.shape)

    print("\nMulti-Head Attention working successfully!")
