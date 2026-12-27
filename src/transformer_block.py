
import torch
import torch.nn as nn
import torch.nn.functional as F

from multi_head_attention import MultiHeadAttention


# Hyperparameters
batch_size = 4
block_size = 8
n_embd = 32
num_heads = 4


# -----------------------------
# 1. Feed Forward Network
# -----------------------------

class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()

        self.network = nn.Sequential(

            # Expand embedding dimension
            nn.Linear(n_embd, 4 * n_embd),

            # Activation function
            nn.ReLU(),

            # Project back to original dimension
            nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        return self.network(x)


# -----------------------------
# 2. Transformer Block
# -----------------------------

class TransformerBlock(nn.Module):

    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()

        # Multi-Head Attention
        self.attention = MultiHeadAttention(
            n_embd,
            num_heads,
            block_size
        )

        # Feed Forward Network
        self.feed_forward = FeedForward(n_embd)

        # Layer Normalization
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # Attention + Residual Connection
        x = x + self.attention(self.ln1(x))

        # Feed Forward + Residual Connection
        x = x + self.feed_forward(self.ln2(x))

        return x


# -----------------------------
# 3. Testing
# -----------------------------

if __name__ == "__main__":

    x = torch.randn(batch_size, block_size, n_embd)

    print("Input shape:", x.shape)

    model = TransformerBlock(
        n_embd,
        num_heads,
        block_size
    )

    output = model(x)

    print("Output shape:", output.shape)

    print("\nTransformer Block working successfully!")
