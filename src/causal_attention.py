
import torch
import torch.nn as nn
import torch.nn.functional as F


# Hyperparameters
batch_size = 4
block_size = 8
n_embd = 32
head_size = 16


class CausalSelfAttention(nn.Module):

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        # Query, Key and Value layers
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Lower triangular mask
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        # Scale attention scores
        scores = scores * (head_size ** -0.5)

        # Block future tokens
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        weights = F.softmax(scores, dim=-1)

        # Weighted sum of values
        output = weights @ v

        return output, weights


# Testing
if __name__ == "__main__":

    # Dummy input
    x = torch.randn(batch_size, block_size, n_embd)

    print("Input shape:", x.shape)

    # Create causal attention
    attention = CausalSelfAttention(
        n_embd,
        head_size,
        block_size
    )

    # Forward pass
    output, weights = attention(x)

    print("Output shape:", output.shape)
    print("Attention weights shape:", weights.shape)

    print("\nAttention matrix for first sequence:")
    print(weights[0])

    # Check future tokens are blocked
    future_weights = torch.triu(weights, diagonal=1)

    print(
        "\nFuture token weights are zero:",
        torch.all(future_weights == 0).item()
    )
