
import torch
import torch.nn as nn
import torch.nn.functional as F


# Hyperparameters
batch_size = 4
block_size = 8
n_embd = 32
head_size = 16


# Self-Attention Head
class SelfAttentionHead(nn.Module):

    def __init__(self, n_embd, head_size):
        super().__init__()

        # Query, Key and Value projections
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):

        B, T, C = x.shape

        # Create Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Calculate attention scores
        attention_scores = q @ k.transpose(-2, -1)

        # Scale attention scores
        attention_scores = attention_scores * (k.shape[-1] ** -0.5)

        # Convert scores into probabilities
        attention_weights = F.softmax(attention_scores, dim=-1)

        # Weighted sum of values
        output = attention_weights @ v

        return output, attention_weights


# Main program
if __name__ == "__main__":

    # Dummy input representing embeddings
    x = torch.randn(batch_size, block_size, n_embd)

    print("Input shape:", x.shape)

    # Create attention head
    attention = SelfAttentionHead(n_embd, head_size)

    # Forward pass
    output, weights = attention(x)

    print("Query shape:", attention.query(x).shape)
    print("Key shape:", attention.key(x).shape)
    print("Value shape:", attention.value(x).shape)

    print("Attention weights shape:", weights.shape)
    print("Output shape:", output.shape)

    print("\nAttention weights:")
    print(weights[0])
