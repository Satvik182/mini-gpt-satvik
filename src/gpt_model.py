
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_block import TransformerBlock


# -----------------------------
# 1. Hyperparameters
# -----------------------------

batch_size = 32
block_size = 64

n_embd = 32
num_heads = 4
num_layers = 2

dropout = 0.1


# -----------------------------
# 2. Load Character Vocabulary
# -----------------------------

with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


# -----------------------------
# 3. GPT Language Model
# -----------------------------

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Character embeddings
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # Position embeddings
        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd,
                    num_heads,
                    block_size
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.ln_f = nn.LayerNorm(n_embd)

        # Final prediction layer
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # Token embeddings
        token_embeddings = self.token_embedding_table(idx)

        # Position embeddings
        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = self.position_embedding_table(
            positions
        )

        # Combine token and position information
        x = token_embeddings + position_embeddings

        x = self.dropout(x)

        # Pass through Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.ln_f(x)

        # Generate logits
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            # Flatten only for loss calculation
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)

            loss = F.cross_entropy(
                logits_flat,
                targets_flat
            )

        return logits, loss

    # -----------------------------
    # 4. Text Generation
    # -----------------------------

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be greater than 0"
            )

        for _ in range(max_new_tokens):

            # Keep only the latest context
            idx_cond = idx[:, -block_size:]

            # Get predictions
            logits, loss = self(idx_cond)

            # Last character predictions
            logits = logits[:, -1, :]

            # Adjust randomness using temperature
            logits = logits / temperature

            # Convert logits into probabilities
            probabilities = F.softmax(
                logits,
                dim=-1
            )

            # Sample next character
            idx_next = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Add new character
            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx


# -----------------------------
# 5. Test GPT Architecture
# -----------------------------

if __name__ == "__main__":

    print("Vocabulary size:", vocab_size)

    # Create model
    model = GPTLanguageModel()

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Create dummy input
    x = torch.randint(
        0,
        vocab_size,
        (batch_size, block_size)
    )

    # Create dummy targets
    y = torch.randint(
        0,
        vocab_size,
        (batch_size, block_size)
    )

    # Forward pass
    logits, loss = model(x, y)

    print("\nInput shape:", x.shape)
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    # Test generation
    context = torch.zeros(
        (1, 1),
        dtype=torch.long
    )

    generated = model.generate(
        context,
        max_new_tokens=100,
        temperature=0.8
    )

    generated_text = "".join(
        itos[int(i)] for i in generated[0].tolist()
    )

    print("\nGenerated text:")
    print(generated_text)

    print("\nGPT architecture working successfully!")
