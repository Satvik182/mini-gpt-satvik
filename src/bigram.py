
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_loader import chars, vocab_size, itos, get_batch


# -----------------------------
# 1. Hyperparameters
# -----------------------------

batch_size = 32
block_size = 64

max_iters = 3000
eval_interval = 300
eval_iters = 100

learning_rate = 0.001


# -----------------------------
# 2. Bigram Language Model
# -----------------------------

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Each character predicts the next character
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # Convert character IDs into logits
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            # Flatten logits and targets for cross entropy
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Get predictions
            logits, loss = self(idx)

            # Take predictions from the last position
            logits = logits[:, -1, :]

            # Convert logits into probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Sample the next character
            idx_next = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Add new character to the sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# -----------------------------
# 3. Evaluate Model
# -----------------------------

@torch.no_grad()
def estimate_loss(model):

    results = {}

    model.eval()

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# -----------------------------
# 4. Training Function
# -----------------------------

def main():

    # Create model
    model = BigramLanguageModel(vocab_size)

    print("Model parameters:",
          sum(p.numel() for p in model.parameters()))

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    print("\nStarting training...\n")

    # Training loop
    for iteration in range(max_iters):

        # Evaluate periodically
        if iteration % eval_interval == 0:

            losses = estimate_loss(model)

            print(
                f"Step {iteration}: "
                f"Train Loss: {losses['train']:.4f}, "
                f"Val Loss: {losses['val']:.4f}"
            )

        # Get training batch
        xb, yb = get_batch("train")

        # Forward pass
        logits, loss = model(xb, yb)

        # Reset gradients
        optimizer.zero_grad(set_to_none=True)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

    # Final evaluation
    final_losses = estimate_loss(model)

    print("\nTraining completed!")
    print("Final Train Loss:", final_losses["train"])
    print("Final Validation Loss:", final_losses["val"])

    # -----------------------------
    # 5. Save Model Checkpoint
    # -----------------------------

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "chars": chars,
        "config": {
            "batch_size": batch_size,
            "block_size": block_size,
            "learning_rate": learning_rate,
            "max_iters": max_iters
        },
        "final_losses": final_losses
    }

    torch.save(
        checkpoint,
        "results/bigram_model.pth"
    )

    print("\nModel saved successfully!")

    # -----------------------------
    # 6. Generate Text
    # -----------------------------

    context = torch.zeros((1, 1), dtype=torch.long)

    with torch.no_grad():

        generated = model.generate(
            context,
            max_new_tokens=500
        )

    generated_text = "".join(
        itos[int(i)] for i in generated[0].tolist()
    )

    print("\nGenerated Text:\n")
    print(generated_text)

    # Save generated text
    with open(
        "results/bigram_generated.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(generated_text)

    # Save loss results
    with open(
        "results/bigram_loss.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"Train Loss: {final_losses['train']}\n")
        file.write(f"Validation Loss: {final_losses['val']}\n")

    print("\nGenerated text and loss saved in results/")


# -----------------------------
# 7. Run Program
# -----------------------------

if __name__ == "__main__":
    main()
