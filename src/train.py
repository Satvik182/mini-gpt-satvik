
import os
import torch

from gpt_model import (
    GPTLanguageModel,
    vocab_size,
    chars,
    itos,
    block_size
)

from data_loader import get_batch


# -----------------------------
# 1. Hyperparameters
# -----------------------------

batch_size = 32
max_iters = 5000

eval_interval = 500
eval_iters = 100

learning_rate = 0.001

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)


# -----------------------------
# 2. Create Results Folder
# -----------------------------

os.makedirs("results", exist_ok=True)


# -----------------------------
# 3. Evaluation Function
# -----------------------------

@torch.no_grad()
def estimate_loss(model):

    results = {}

    model.eval()

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            X = X.to(device)
            Y = Y.to(device)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# -----------------------------
# 4. Initialize GPT
# -----------------------------

model = GPTLanguageModel().to(device)

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# -----------------------------
# 5. Optimizer
# -----------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# -----------------------------
# 6. Training Loop
# -----------------------------

print("\nStarting GPT training...\n")

for iteration in range(max_iters):

    # Evaluate model periodically
    if iteration % eval_interval == 0:

        losses = estimate_loss(model)

        print(
            f"Step {iteration}: "
            f"Train Loss: {losses['train']:.4f}, "
            f"Val Loss: {losses['val']:.4f}"
        )

    # Get training batch
    X, Y = get_batch("train")

    X = X.to(device)
    Y = Y.to(device)

    # Forward pass
    logits, loss = model(X, Y)

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()


# -----------------------------
# 7. Final Evaluation
# -----------------------------

final_losses = estimate_loss(model)

print("\nTraining completed!")

print("Final Train Loss:", final_losses["train"])
print("Final Validation Loss:", final_losses["val"])


# -----------------------------
# 8. Save Trained Model
# -----------------------------

checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocab_size": vocab_size,
    "chars": chars,
    "config": {
        "batch_size": batch_size,
        "block_size": block_size,
        "max_iters": max_iters,
        "learning_rate": learning_rate
    },
    "final_losses": final_losses
}

torch.save(
    checkpoint,
    "results/gpt_model.pth"
)

print("\nTrained model saved successfully!")


# -----------------------------
# 9. Generate Sample Text
# -----------------------------

model.eval()

start_id = 0

context = torch.tensor(
    [[start_id]],
    dtype=torch.long,
    device=device
)

with torch.no_grad():

    generated = model.generate(
        context,
        max_new_tokens=500
    )

generated_text = "".join(
    itos[int(i)] for i in generated[0].tolist()
)

print("\nGenerated Shakespeare-style text:\n")
print(generated_text)


# -----------------------------
# 10. Save Results
# -----------------------------

with open(
    "results/gpt_generated.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(generated_text)


with open(
    "results/gpt_loss.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Train Loss: {final_losses['train']}\n")
    file.write(f"Validation Loss: {final_losses['val']}\n")

print("\nTraining results saved in results/")
