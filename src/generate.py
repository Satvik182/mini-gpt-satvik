
import torch

from bigram import BigramLanguageModel


# Load trained checkpoint
checkpoint = torch.load(
    "results/bigram_model.pth",
    map_location="cpu",
    weights_only=False
)

# Retrieve vocabulary
chars = checkpoint["chars"]
vocab_size = checkpoint["vocab_size"]

# Create mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# Retrieve model configuration
config = checkpoint["config"]

# Create model
model = BigramLanguageModel(vocab_size)

# Load trained parameters
model.load_state_dict(checkpoint["model_state_dict"])

# Set evaluation mode
model.eval()

# Starting character
start_id = stoi.get("\n", 0)

context = torch.tensor([[start_id]], dtype=torch.long)

# Generate text
with torch.no_grad():
    generated = model.generate(
        context,
        max_new_tokens=500
    )

# Convert numerical IDs into text
generated_text = ''.join(
    itos[int(i)] for i in generated[0].tolist()
)

print("\nGenerated text:\n")
print(generated_text)

# Save output
with open(
    "results/bigram_generated_separate.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(generated_text)

print("\nGenerated text saved successfully!")
