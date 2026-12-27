
import torch
from gpt_model import GPTLanguageModel, itos, stoi

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained checkpoint
checkpoint = torch.load(
    "results/gpt_model.pth",
    map_location=device,
    weights_only=False
)

# Recreate model and load trained weights
model = GPTLanguageModel().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Trained GPT model loaded successfully!")
print("Device:", device)
print("Training results:", checkpoint["final_losses"])

# Start with newline character if available
start_id = stoi.get("\n", 0)
context = torch.tensor([[start_id]], dtype=torch.long, device=device)

# Generate text at different temperatures
temperatures = [0.5, 0.8, 1.2]

for temperature in temperatures:
    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=1000,
            temperature=temperature
        )

    generated_text = "".join(
        itos[int(i)] for i in generated[0].tolist()
    )

    print(f"\n{'=' * 20}")
    print(f"TEMPERATURE: {temperature}")
    print(f"{'=' * 20}")
    print(generated_text)

    # Save generated output
    with open(
        f"results/generated_temp_{temperature}.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(generated_text)

print("\nAll generation samples saved successfully!")
