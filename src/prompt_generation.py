
import torch

from gpt_model import GPTLanguageModel, stoi, itos, block_size


# -----------------------------
# 1. Configuration
# -----------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint_path = "results/gpt_model.pth"

max_new_tokens = 500
temperature = 0.8


# -----------------------------
# 2. Load Trained Model
# -----------------------------

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

model = GPTLanguageModel().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("GPT model loaded successfully!")
print("Device:", device)
print("Validation loss:", checkpoint["final_losses"]["val"])


# -----------------------------
# 3. Encoding and Decoding
# -----------------------------

def encode(text):
    unknown_chars = [ch for ch in text if ch not in stoi]

    if unknown_chars:
        raise ValueError(
            f"Characters not present in vocabulary: {unknown_chars}"
        )

    return [stoi[ch] for ch in text]


def decode(numbers):
    return "".join(itos[i] for i in numbers)


# -----------------------------
# 4. Prompt-Based Generation
# -----------------------------

def generate_from_prompt(prompt, max_new_tokens=500, temperature=0.8):

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    prompt_ids = encode(prompt)

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

    return decode(generated[0].tolist())


# -----------------------------
# 5. Test Multiple Prompts
# -----------------------------

prompts = [
    "ROMEO:",
    "KING:",
    "To be, or not to be"
]

for prompt in prompts:

    print("\n" + "=" * 50)
    print("PROMPT:", prompt)
    print("=" * 50)

    try:
        result = generate_from_prompt(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        print(result)

    except ValueError as error:
        print("Prompt error:", error)


# -----------------------------
# 6. Custom User Prompt
# -----------------------------

print("\n" + "=" * 50)
print("CUSTOM PROMPT GENERATION")
print("=" * 50)

user_prompt = input("Enter your prompt: ")

try:
    result = generate_from_prompt(
        user_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature
    )

    print("\nGenerated text:\n")
    print(result)

    with open(
        "results/custom_prompt_output.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(result)

    print("\nOutput saved successfully!")

except ValueError as error:
    print("Error:", error)
