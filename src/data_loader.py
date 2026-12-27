
import torch

# ==========================================
# 1. READ THE DATASET
# ==========================================

with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Total characters:", len(text))


# ==========================================
# 2. CREATE CHARACTER VOCABULARY
# ==========================================

chars = sorted(list(set(text)))

vocab_size = len(chars)

print("Vocabulary size:", vocab_size)
print("Characters:", chars)


# ==========================================
# 3. CREATE ENCODING AND DECODING MAPPINGS
# ==========================================

# Character to integer
stoi = {ch: i for i, ch in enumerate(chars)}

# Integer to character
itos = {i: ch for i, ch in enumerate(chars)}


# ==========================================
# 4. ENCODE AND DECODE FUNCTIONS
# ==========================================

def encode(text):
    return [stoi[ch] for ch in text]


def decode(numbers):
    return ''.join([itos[i] for i in numbers])


# Test encoding and decoding
sample = "Hello!"

encoded = encode(sample)
decoded = decode(encoded)

print("\nOriginal text:", sample)
print("Encoded text:", encoded)
print("Decoded text:", decoded)


# ==========================================
# 5. CONVERT DATA INTO PYTORCH TENSOR
# ==========================================

data = torch.tensor(encode(text), dtype=torch.long)

print("\nDataset tensor shape:", data.shape)


# ==========================================
# 6. SPLIT INTO TRAINING AND VALIDATION DATA
# ==========================================

split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print("\nTraining data size:", len(train_data))
print("Validation data size:", len(val_data))


# ==========================================
# 7. BATCH CONFIGURATION
# ==========================================

batch_size = 32
block_size = 64


# ==========================================
# 8. GET BATCH FUNCTION
# ==========================================

def get_batch(split):

    # Select training or validation data
    data = train_data if split == "train" else val_data

    # Generate random starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Create input sequences
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    # Create target sequences (one position ahead)
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y


# ==========================================
# 9. TEST THE BATCH FUNCTION
# ==========================================

xb, yb = get_batch("train")

print("\nInput batch shape:", xb.shape)
print("Target batch shape:", yb.shape)

print("\nFirst input sequence:")
print(decode(xb[0].tolist()))

print("\nFirst target sequence:")
print(decode(yb[0].tolist()))
