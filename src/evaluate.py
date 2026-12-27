import math
import torch

# Actual losses from your Day 10 training results
train_loss = 1.9348845481872559
val_loss = 2.0237085819244385

# Calculate perplexity
train_perplexity = math.exp(train_loss)
val_perplexity = math.exp(val_loss)

# Calculate loss difference
loss_difference = val_loss - train_loss

print("===== MINI GPT EVALUATION =====")

print(f"Training Loss: {train_loss:.4f}")
print(f"Validation Loss: {val_loss:.4f}")

print(f"Training Perplexity: {train_perplexity:.4f}")
print(f"Validation Perplexity: {val_perplexity:.4f}")

print(f"Loss Difference: {loss_difference:.4f}")

print("\n===== MODEL ANALYSIS =====")

if val_loss > train_loss:
    print("Validation loss is higher than training loss.")
else:
    print("Training loss is higher than validation loss.")

if loss_difference > 0.5:
    print("Warning: Large loss gap. Possible overfitting.")
else:
    print("No large loss gap detected.")

print("\nEvaluation completed!")
