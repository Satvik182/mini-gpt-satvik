# Mini GPT — Character-Level Language Model

A small GPT-style language model built from scratch using **PyTorch**, inspired by Andrej Karpathy's *Let's Build GPT: From Scratch*.

## Features
- Character-level tokenization
- Bigram language model baseline
- Self-attention with causal masking
- Multi-head self-attention
- Transformer blocks with FeedForward layers
- Training and validation loss evaluation
- Temperature-based and prompt-based text generation

## Tech Stack
Python · PyTorch · Tiny Shakespeare Dataset

## Project Structure
```text
mini-gpt-satvik/
├── data/
│   └── input.txt
├── results/
├── src/
│   ├── data_loader.py
│   ├── bigram.py
│   ├── self_attention.py
│   ├── causal_attention.py
│   ├── multi_head_attention.py
│   ├── transformer_block.py
│   ├── gpt_model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── generate_gpt.py
│   └── prompt_generation.py
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/Satvik182/mini-gpt-satvik.git
cd mini-gpt-satvik

python -m venv venv
source venv/Scripts/activate  # Windows Git Bash

pip install -r requirements.txt
```

Download the Tiny Shakespeare dataset:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/input.txt
```

## Run

Train the model:

```bash
python src/train.py
```

Evaluate:

```bash
python src/evaluate.py
```

Generate text:

```bash
python src/generate_gpt.py
```

Test custom prompts:

```bash
python src/prompt_generation.py
```

## Testing Prompts

Try these prompts when running `prompt_generation.py`:

```text
ROMEO:
KING:
To be, or not to be
JULIET:
What is love?
```

**Note:** This is a character-level next-text prediction model, not an instruction-following chatbot. It continues the supplied text rather than answering questions.

## Evaluation Results

| Metric | Result |
|---|---:|
| Training Loss | 1.9349 |
| Validation Loss | 2.0237 |
| Training Perplexity | 6.9232 |
| Validation Perplexity | 7.5663 |

## Learning Outcomes
- Understanding GPT and Transformer architecture
- Implementing causal self-attention
- Training neural language models with PyTorch
- Exploring text generation and sampling temperature

## Credits
Inspired by **Andrej Karpathy's** *Let's Build GPT: From Scratch, in Code, Spelled Out*.

Dataset: [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
