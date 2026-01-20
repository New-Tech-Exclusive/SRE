# Sparse Reasoning Engine (SRE)

A modular AI architecture based on sparse reasoning principles, featuring specialized components for routing, critique, generation, and reasoning.

## Architecture

The SRE consists of the following components:

- **Encoder**: BPE tokenization (tiktoken) + Local Attention Transformer
- **Router**: Intent and task classification
- **Expert Critics**: Discriminators for correctness and structure
- **LangNodes**: GPT-style transformer decoder for text generation
- **Reasoning Node**: Multi-aspect evaluator (completeness, coherence, correctness)
- **Decoder**: Output formatting and validation

## Installation

```bash
# Install dependencies
pip install torch tiktoken tqdm

# Optional: Install tiktoken for real BPE tokenization
# If not available, falls back to char-level tokenizer
```

## Quick Start

### 1. Train All Components

```bash
# Full training (10 epochs each)
python train_all.py

# Quick training (2 epochs each)
python train_all.py --quick

# Custom epochs per component
python train_all.py --epochs-router 15 --epochs-langnode 20
```

### 2. Train Individual Components

```bash
# Train router
python sre/training/train_router.py

# Train expert critics
python sre/training/train_experts.py

# Train language generator
python sre/training/train_langnodes.py

# Train reasoning node
python sre/training/train_reasoning.py
```

### 3. Chat Interface

```bash
python sre/chat.py
```

Commands in chat:
- `verbose` - Toggle verbose mode (shows iterations, scores, validation)
- `exit` or `quit` - Exit chat

## Project Structure

```
ai/
├── sre/
│   ├── encoder.py          # Encoder with local attention
│   ├── router.py           # Intent/task router
│   ├── critics.py          # Expert critics
│   ├── lang_nodes.py       # GPT-style generator
│   ├── reasoning_node.py   # Reasoning evaluator
│   ├── decoder.py          # Output decoder
│   ├── engine.py           # Main SRE engine
│   ├── constraints.py      # Constraint pack
│   ├── chat.py             # Chat interface
│   ├── datasets/           # Real datasets
│   │   ├── router_data.py
│   │   ├── expert_data.py
│   │   ├── generation_data.py
│   │   └── reasoning_data.py
│   └── training/           # Training scripts
│       ├── train_router.py
│       ├── train_experts.py
│       ├── train_langnodes.py
│       └── train_reasoning.py
├── train_all.py            # Master training script
├── checkpoints/            # Saved models
└── arch_diagram.md         # Architecture diagram
```

## Training Details

### Router
- **Loss**: Cross-Entropy
- **Task**: Classify intent (5 categories) and task type (3 types)
- **Dataset**: 2000 synthetic task classification examples

### Expert Critics
- **Loss**: Margin Ranking Loss (contrastive)
- **Task**: Discriminate between correct and incorrect answers
- **Dataset**: 2000 Q&A pairs with correct/incorrect answers

### LangNodes
- **Loss**: Next-Token Prediction + Constraint Penalty
- **Task**: Generate text while respecting constraints
- **Dataset**: 2000 prompt-completion pairs with constraints

### Reasoning Node
- **Loss**: Binary Cross-Entropy
- **Task**: Determine if output is complete/terminal
- **Dataset**: 2000 complete/incomplete reasoning chains

## Features

- ✅ Real BPE tokenization (tiktoken)
- ✅ Local attention mechanism
- ✅ Iterative refinement loop
- ✅ Constraint-based generation
- ✅ Multi-aspect reasoning evaluation
- ✅ Comprehensive validation
- ✅ Real datasets (no stubs)
- ✅ Full training pipeline
- ✅ Interactive chat interface

## License

MIT
