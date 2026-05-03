# ♟️ Searchless Chess (Small-Scale Reproduction)

## 📌 Introduction
This project reproduces the *Searchless Chess* approach proposed by **Ruoss et al. (NeurIPS 2024)** at an academic scale (~10M parameters).

Unlike traditional chess engines such as **AlphaZero**, which rely on Monte Carlo Tree Search (MCTS), this project trains a **pure Transformer model** to play chess **without any search at inference time** — using only a **single forward pass**.

The training paradigm follows **Behavioral Cloning (BC)**, where the model learns to imitate the best moves provided by a strong oracle:
- ♟️ **Oracle**: Stockfish 16  
- 🎯 **Goal**: Predict the optimal move directly from board state  

---

## 📂 Project Structure
```
BTL/
├── train_searchless.ipynb # Training pipeline (Google Colab)
├── test_searchless.ipynb # Evaluation & inference
├── README.md # Project documentation
```


---

## 🧠 Model Architecture

| Feature              | Value |
|---------------------|------|
| Architecture        | Decoder-only Transformer (no causal mask) |
| Layers / Heads      | 8 / 8 |
| Embedding Dimension | 256 |
| Activation          | SwiGLU |
| Normalization       | Post-LayerNorm |
| Input               | Flattened FEN (77 tokens) |
| Output              | 1,968 UCI move classes |
| Parameters          | ~10 million |

---

## 📊 Training Data

- **Dataset**: ChessBench (DeepMind)
- **Source**: ~10 million Lichess games (Feb 2023)
- **Oracle**: Stockfish 16 (50ms per move)
- **Total Positions**: ~530 million
- **Storage**: ~34GB (compressed BC format)

### 🎯 Task
Supervised learning: State (FEN) → best move (from Stockfish)



---

## ⚙️ Training Configuration

| Hyperparameter     | Value |
|-------------------|------|
| Optimizer         | AdamW |
| Learning Rate     | 1e-4 |
| Batch Size        | 128 |
| Training Steps    | 100,000 |
| EMA Decay         | 0.999 |
| Checkpointing     | Every 1,000 steps |
| Framework         | JAX + Haiku + Optax |
| Environment       | Google Colab (T4 / A100) |
| Logging           | Weights & Biases (W&B) |

---

## 📈 Experimental Results

- **Top-1 Action Accuracy**: ~36% (vs Stockfish)
- **Estimated Strength**: ~900–1000 Elo  

### 🧩 Puzzle Performance
- Strong performance on **600–1000 Elo puzzles**
- Significant drop above **1500 Elo**
- Limitation due to **absence of search**

---

## ⚠️ Limitations

- ❌ No search → struggles with deep tactical sequences  
- ❌ Cannot verify long variations  
- ❌ Limited by FEN (no historical context)

---

## 📚 References

- **Ruoss et al. (2024)**  
  *Grandmaster-level chess without search*  
  https://arxiv.org/abs/2402.04494  

- **Silver et al. (2018)**  
  *AlphaZero* — reinforcement learning with self-play  

- **Vaswani et al. (2017)**  
  *Attention Is All You Need*  

---

## 🚀 Key Insight

> A sufficiently trained Transformer can approximate search behavior  
> by compressing planning into its parameters —  
> enabling **instant decision-making without explicit search**.

---

## 👨‍💻 Author

Reproduction project for academic study (Deep Learning / AI).

