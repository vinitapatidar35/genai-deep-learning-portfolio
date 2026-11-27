# Week 7: Sequence Models (RNN, BPTT, LSTM, GRU)

> **Week map (updated).** The portal list for Week 7 is: sequence modeling, mathematical modeling of sequences, language modelling, recurrent neural networks and the vanilla RNN demo (the study page adds time-series forecasting and a stock-price pipeline). LSTM and GRU are Week 8 on the portal; they stay in this file because Quiz 2 mixes them with RNNs, and the Week 8 notes repeat them. Weeks 9 to 12 may still be mapped differently on the portal; if so, move topics between chapters, nothing here needs rewriting.

**How to use these notes:** Weeks 1 to 6 handled data of fixed size (a vector or an image). Text, speech and time series are **sequences**: the length varies and the order matters. This week is the first model that reads a sequence one step at a time (the RNN), why it struggles (vanishing gradients) and the two fixes (LSTM and GRU). The exam loves three things here: **parameter counts, tensor shapes and the vanishing-gradient reasoning**. **Appendix A** maps every lecture (7.1 to 7.7) to the part that covers it, **Appendix B** adds what was missing (Markov models and n-grams, language-model details, temperature sampling, the vanilla RNN demo, time-series forecasting, the stock-price pipeline), and **Appendix C lists the exam traps** from the Quiz 2 papers.

---

## Part 1. Why sequences need a new model

- A sentence has a variable number of words, and "dog bites man" is not "man bites dog". An MLP needs a fixed input size and ignores order; a CNN sees only a small local window.
- We want a model that (1) accepts **any length**, (2) uses the **same weights at every position** (like a CNN's filter, but over time), and (3) keeps a **memory** of what it has read so far.

Typical tasks:

| Type | Input to output | Example |
|---|---|---|
| Many-to-one | sequence to one label | sentiment of a review, stock: past 60 days to tomorrow's price |
| One-to-many | one input to a sequence | image captioning |
| Many-to-many (same length) | one output per step | tagging each word |
| Many-to-many (different length) | encoder-decoder | translation (Week 8) |
| Language model | predict the next token at every step | auto-complete |

---

## Part 2. The recurrent neural network (RNN)

At each time step t the RNN reads the input x_t and its previous **hidden state** h_{t−1} (its memory), and produces a new hidden state:

```
h_t = tanh( W_xh x_t + W_hh h_{t−1} + b_h )
y_t = W_hy h_t + b_y                          (optional output at each step)
```
- **h_0** is usually zeros.
- **Weight sharing:** the *same* W_xh, W_hh, b_h are used at every time step. Unrolled in time, an RNN looks like a very deep network whose layers all share weights.
- Therefore **the number of parameters does not depend on the sequence length.** A 10-word and a 1000-word sentence use exactly the same parameters.
- The hidden state h_t depends on the current input **and** the previous hidden state, so it depends (indirectly) on the whole past.

### 2.1 Counting parameters
Let d = input size, h = hidden size, o = output size.

**Textbook count (one bias per layer):**
```
recurrent layer:  W_xh (h×d) + W_hh (h×h) + b_h (h)  =  h(d + h) + h
output layer:     W_hy (o×h) + b_y (o)               =  o·h + o
```
Example: words as vectors of size 6, hidden 4, output 5: (4×6 + 4×4 + 4) + (5×4 + 5) = 44 + 25 = **69**.

**PyTorch `nn.RNN` count (two bias vectors, b_ih and b_hh):**
```
nn.RNN(d, h) parameters = h·d + h·h + h + h  =  h(d + h) + 2h
```
Example: `nn.RNN(10, 20)` has 20×10 + 20×20 + 20 + 20 = **640** parameters.

**Rule for the exam:** if the question shows PyTorch code, count with PyTorch's two biases. If it describes the maths with "W_h x + U h + b" and a single bias, count one bias. Read what the question gives you.

### 2.2 Shapes in PyTorch
```python
rnn = nn.RNN(input_size=5, hidden_size=128, batch_first=True)
x = torch.randn(32, 60, 5)            # (batch, seq_len, features)  because batch_first=True
out, h_n = rnn(x)
out.shape    # (32, 60, 128)  hidden state at EVERY time step
h_n.shape    # (1, 32, 128)   (num_layers, batch, hidden): hidden state at the LAST step only
```
- Without `batch_first=True` the layout is **(seq_len, batch, features)**.
- `out[:, -1, :]` equals `h_n[-1]` for a single-direction RNN.
- For many-to-one prediction (stock price): take the last hidden state and pass it through `nn.Linear(128, 1)`.
- A decoder-style hidden state for a batch of 32 with hidden size 64 has shape **(32, 64)**, not (64, 32) and not including the vocabulary or context length.

---

## Part 3. Training an RNN: backpropagation through time (BPTT)

Training is ordinary backprop on the **unrolled** network: run forward over all T steps, add up the loss at each step, then backpropagate from step T back to step 1. Because the weights are shared, the gradient of W_hh is the **sum of its contributions from every time step**.

### 3.1 Truncated BPTT
For very long sequences, backpropagating through everything is too costly. **Truncated BPTT with window k:** split the sequence into chunks of k steps. The **forward pass still carries the hidden state across the whole sequence** (memory is not reset), but gradients are cut after k steps (the hidden state is `detach()`ed at chunk borders). So:
- Forward memory is **not** limited to k steps; only the gradient flow is.
- It lowers memory use and cost, and it limits (but does **not** eliminate) vanishing gradients.

---

## Part 4. Vanishing and exploding gradients

Backprop through T steps multiplies T Jacobians: ∂h_T/∂h_1 = Π (W_hhᵀ · diag(tanh′)). Roughly, the gradient is scaled by (λ · tanh′)^T per step, where λ is the size of the dominant eigenvalue of W_hh.

- If λ · tanh′ **< 1**: the product shrinks exponentially, **vanishing gradient**. Early time steps get no learning signal; the RNN cannot learn long-range dependencies.
- If λ · tanh′ **> 1**: the product grows exponentially, **exploding gradient**. Loss becomes NaN or jumps wildly.
- **tanh′ ≤ 1** (average about 0.4 in practice), which pushes toward vanishing.

**Worked example:** T = 20, tanh′ ≈ 0.4. Eigenvalues of W_hh:
- Largest 3.2: 3.2 × 0.4 = 1.28 > 1 → (1.28)^20 ≈ 140 → **exploding**.
- Largest 0.95: 0.95 × 0.4 = 0.38 < 1 → 0.38^20 ≈ 4 × 10⁻⁹ → **vanishing**.
- Largest 0.45: 0.18 → 1.3 × 10⁻¹⁵ → **vanishing**.

Read the **largest** eigenvalue magnitude times the tanh derivative; the sign (negative) does not matter for the size.

**Fixes:**
- **Gradient clipping** (for exploding): if ‖g‖ exceeds a threshold, rescale it. `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
- **Gated cells LSTM / GRU** (for vanishing): Parts 5 and 6.
- Better initialization (orthogonal W_hh), ReLU-type activations, skip connections, truncated BPTT.

---

## Part 5. LSTM (Long Short-Term Memory)

**Idea:** add a second memory line, the **cell state c_t**, that travels through time with only small, controlled changes, like a conveyor belt. Gates (sigmoid outputs between 0 and 1) decide what to erase, write and read. Because c_t is updated by addition (not by repeated squashing), gradients flow through it much better.

With z = [h_{t−1}, x_t] (concatenation):
```
f_t = σ(W_f z + b_f)          forget gate:  how much of the old cell to keep       (0, 1)
i_t = σ(W_i z + b_i)          input gate:   how much of the new candidate to write (0, 1)
g_t = tanh(W_g z + b_g)       candidate cell content                              (−1, 1)
o_t = σ(W_o z + b_o)          output gate:  how much of the cell to expose         (0, 1)
c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)                                                               (−1, 1)
```
**Ranges:** f, i, o are always strictly between 0 and 1; the candidate g and h_t are between −1 and 1. A vector with a forget-gate entry of 1.3 or −0.2 is impossible with standard activations.

**Parameters:** 4 blocks (f, i, g, o), each like an RNN layer:
```
textbook (one bias):   4 · [ h(d + h) + h ]
PyTorch nn.LSTM:       4 · [ h(d + h) + 2h ]
```
Example: d = 100, h = 128: 4 × (128 × 228 + 128) = **117,248** (one bias per gate, the "concatenation" form used in the exam) and 117,760 with PyTorch's two biases.

---

## Part 6. GRU (Gated Recurrent Unit)

A lighter alternative with no separate cell state and only 2 gates:
```
z_t = σ(W_z [h_{t−1}, x_t])                    update gate
r_t = σ(W_r [h_{t−1}, x_t])                    reset gate
h̃_t = tanh(W [r_t ⊙ h_{t−1}, x_t])            candidate
h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t
```
**Parameters:** 3 blocks, so `3 · [h(d + h) + 2h]` in PyTorch. A GRU therefore has **¾ of an LSTM's** parameters (same d and h). Example: `nn.GRU(20, 32)`: 3 × (32 × 52 + 64) = **5,184**. Compare: RNN 1 block, GRU 3 blocks, LSTM 4 blocks.

| | RNN | GRU | LSTM |
|---|---|---|---|
| Blocks of weights | 1 | 3 | 4 |
| Extra state | none | none | cell state c |
| Long memory | poor | good | good |
| Speed | fastest | fast | slowest |

---

## Part 7. Variants: stacked and bidirectional

- **Stacked (`num_layers=L`):** layer 2 reads layer 1's hidden states. Parameters add up per layer (layers above the first take input size h, not d). `h_n` has shape (L, batch, h).
- **Bidirectional (`bidirectional=True`):** two RNNs, one reading left to right and one right to left. **Parameters double**, and the output feature size becomes 2h. Useful when the whole sentence is known (tagging, classification), not for generating text.

---

## Part 8. A language model with an RNN (PyTorch)

```python
class CharRNN(nn.Module):
    def __init__(self, vocab, emb=16, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)                  # token id -> vector
        self.rnn = nn.LSTM(emb, hid, batch_first=True)
        self.fc  = nn.Linear(hid, vocab)                     # hidden state -> scores over the vocabulary
    def forward(self, x, state=None):
        out, state = self.rnn(self.emb(x), state)            # (B, T, hid)
        return self.fc(out), state                           # logits (B, T, vocab)

# training: input = tokens[:-1], target = tokens[1:]   (predict the NEXT token at every position)
logits, _ = model(x)
loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
```
- **Input and target are the same text shifted by one position.**
- Cross-entropy wants logits of shape (N, classes) and targets (N): reshape (B, T, V) to (B·T, V).
- **Sampling:** feed one token, take the output distribution, sample the next token, feed it back, repeat. Generating text with vocabulary V and n remaining words computes n distributions of V probabilities each (for example 5 words × 20 vocabulary entries = 100 conditional probabilities).
- **Perplexity** of the model = exp(average cross-entropy).

---

## Part 9. Padding and masks (preview of Week 8)

Batches need equal lengths, so short sentences are padded with a special `<pad>` token. The loss must **ignore** padding positions (`ignore_index=pad_id`, or a mask), and packed sequences (`pack_padded_sequence`) stop the RNN from reading padding. Never compute gradients on padding tokens.

---

## Part 10. Common errors in Week 7

| Symptom | Cause | Fix |
|---|---|---|
| Output shape is (T, B, h), not (B, T, h) | forgot `batch_first=True` | set it, or permute |
| Loss is NaN after a few steps | exploding gradients | clip gradients, lower the learning rate |
| Model cannot learn long dependencies | vanishing gradients | LSTM/GRU, shorter sequences |
| `CrossEntropyLoss` shape error | passed (B, T, V) without reshaping | `reshape(-1, V)` and `reshape(-1)` |
| Hidden state carries gradient graph across batches ("backward through the graph a second time") | forgot `detach()` | `h = h.detach()` each batch |
| Parameter count off by 2h | counted one bias in PyTorch | PyTorch RNN/GRU/LSTM have two bias vectors |

---

## Part 11. Quick formula sheet

```
RNN:   h_t = tanh(W_xh x_t + W_hh h_{t−1} + b)
Params (textbook, 1 bias):   RNN h(d+h)+h     GRU 3[h(d+h)+h]     LSTM 4[h(d+h)+h]
Params (PyTorch, 2 biases):  RNN h(d+h)+2h    GRU 3[h(d+h)+2h]    LSTM 4[h(d+h)+2h]
Output layer:  o·h + o
Params do NOT depend on sequence length.  Bidirectional doubles them.
Shapes (batch_first):  x (B,T,d); out (B,T,h); h_n (L,B,h)
Gradient scale per step ≈ λ_max · tanh′ ;  <1 vanish, >1 explode ;  tanh′ ≤ 1 (≈0.4 average)
Gates: f, i, o in (0,1); candidate and h in (−1,1)
LSTM: c_t = f⊙c_{t−1} + i⊙g ;  h_t = o⊙tanh(c_t)
Clip:  clip_grad_norm_(params, max_norm)
```

---

## Appendix A. Lecture map: nothing skipped (portal lectures 7.1 to 7.7)

The portal list for Week 7 is now known: introduction to sequence modeling, mathematical modeling of sequences, language modelling, recurrent neural networks, vanilla RNN Python demo, and (from the study page) time-series forecasting with an RNN and a stock-price pipeline. On the portal, **LSTM and GRU belong to Week 8**; they are kept in Parts 5 and 6 above because Quiz 2 mixes them with RNNs, and Week 8 repeats them with bidirectional RNNs and encoder-decoder models.

| Lecture | Topic | Where |
|---|---|---|
| 7.1 | Introduction to sequence modeling | Part 1 and Appendix B.1 |
| 7.2 | Mathematical modeling of sequences | Appendix B.2 |
| 7.3 | Language modelling | Part 8 and Appendix B.3 |
| 7.4 | Recurrent neural networks | Parts 2, 3, 4 and Appendix B.4 |
| 7.5 | Vanilla RNN: Python demo | Appendix B.5 |
| 7.6 | Time-series forecasting with an RNN | Appendix B.6 |
| 7.7 | Stock price prediction: full pipeline | Appendix B.7 |

---

## Appendix B. Lecture topics not covered above

### B.1 Sequential data and why MLPs/CNNs fail (7.1)
**Sequential data:** the order matters; an element's meaning depends on what came before (and sometimes after).

| Domain | Example | Elements |
|---|---|---|
| Natural language | "The cat sat on the mat" | words or tokens |
| Time series | stock prices over days | numbers |
| Audio and speech | a waveform | amplitude values |
| DNA | ATCGGATCCA... | nucleotide bases |
| Video | frames in order | images |
| Music | notes and chords | musical events |

**Why MLPs and CNNs cannot handle sequences**
1. **Fixed-size input:** an MLP needs a fixed input dimension; sentences vary in length.
2. **No parameter sharing across time:** "cat" at position 3 and at position 50 use different weights.
3. **No memory:** each input is processed independently.
4. **Ignores order:** "dog bites man" and "man bites dog" have the same bag of words but different meanings.

**Three capabilities a sequence model needs:** (1) variable-length input, (2) parameters shared across time steps, (3) a memory of the past. RNNs were the first architecture with all three.

(The four task types, many-to-one, one-to-many, many-to-many aligned and unaligned, are in Part 1.)

### B.2 Mathematical modelling of sequences (7.2)
**Joint probability by the chain rule:**
```
P(x₁, x₂, ..., x_T) = P(x₁) · P(x₂ | x₁) · P(x₃ | x₁, x₂) · ... · P(x_T | x₁, ..., x_{T−1})
                    = Π_t P(x_t | x₁, ..., x_{t−1})
```
Modelling the full conditional is intractable for long sequences.

**Markov assumption:** the present depends only on a fixed window of the past.
- Order 1: P(x_t | x₁...x_{t−1}) ≈ P(x_t | x_{t−1})
- Order k: ≈ P(x_t | x_{t−k}, ..., x_{t−1})

**N-gram language models** (the Markov assumption on words):
- **Unigram:** P(w), just word frequency, ignores context.
- **Bigram:** P(w_t | w_{t−1}).
- **Trigram:** P(w_t | w_{t−2}, w_{t−1}).

**Worked bigram example (recomputed).** Corpus: "the cat sat", "the cat ran", "the dog sat". The word "the" starts all three sentences.
- P(cat | the) = 2/3 and P(dog | the) = 1/3 (the probabilities after "the" sum to 1)
- P(sat | cat) = 1/2 and P(ran | cat) = 1/2

**Limitations of n-grams**
- **Data sparsity:** most n-grams never occur in the corpus, which gives zero probabilities.
- **No long-range dependencies:** "The cat, which was sitting on the old wooden fence in the garden, ___" depends on "cat" many words back.
- **Exponential growth:** a vocabulary V gives about Vⁿ possible n-gram entries.

**Hidden-state approach (the idea behind RNNs):** instead of modelling the raw conditional, compress the past into a fixed-size hidden state:
```
h_t = f(h_{t−1}, x_t)      update the memory with the new input
y_t = g(h_t)               predict from the memory
```
In principle h_t carries information of arbitrary length (unlike an n-gram window).

### B.3 Language modelling in more detail (7.3)
A **language model** assigns a probability to a sequence of words and predicts the next word: `P(next word | "The cat sat on the")` → mat 0.15, floor 0.12, table 0.08, ...

**Training objective: next-word prediction.** The loss is the cross-entropy between the predicted distribution and the actual next token, averaged over positions:
```
Loss = −(1/T) Σ_t log P(x_t | x₁, ..., x_{t−1})
```
**Perplexity** = exp(loss) = exp(−(1/T) Σ log P). It is the effective number of words the model is "choosing between": a model that guesses uniformly over V words has perplexity exactly V, so **100 means as uncertain as picking uniformly among 100 words**. Lower is better.
- Recomputed: probabilities 0.25, 0.5, 0.125 for the three actual next words give cross-entropy 1.386, so perplexity = **4.0** (the inverse geometric mean of the probabilities).
- Typical values on the lecture page: unigram ~1000+, bigram ~200-300, LSTM (2018) ~50-80, GPT-2 ~20-35, GPT-3 ~15-25.

**Text representation:**
- **One-hot encoding:** a vector of length V (the vocabulary size) with a single 1; sparse, huge (V = 10,000 means 10,000 numbers per word) and it carries no similarity between words.
- **Word embeddings:** a dense, learned vector per word (for example 128 numbers). `nn.Embedding(10000, 128)` has 1,280,000 parameters and similar words end up close together. Embeddings replace one-hot vectors as the input to RNNs.

**Generation by sampling.** Feed a prefix, get the distribution over the next word, **sample** one word, append it, repeat.

**Temperature** controls randomness by dividing the logits by T before the softmax. **T < 1** sharper (safe, repetitive), **T = 1** the original distribution, **T > 1** flatter (more creative, sometimes nonsense), **T → 0** greedy (always the most likely token).
Recomputed for logits [2, 1, 0]:

| Temperature | Probabilities |
|---|---|
| 0.5 | 0.867, 0.117, 0.016 |
| 1 | 0.665, 0.245, 0.090 |
| 2 | 0.506, 0.307, 0.186 |

### B.4 Backpropagation through time and the remedies (7.4)
Unroll the RNN over all T steps and backpropagate through the unrolled graph. The gradient involves repeated multiplication by W_hh:
```
∂L/∂W_hh = Σ_t ∂L_t/∂W_hh
∂L_t/∂h_k = ∂L_t/∂h_t × Π_{i=k+1..t} ∂h_i/∂h_{i−1}  =  ∂L_t/∂h_t × Π  W_hhᵀ · diag(1 − h_i²)
```
Over T = 100 steps even an eigenvalue of 0.9 gives 0.9¹⁰⁰ ≈ 0.00003, so the gradient vanishes. Vanilla RNNs struggle beyond roughly 20 to 30 tokens.

| Remedy | How it helps |
|---|---|
| Gradient clipping | caps the gradient norm: fixes **exploding**, not vanishing |
| LSTM / GRU | gating, additive memory path (Week 8) |
| Residual / skip connections | shortcuts for gradient flow |
| Truncated BPTT | backpropagate through only the last K steps |
| Attention / Transformers | direct connections between any two positions (later weeks) |

### B.5 The vanilla RNN Python demo (7.5)
- An RNN written **from scratch in NumPy**: weights W_xh, W_hh, W_hy and biases; forward pass over the characters; loss; BPTT by hand.
- A **character-level language model**: the input is one character (one-hot or embedding), the target is the next character; train on a text, then **generate text** by sampling one character at a time and feeding it back.
- **Result:** even this simple RNN learns character patterns (common word fragments, spacing) but **struggles with long-range structure** because of vanishing gradients. LSTM/GRU (Week 8) solve this.

### B.6 Time-series forecasting with an RNN (7.6)
**Problem:** given the past k days of closing prices, predict the next day's. This is a **many-to-one regression** task: a sequence of k values in, one value out.

**Sliding window:** turn the series into supervised examples. Each window of `lookback` consecutive values is the input and the value right after it is the target.
- A series of n values with lookback k gives **n − k** samples. Recomputed: n = 10, k = 3 gives 7 samples (windows starting at positions 1 to 7).
- Input tensor shape (batch, lookback, 1); target (batch, 1).

**Scaling:** apply `MinMaxScaler` to [−1, 1]. **Why [−1, 1]:** an RNN uses **tanh**, whose output range is [−1, 1]. Prices like 80 to 200 are unreachable for tanh outputs, so scale the data to the network's natural range for much faster convergence.
- **Fit the scaler on the training data only**, then apply it to validation and test data (otherwise information leaks).
- **Inverse transform** the predictions to read them in real units (dollars).

**Custom Dataset and DataLoader:** a `Dataset` that returns (window, next value) pairs, wrapped in a `DataLoader`. For time series, **do not shuffle across the train/validation split**; keep the order in time.

### B.7 Stock price prediction: full pipeline (7.7)
```python
class StockRNN(nn.Module):
    def __init__(self, hidden=4):
        super().__init__()
        self.rnn = nn.RNN(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):                  # x: (B, lookback, 1)
        out, h = self.rnn(x)
        return self.fc(out[:, -1, :])      # last time step → one number
```
Loss: `MSELoss` (regression). Train with Adam; evaluate on validation data; inverse-transform and plot predictions against the real prices.

| Metric | Typical value |
|---|---|
| Validation loss (MSE, scaled) | about 0.002 to 0.003 |
| Prediction lag | 1 to 2 days (it follows the trend) |
| Hidden size used | 4 (a very small model for a simple signal) |

**Why it works, and why it is misleading:** the model mostly learns "tomorrow ≈ today", so the MSE is low but the forecast just trails the price by a day or two. For real trading you would predict **returns or direction**, add other features (volume, news), and use **walk-forward validation** to avoid **look-ahead bias**.

**Takeaways:** the sliding window turns a time series into supervised learning; MinMax scaling matches the data to tanh; inverse transform gives real units; even a tiny RNN learns short-term patterns; for longer dependencies use LSTM/GRU (Week 8).

---

## Appendix C. Exam traps (from the Quiz 2 PYQ patterns)

1. **Parameter counts:** RNN h(d + h) + (1 or 2)h; PyTorch has two biases; the output layer adds o·h + o; counts do **not** depend on the sequence length. (Examples: `nn.RNN(10, 20)` = 640; a 3-layer `nn.RNN(12, 32, bias=False)` = 12·32 + 32·32 for layer 1 plus 32·32 + 32·32 for each of the others, 1,408 + 2,048 + 2,048 = 5,504.)
2. **Shapes:** with `batch_first=True`, input (B, T, d), output (B, T, h), h_n (layers, B, h). Without it, (T, B, d).
3. **Vanishing vs exploding:** compare λ_max × tanh′ with 1 (tanh′ ≤ 1); the sign of the eigenvalue does not matter for the size.
4. **Truncated BPTT:** the forward pass still carries the hidden state across chunks; only the gradient is cut.
5. **Gradient clipping fixes exploding gradients only.**
6. **Perplexity** = exp(average cross-entropy); lower is better; uniform over V gives V.
7. **Next-token training:** input = tokens[:-1], target = tokens[1:]; `CrossEntropyLoss` needs (B·T, V) logits and (B·T) targets.
8. **Sampling count:** generating n words with vocabulary V evaluates n distributions of V probabilities each.
9. **Scale to the activation's range** (tanh → [−1, 1]) and fit the scaler on the training data only.
10. **MP neuron / n-gram style questions:** n-grams ignore anything beyond the window; the hidden state does not.

---

## Extra coding topics (not covered by the video)

The freeCodeCamp video teaches the PyTorch workflow, but the quizzes also test things it never makes you code. Do these exercises in addition to the video sections. Each block is self-contained: paste it into a notebook cell and run it, and check that your output matches the comment marked "expected". Save them as `code/week07/extra.ipynb`.

### Extra 7.1: An RNN cell written by hand equals `nn.RNN`
```python
import torch, torch.nn as nn
torch.manual_seed(0)
rnn = nn.RNN(3, 4, batch_first=True)
x = torch.randn(1, 5, 3)
out, h_n = rnn(x)
Wih, Whh, bih, bhh = rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0
h = torch.zeros(4); outs = []
for t in range(5):
    h = torch.tanh(Wih @ x[0, t] + bih + Whh @ h + bhh)      # the same weights at every step
    outs.append(h)
print(torch.allclose(torch.stack(outs), out[0], atol=1e-6))  # expected True
print(torch.allclose(h, h_n[0, 0], atol=1e-6))               # last output equals h_n
```

### Extra 7.2: Parameter counter for RNN, GRU and LSTM
```python
import torch.nn as nn
def count(m): return sum(p.numel() for p in m.parameters())
def formula(kind, d, h, two_bias=True):
    blocks = {'rnn': 1, 'gru': 3, 'lstm': 4}[kind]
    return blocks * (h*(d+h) + (2*h if two_bias else h))
for kind, cls in [('rnn', nn.RNN), ('gru', nn.GRU), ('lstm', nn.LSTM)]:
    print(kind, count(cls(10, 20)), formula(kind, 10, 20))   # must match: 640, 1920, 2560
print(formula('lstm', 100, 128, two_bias=False))             # 117248 (the exam's single-bias form)
print(count(nn.GRU(20, 32)))                                 # 5184
print(count(nn.LSTM(10, 20, bidirectional=True)), count(nn.LSTM(10, 20, num_layers=2)))
```
**Then try:** predict the last line's two numbers on paper (bidirectional doubles; the second layer takes input size 20).

### Extra 7.3: Watch gradients vanish and explode
```python
import torch
def grad_norm(scale, T=50, use_tanh=False):
    torch.manual_seed(0)
    W = torch.eye(8) * scale                 # recurrent matrix with every eigenvalue = scale
    x = torch.randn(8, requires_grad=True)
    h = x
    for _ in range(T):
        h = W @ h
        if use_tanh: h = torch.tanh(h)
    h.sum().backward()
    return x.grad.norm().item()
for s in [0.5, 1.0, 1.5]:
    print(s, grad_norm(s), grad_norm(s, use_tanh=True))
# Without tanh the gradient is scale**50 times the starting gradient: vanishes at 0.5, explodes at 1.5.
# With tanh the units saturate and tanh' shrinks the gradient further, so even 1.5 does not explode here.
```

### Extra 7.4: Gradient clipping
```python
import torch, torch.nn as nn
m = nn.Linear(4, 1); x = torch.randn(8, 4) * 100
m(x).sum().backward()
before = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)   # returns the original norm
after = torch.sqrt(sum((p.grad**2).sum() for p in m.parameters()))
print(before.item(), after.item())                                      # after is 1.0
```

### Extra 7.5: Shape trace for RNN, LSTM, bidirectional
```python
import torch, torch.nn as nn
x = torch.randn(32, 60, 5)
for name, m in [('RNN', nn.RNN(5,128,batch_first=True)),
                ('LSTM', nn.LSTM(5,128,batch_first=True)),
                ('BiLSTM 2-layer', nn.LSTM(5,128,num_layers=2,bidirectional=True,batch_first=True))]:
    out, state = m(x)
    h = state[0] if isinstance(state, tuple) else state
    print(name, tuple(out.shape), tuple(h.shape))
# expected: (32,60,128) (1,32,128) | (32,60,128) (1,32,128) | (32,60,256) (4,32,128)
```

### Extra 7.6: A tiny next-token language model with truncated BPTT
```python
import torch, torch.nn as nn, torch.nn.functional as F
text = "hello world " * 200
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
V = len(chars)
class LM(nn.Module):
    def __init__(self):
        super().__init__(); self.e = nn.Embedding(V, 16); self.r = nn.GRU(16, 64, batch_first=True); self.o = nn.Linear(64, V)
    def forward(self, x, h=None):
        y, h = self.r(self.e(x), h); return self.o(y), h
m = LM(); opt = torch.optim.Adam(m.parameters(), 1e-2); k = 25
for epoch in range(30):
    h = None
    for s in range(0, len(ids) - k - 1, k):
        x = ids[s:s+k][None]; y = ids[s+1:s+k+1][None]
        if h is not None: h = h.detach()                    # truncated BPTT: cut the gradient, keep the memory
        logits, h = m(x, h)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
print(loss.item())                                          # close to 0: the text is perfectly repetitive
# generate
x = torch.tensor([[stoi['h']]]); h = None; out = 'h'
for _ in range(20):
    logits, h = m(x, h); nxt = logits[0, -1].argmax().item(); out += chars[nxt]; x = torch.tensor([[nxt]])
print(out)                                                  # hello world hello world ...
```

---

