# DA2001 Week 8 Notes: Memory-Based RNNs (LSTM, GRU), Bidirectional RNNs, Encoder-Decoder and Sentiment Analysis

**How to use these notes:** read Part 1 first (why vanilla RNNs fail and how gates fix it), then Part 2 (LSTM), Part 3 (GRU) and Part 4 (how many parameters each has, a favourite question). Then Part 5 (bidirectional), Part 6 (encoder-decoder and teacher forcing), Parts 7-9 (the IMDB sentiment project in lecture order), then Parts 10-12 (errors, exam traps, formulas). Week 7 gave you the plain RNN, BPTT and the vanishing-gradient problem. Week 8 is the fix. **Quiz 2 pattern:** parameter counts, tensor shapes, which state is short- or long-term memory, element-wise multiplication in gates, teacher forcing.

> **Check against the portal.** The lecture list and wording come from the unofficial degreedost page; the Week 8 portal list was not seen. The portal video may use slightly different notation (for example one bias or two per gate). All numbers below were recomputed; read each question for which bias convention it uses (Part 4).

---

## Part 1. Why vanilla RNNs are not enough (lecture 8.1 introduction)

A vanilla RNN squashes its hidden state through tanh at every step and multiplies by the same W_hh again and again. Over long sequences the gradient is multiplied by numbers that are mostly below 1, so it **vanishes** (Week 7, Part 4). The RNN forgets the early words: in a 250-word movie review it can lose the sentiment word at the start.

**The fix:** **gating**. A gate is a vector of numbers between 0 and 1 (a sigmoid output) that is **multiplied element by element** into a signal. A gate value near 1 lets the signal through, near 0 blocks it. The network **learns when to remember and when to forget**.

---

## Part 2. LSTM: Long Short-Term Memory (Hochreiter and Schmidhuber, 1997)

### 2.1 Two states and three gates
- **Hidden state h_t:** the **short-term** memory (also the output of the cell at that step).
- **Cell state c_t:** the **long-term** memory (a conveyor belt that carries information across many steps with only small changes).
- **Forget gate f_t**, **input gate i_t**, **output gate o_t**: the three gates.

> Quiz 2 asked: "which pair represents the short-term and long-term memory?" Answer: **hidden state h_t = short-term, cell state c_t = long-term.**

### 2.2 The equations
With **[h_{t−1}, x_t]** meaning the previous hidden state and the current input stacked into one vector:
```
f_t = σ( W_f · [h_{t−1}, x_t] + b_f )      forget gate:  what to discard from the cell state
i_t = σ( W_i · [h_{t−1}, x_t] + b_i )      input gate:   how much new information to store
c̃_t = tanh( W_c · [h_{t−1}, x_t] + b_c )   candidate values to add
c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t            update the cell state
o_t = σ( W_o · [h_{t−1}, x_t] + b_o )      output gate:  what part of the cell to reveal
h_t = o_t ⊙ tanh(c_t)                      new hidden state
```
σ = sigmoid (output in (0, 1)); ⊙ = **element-wise multiplication** (not a matrix product and not a cross product).

### 2.3 What each gate does (with an example)
| Gate | Activation and range | Job | Example |
|---|---|---|---|
| Forget f_t | sigmoid, (0, 1) | how much of the old cell state to keep | a new sentence starts, forget the old subject |
| Input i_t | sigmoid, (0, 1) | how much of the candidate to write | a new noun appears, store it as the subject |
| Candidate c̃_t | tanh, (−1, 1) | the new content that could be written | |
| Output o_t | sigmoid, (0, 1) | how much of the cell to expose | a verb needs the subject, reveal the stored noun |

**Ranges (a typical trap):** f, i, o are always strictly between 0 and 1. The candidate and h_t lie between −1 and 1. A forget-gate value of 1.3 or −0.2 is impossible.

### 2.4 Why LSTM fixes vanishing gradients
The cell-state update is **additive**: c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t. The gradient from c_t back to c_{t−1} is the forget gate f_t (plus smaller terms). If f_t is close to 1, the gradient passes almost unchanged, so information and gradients survive over **hundreds of steps** (a "gradient highway"). In a vanilla RNN the gradient must pass through tanh and W_hh again and again, which squashes it.

### 2.5 LSTM in PyTorch
```python
lstm = nn.LSTM(input_size=100, hidden_size=128, num_layers=1, batch_first=True)
x = torch.randn(32, 60, 100)                 # (batch, seq_len, features)
out, (h_n, c_n) = lstm(x)
out.shape    # (32, 60, 128)   hidden state at every time step
h_n.shape    # (1, 32, 128)    last hidden state: (num_layers × directions, batch, hidden)
c_n.shape    # (1, 32, 128)    last cell state
```
- **LSTM returns a tuple `(h_n, c_n)`** as its second output. RNN and GRU return only `h_n`.
- Without `batch_first=True` the input layout is (seq_len, batch, features).
- For classification take the last hidden state `h_n[-1]` and pass it to `nn.Linear`.

---

## Part 3. GRU: Gated Recurrent Unit (Cho et al., 2014)

A simplified LSTM: **two gates, no separate cell state** (only h_t).
```
z_t = σ( W_z · [h_{t−1}, x_t] + b_z )              update gate (plays the role of forget + input)
r_t = σ( W_r · [h_{t−1}, x_t] + b_r )              reset gate (how much of the past to ignore)
h̃_t = tanh( W · [ r_t ⊙ h_{t−1}, x_t ] + b )       candidate hidden state
h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t             final hidden state
```
- z_t close to 1 → take the new candidate; close to 0 → keep the old state.
- r_t close to 0 → the candidate ignores the past.
- (PyTorch writes the last line with the roles of z and 1 − z swapped. Both are valid; follow the question.)

### 3.1 LSTM versus GRU
| Aspect | LSTM | GRU |
|---|---|---|
| Gates | 3 (forget, input, output) | 2 (update, reset) |
| States | 2 (h and c) | 1 (h only) |
| Weight blocks | **4** | **3** |
| Parameters | 4 × (h² + h·d + h) | 3 × (h² + h·d + h) |
| Long sequences | slightly better | comparable |
| Speed | slower | faster (25% fewer parameters) |
| Use | default; very long sequences | smaller data, speed matters |

**Weight blocks per layer:** vanilla RNN **1**, GRU **3**, LSTM **4**. Hence a GRU has **3/4** of an LSTM's parameters (same d and h) and an LSTM has 4 times a vanilla RNN's recurrent weights.

---

## Part 4. Counting parameters (a favourite exam calculation)

Let d = input size, h = hidden size. One **block** = W_x (h × d) + W_h (h × h) + bias.

| Model | One bias per gate (theory, "concatenate [h, x]") | PyTorch (`bias=True`: two bias vectors, b_ih and b_hh) |
|---|---|---|
| RNN (1 block) | h(d + h) + h | h(d + h) + **2h** |
| GRU (3 blocks) | 3[h(d + h) + h] | 3[h(d + h) + **2h**] |
| LSTM (4 blocks) | 4[h(d + h) + h] | 4[h(d + h) + **2h**] |

**Worked examples (all recomputed):**
- `nn.RNN(10, 20)`: 20×10 + 20×20 + 20 + 20 = **640**
- `nn.GRU(20, 32)`: 3 × (32×20 + 32×32 + 32 + 32) = 3 × 1,728 = **5,184**
- LSTM with d = 100, h = 128, one bias per gate (theory): 4 × (128 × 228 + 128) = **117,248**
- The same LSTM in PyTorch (two biases): 4 × (128×100 + 128×128 + 256) = **117,760** (difference: 4 × 128 = 512)
- `nn.LSTM(128, 256)` in PyTorch: 4 × (256×128 + 256×256 + 512) = **395,264**; `nn.GRU(128, 256)` = **296,448**; `nn.RNN(128, 256)` = **98,816**.
- **Recurrent weights only** (h = 256): RNN 256 × 256 = **65,536**; LSTM 4 × 256 × 256 = **262,144**. This is the lecture's "why LSTM has more parameters" example.

**Rule for the exam:** if the question shows PyTorch code (`nn.LSTM`, `nn.GRU`, `nn.RNN` with bias on), count **two biases**. If it describes the maths with a single "+ b" per gate, count **one**. Read what is given.

**More parameter facts**
- Parameters **do not depend on the sequence length** (weights are shared across time).
- **Bidirectional doubles** the recurrent parameters (two RNNs).
- **Stacked (`num_layers=L`):** layers above the first take input size h, not d. Two-layer LSTM(100, 128): 117,760 + 4 × (128×128 + 128×128 + 256) = 117,760 + 132,096 = **249,856**.
- **Embedding layer:** `nn.Embedding(V, E)` has V × E parameters (a vocabulary of 20,000 words with 128-dimensional vectors = **2,560,000**). In text models the **embedding table often holds most of the parameters**.

---

## Part 5. Bidirectional RNN (lecture 8.2)

**Motivation:** a normal RNN reads left to right. Some tasks benefit from the **future** context too: "The ___ barked loudly": knowing "barked" helps to predict "dog".

**Architecture:** run two independent RNNs (or LSTMs), one forward (left→right) and one backward (right→left), and **concatenate** their hidden states at every position.
```
Forward :  x1 → x2 → x3 → x4 → x5       →h1 →h2 →h3 →h4 →h5
Backward:  x1 ← x2 ← x3 ← x4 ← x5       ←h1 ←h2 ←h3 ←h4 ←h5
Output at each step: [→h_t ; ←h_t]       size 2 × hidden
```
### 5.1 In PyTorch
```python
bilstm = nn.LSTM(100, 128, num_layers=1, bidirectional=True, batch_first=True)
out, (h_n, c_n) = bilstm(torch.randn(32, 60, 100))
out.shape   # (32, 60, 256)    2 × hidden at every step
h_n.shape   # (2, 32, 128)     (num_layers × 2, batch, hidden)
```
- **Output feature size = 2 × hidden.** A classifier on top needs `nn.Linear(2*hidden, ...)`.
- `h_n` has shape **(num_layers × 2, batch, hidden)**. For the last layer: `h_n[-2]` is the final **forward** state (at the last time step) and `h_n[-1]` is the final **backward** state (which has just read position 1). To classify, concatenate them: `torch.cat([h_n[-2], h_n[-1]], dim=1)` → (batch, 2 × hidden).
- Forward half of the output: `out[..., :hidden]`; backward half: `out[..., hidden:]`.
- Parameters: **double** (two sets of weights).

### 5.2 When to use bidirectional
| Task | Bidirectional? | Why |
|---|---|---|
| Sentiment analysis | **Yes** | whole sentence is available; context from both sides helps |
| Named entity recognition, tagging | **Yes** | neighbours on both sides clarify the label |
| Machine translation: the **encoder** | **Yes** | the encoder sees the whole source sentence |
| Language model (predict the next word) | **No** | at generation time the future words do not exist yet |
| Real-time speech | **No** | the future audio has not arrived |

**Rule of thumb:** use bidirectional when the **entire input is available at once** (classification, encoding). Use unidirectional when **generating** step by step.

---

## Part 6. Encoder-decoder architectures (lecture 8.3)

### 6.1 The problem: sequence to sequence
Many tasks map an input sequence to an output sequence of a **different length**: translation (English → French), summarization (long → short), chatbots. One RNN cannot handle a variable input and a variable output at once.

### 6.2 The framework (Sutskever et al., 2014)
```
ENCODER                                       DECODER
x1 → [LSTM] → [LSTM] → [LSTM] → context  →   [LSTM] → [LSTM] → [LSTM] → ...
"the"  "cat"   "sat"    vector                 <SOS>→"le"   "le"→"chat"
Input sentence                                 Output sentence (ends at <EOS>)
```
1. The **encoder** reads the whole input and compresses it into a **context vector** (its final hidden state; for an LSTM, the final (h, c) pair).
2. The context vector becomes the **initial hidden state of the decoder**.
3. The **decoder** produces one token at a time, feeding each predicted token as the input of the next step. It starts from a special start token `<SOS>`.
4. Generation stops when the decoder produces the end token `<EOS>`.

Shapes (batch B, hidden H): the context vector is **(B, H)** (or (num_layers, B, H) in PyTorch); it does not contain the vocabulary size or the sentence length.

### 6.3 Teacher forcing
During **training** the decoder can receive as its next input either the **true previous word** (teacher forcing) or **its own previous prediction**.

| Strategy | Pro | Con |
|---|---|---|
| Always teacher forcing | fast, stable training | **exposure bias**: the model never sees its own mistakes during training, but at test time it must use its own predictions |
| Never teacher forcing | robust to its own errors | slow convergence; early errors compound |
| **Scheduled sampling** (mix) | starts with teacher forcing, gradually uses its own predictions | best of both |

- At **inference** (test time) there is no ground truth, so the decoder always uses its **own** predictions.
- Teacher forcing is a **training** technique only.

### 6.4 The bottleneck problem
The whole input sentence is squeezed into **one fixed-size context vector**. For a 100-word paragraph and a 512-dimensional vector that is about 5 numbers per word, so information is lost. **Attention** (Week 9) fixes this by letting the decoder look at **all** encoder hidden states at each step, not just the last one.

(Evaluating translation quality: BLEU, in Week 6 Part 8.2. Evaluating a language model: perplexity.)

---

## Part 7. Sentiment analysis demo (lecture 8.4)

**Project:** classify an IMDB movie review as positive or negative. This is **many-to-one** sequence classification: a variable-length text goes in and one label comes out.

### 7.1 The pipeline
1. **Load** the reviews and labels.
2. **Tokenize:** lowercase, strip HTML tags and punctuation, split into words.
3. **Build a vocabulary** (word → integer id), usually the most frequent N words.
4. **Numericalize:** replace each word by its id.
5. **Pad or truncate** all reviews to the same length (for example 250).
6. **DataLoader** batches of shape (batch, 250).
7. **Model:** Embedding → (Bi)LSTM → take the last states → Dropout → Linear (1 output).
8. **Loss:** `BCEWithLogitsLoss` (raw logit, no sigmoid in the model). **Optimizer:** Adam, with **gradient clipping**.
9. **Evaluate** accuracy and predict on custom text.

### 7.2 The model (BiLSTM)
```python
class SentimentBiLSTM(nn.Module):
    def __init__(self, vocab_size, emb=128, hid=256, num_layers=2, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hid, 1)               # 2 × hidden because of two directions
    def forward(self, x):                              # x: (B, 250) of word ids
        e = self.emb(x)                                # (B, 250, emb)
        out, (h, c) = self.lstm(e)
        h_cat = torch.cat([h[-2], h[-1]], dim=1)       # last layer, forward and backward: (B, 2×hid)
        return self.fc(self.drop(h_cat)).squeeze(1)    # (B,) raw logits
```
Training step:
```python
logits = model(xb)
loss = nn.BCEWithLogitsLoss()(logits, yb.float())
optimizer.zero_grad(); loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # stop exploding gradients
optimizer.step()
acc = ((logits > 0).float() == yb).float().mean()                  # logit > 0 means probability > 0.5
```
`padding_idx=0` keeps the embedding of the pad token fixed at zeros. `nn.LSTM(dropout=...)` applies dropout **between** stacked layers only.

### 7.3 Expected results (from the lecture page, approximate)
| Model | IMDB test accuracy |
|---|---|
| Bag of words + logistic regression | ~88% |
| LSTM (one direction) | ~87-89% |
| **BiLSTM** | ~89-91% |
| BiLSTM + pretrained embeddings | ~91-93% |
| BERT fine-tuned (transformer) | ~95% |

### 7.4 Inference on custom text
Apply **exactly the same** preprocessing (lowercase, tokenize, same vocabulary, same padding length), then `torch.sigmoid(model(x))` gives the probability of "positive". Words not in the vocabulary become the `<unk>` id.

**Techniques this demo brings together:** vocabulary building, tokenization, padding and collation, embeddings, bidirectional LSTM, dropout, gradient clipping, binary classification with `BCEWithLogitsLoss`.

---

## Part 8. IMDB sentiment: the custom vocabulary pipeline (lecture 8.5)

Build the vocabulary by hand (instead of using a library's built-in one) for full control over preprocessing and vocabulary size.

### 8.1 Vocabulary and encoding
```python
from collections import Counter
counter = Counter(word for review in tokenized_reviews for word in review)
most_common = counter.most_common(20000 - 2)                       # keep the top words
word2idx = {"<pad>": 0, "<unk>": 1}
for i, (word, _) in enumerate(most_common, start=2):
    word2idx[word] = i

def encode(tokens):
    return [word2idx.get(w, 1) for w in tokens]                    # unknown words → 1 (<unk>)
```
- Reserve special ids: **`<pad>` = 0** and **`<unk>` = 1**.
- The vocabulary comes from the **training data only**.
- The word with the most occurrences gets the lowest real id.

### 8.2 Padding and truncation
Every review must have the same length so a batch fits in one tensor.
```python
def pad(ids, max_len=250):
    ids = ids[:max_len]                          # truncate long reviews
    return [0] * (max_len - len(ids)) + ids      # LEFT-pad short reviews with zeros
```
**Left padding vs right padding:** for RNNs that use the **final hidden state** for classification, **left padding** (zeros at the start) is preferred. The RNN reads the zeros first and the real words last, so the final state reflects the real content, not the padding. With right padding the network would end by reading padding tokens. (An alternative is `pack_padded_sequence`, which makes the RNN skip the padding.)

### 8.3 Split and DataLoaders
Split into train / validation / test, convert to tensors (`long` for word ids, float or long for labels), and wrap in `DataLoader(..., batch_size=64, shuffle=True)` for training. Batch shape: **(64, 250)** of integers.

---

## Part 9. Sentiment RNN versus LSTM: comparison, training, evaluation (lectures 8.6, 8.7)

### 9.1 Two models on the same task (8.6)
```python
class SentimentRNN(nn.Module):
    def __init__(self, V, emb=128, hid=256, layers=2):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.rnn = nn.RNN(emb, hid, layers, batch_first=True)
        self.fc = nn.Linear(hid, 1)
    def forward(self, x):
        out, h = self.rnn(self.emb(x))
        return self.fc(h[-1]).squeeze(1)

class SentimentLSTM(nn.Module):
    def __init__(self, V, emb=128, hid=256, layers=2):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.lstm = nn.LSTM(emb, hid, layers, batch_first=True)
        self.fc = nn.Linear(hid, 1)
    def forward(self, x):
        out, (h, c) = self.lstm(self.emb(x))             # note the tuple (h, c)
        return self.fc(h[-1]).squeeze(1)
```
**Why the LSTM has more parameters:** the LSTM has 4 weight blocks (forget, input, candidate, output) and the vanilla RNN only 1. For hidden size 256: RNN recurrent weights = 256 × 256 = **65,536**; LSTM = 4 × 256 × 256 = **262,144**. The extra gates are what let the LSTM selectively remember and forget across 250 tokens.

### 9.2 Training and evaluation (8.7)
A training function (loop over batches: forward, `BCEWithLogitsLoss`, `zero_grad`, `backward`, clip, `step`), a validation function (`model.eval()`, `torch.no_grad()`), then **one** test-set evaluation at the end, and inference on new text.

**Typical results (from the lecture page, approximate):**
| Model | Validation accuracy | Test accuracy |
|---|---|---|
| SentimentRNN (2 layers) | ~82-85% | ~82-84% |
| SentimentLSTM (2 layers) | ~86-89% | ~86-88% |
| BiLSTM (Part 7) | ~89-91% | ~89-91% |

**Why LSTM wins:** reviews are about 250 tokens long and the sentiment words ("terrible", "brilliant") can be far from the end. A vanilla RNN's vanishing gradient makes it forget early words by the final step. The LSTM's cell state keeps them through the forget and input gates, giving a consistent **4-6% accuracy advantage**.

---

## Part 10. Common errors in Week 8

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: too many values to unpack` | treated LSTM output like RNN output (or the reverse) | LSTM: `out, (h, c) = lstm(x)`; RNN/GRU: `out, h = rnn(x)` |
| Classifier input size mismatch with a BiLSTM | forgot the factor 2 | `nn.Linear(2 * hidden, ...)` |
| `h_n` shape surprises | forgot `num_layers × directions` as the first dimension | read it as (layers × directions, batch, hidden) |
| Output shape (T, B, H) instead of (B, T, H) | forgot `batch_first=True` | set it |
| Loss NaN | exploding gradients | `clip_grad_norm_`, lower learning rate |
| Model ignores padding poorly | right padding with last-state classification | left-pad or pack the sequence |
| Probabilities wrong | applied sigmoid then `BCEWithLogitsLoss` | give raw logits |
| Test accuracy much worse than train | overfitting | dropout, smaller model, early stopping |
| Unseen words crash the lookup | no `<unk>` fallback | `word2idx.get(w, 1)` |
| Used the test set to tune | leakage | tune on validation only |

---

## Part 11. Exam traps (from the Quiz 2 PYQ patterns)

1. **Short-term vs long-term memory:** h_t = short-term, c_t = long-term.
2. **Gate operations are element-wise (⊙)**, never matrix multiplication or cross product.
3. **Gate ranges:** f, i, o ∈ (0, 1); candidate and h ∈ (−1, 1).
4. **Parameter counts:** 1 / 3 / 4 weight blocks for RNN / GRU / LSTM; check one bias or two; bidirectional doubles; stacked layers use input size h above layer 1.
5. **Shapes:** out = (B, T, H or 2H), h_n = (layers × directions, B, H); LSTM also has c_n.
6. **Bidirectional is wrong for next-word prediction** (it would see the answer).
7. **Teacher forcing** is for training; at inference the model uses its own predictions; its drawback is exposure bias.
8. **Bottleneck:** the single context vector loses information for long inputs; attention is the fix.
9. **Which is faster, GRU or LSTM?** GRU (fewer parameters), with similar accuracy.
10. **Vanishing gradient:** LSTM's additive cell update gives a gradient path with factor f_t.
11. **Truncated BPTT** limits gradient flow, not the forward memory (Week 7).
12. **Perplexity** = exp(cross-entropy), lower is better; **BLEU** higher is better.
13. **Left padding** for last-state classification.
14. **BCEWithLogitsLoss** takes logits; `logit > 0` ⇔ probability > 0.5.

---

## Part 12. Quick formula sheet

```
LSTM:  f = σ(W_f[h,x]+b_f)   i = σ(W_i[h,x]+b_i)   c̃ = tanh(W_c[h,x]+b_c)   o = σ(W_o[h,x]+b_o)
       c_t = f ⊙ c_{t−1} + i ⊙ c̃          h_t = o ⊙ tanh(c_t)
GRU:   z = σ(W_z[h,x])   r = σ(W_r[h,x])   h̃ = tanh(W[r⊙h, x])   h_t = (1−z)⊙h_{t−1} + z⊙h̃
Parameters (theory, one bias):  RNN h(d+h)+h    GRU 3[h(d+h)+h]    LSTM 4[h(d+h)+h]
Parameters (PyTorch, two bias): RNN h(d+h)+2h   GRU 3[h(d+h)+2h]   LSTM 4[h(d+h)+2h]
  nn.RNN(10,20)=640   nn.GRU(20,32)=5,184   LSTM(100,128): 117,248 (theory) / 117,760 (PyTorch)
Bidirectional: parameters ×2, output size 2H, h_n shape (2·layers, B, H)
Embedding parameters = V × E
LSTM returns out, (h_n, c_n);  RNN/GRU return out, h_n
Left-pad for last-state classification;  padding id 0, unknown id 1
Loss: BCEWithLogitsLoss on raw logits;  predict positive if logit > 0
Gradient clipping: clip_grad_norm_(params, max_norm)
```

---

