# Week 2: Loss, Gradient Descent, Backpropagation and Two Training Projects

**How to use these notes:** read Parts 1-4 (the theory of how a network learns), then Part 5 (XOR, the proof that hidden layers matter), then Parts 6-7 (the two projects: churn and Fashion MNIST), then Part 8 (errors) and Part 9 (formula sheet). Week 1 gave you the pieces (neuron, layers, tensors, a training loop). Week 2 shows how those pieces learn. **Appendix A** maps every portal lecture (2.1 to 2.22) to the part that covers it, Appendix B adds small extra points (Huber loss), and **Appendix C lists the exam traps** from past Quiz papers.

---

## Part 1. Universal Approximation Theorem (recap and the "why depth" question)

**The theorem (Cybenko 1989, Hornik 1991):** a feed-forward network with **one hidden layer** and a **non-linear activation** can approximate any continuous function on a compact (closed and bounded) set, as closely as you like, if it has enough hidden neurons.

Think of LEGO: enough small bricks can build any shape. The theorem says the bricks exist. It does **not** say:
- how many neurons you need,
- that gradient descent will find the right weights,
- that the network will generalize to new data.

**Why we still use deep networks:** a shallow network may need an enormous number of neurons for the same quality. Deep networks learn *hierarchies*: edges → shapes → objects. Depth is more *efficient*; width is enough in *theory*.

**Remember:** with a linear activation the whole network collapses to one linear function, so the theorem needs a non-linear activation (Week 1, Part 3).

---

## Part 2. Forward pass and loss functions

### 2.1 The forward pass
The forward pass pushes data through the network, layer by layer:

```
input x → z = W·x + b → a = activation(z) → next layer → ... → output ŷ
```

Nothing is learned in the forward pass. It only computes a prediction with the current weights.

### 2.2 What a loss function does
A **loss function** is a single number that says *how wrong the prediction is*. Training = changing the weights to make this number smaller. You choose the loss to match the task:

| Task | Output layer | Loss | PyTorch |
|---|---|---|---|
| Regression (predict a number) | none (linear) | Mean Squared Error (MSE) | `nn.MSELoss()` |
| Regression with outliers | none | Huber loss | `nn.HuberLoss()` |
| Binary classification (yes/no) | 1 neuron (a raw score, called a **logit**) | Binary Cross-Entropy (BCE) | `nn.BCEWithLogitsLoss()` |
| Multi-class classification | one neuron per class (logits) | Cross-Entropy (CE) | `nn.CrossEntropyLoss()` |

### 2.3 The formulas
**MSE** (average squared error):

```
MSE = (1/N) Σ (ŷᵢ − yᵢ)²
```
Squaring makes big mistakes count much more. One huge outlier can dominate it, which is why Huber loss (quadratic for small errors, linear for large ones) exists.

**Binary cross-entropy** (y is 0 or 1, ŷ is a probability between 0 and 1):

```
BCE = −[ y·log(ŷ) + (1 − y)·log(1 − ŷ) ]
```
If y = 1 only the first term is active: the loss is −log(ŷ), which is small when ŷ is near 1 and huge when ŷ is near 0. A confident wrong answer is punished heavily.

**Cross-entropy for K classes:** with softmax probabilities p₁...p_K and the true class c, the loss is **−log(p_c)**. Only the probability given to the *correct* class matters.

**Softmax** turns K raw scores (logits) into K probabilities that add up to 1:

```
softmax(zᵢ) = e^zᵢ / Σⱼ e^zⱼ
```

### 2.4 The most important PyTorch rule about losses
- `nn.BCEWithLogitsLoss` = sigmoid + BCE in one stable step. **Give it raw logits. Do not add a sigmoid to the model.**
- `nn.CrossEntropyLoss` = log-softmax + negative log likelihood in one stable step. **Give it raw logits. Do not add a softmax to the model.**
- Doing it twice (softmax inside the model *and* `CrossEntropyLoss`) is a classic bug. The model still trains, but worse, because the loss sees squashed values.
- You apply sigmoid or softmax yourself **only when you want probabilities** for prediction.

**Target shapes and types (a very common error):**

| Loss | Prediction shape | Target shape | Target dtype |
|---|---|---|---|
| `BCEWithLogitsLoss` | (N, 1) or (N,) | same shape as prediction | **float** (0.0 / 1.0) |
| `CrossEntropyLoss` | (N, K) | (N,) class indices | **long** (int64) |
| `MSELoss` | (N, 1) | (N, 1) | float |

If you get a shape mismatch with BCE, use `y.float().unsqueeze(1)` to turn (N,) into (N, 1).

---

## Part 3. Gradient descent

### 3.1 The idea (blindfolded hiker)
You stand on a hill blindfolded and want the valley. You feel the slope under your feet (the **gradient**) and step downhill (the **learning rate** sets the step size). Repeat until the ground is flat.

```
w_new = w_old − η × gradient          (η = learning rate)
```

The gradient points *uphill*, so you subtract it.

### 3.2 A worked example
Loss L(w) = (w − 3)². The minimum is at w = 3. The gradient is dL/dw = 2(w − 3). Start at w = 0 with η = 0.1.

| Step | Gradient 2(w − 3) | New w = w − 0.1 × gradient |
|---|---|---|
| 1 | 2(0 − 3) = −6 | 0 + 0.6 = **0.6** |
| 2 | 2(0.6 − 3) = −4.8 | 0.6 + 0.48 = **1.08** |
| 3 | 2(1.08 − 3) = −3.84 | 1.08 + 0.384 = **1.464** |

The steps shrink as the slope flattens, and w creeps towards 3.

### 3.3 The learning rate
- **Too small:** painfully slow.
- **Too large:** overshoots the valley, loss bounces or explodes (diverges).
- **Just right:** smooth decrease.

### 3.4 Three flavours: how much data per update?
| Variant | Data per update | Pros | Cons |
|---|---|---|---|
| Batch GD | the whole dataset | exact, stable gradient | slow, needs lots of memory |
| Stochastic GD (SGD) | 1 sample | fast updates, noise can escape bad spots | very noisy |
| **Mini-batch GD** | 32 to 256 samples | the best compromise, GPU-friendly | batch size must be chosen |

In practice "SGD" in PyTorch almost always means mini-batch SGD.

**Vocabulary:**
- **Epoch** = one full pass through the training data.
- **Iteration (step)** = one update of the weights (one mini-batch).
- If you have 1,000 samples and a batch size of 100, one epoch = 10 iterations.

### 3.5 Better optimizers (preview; full detail in Week 5)
- **Momentum** smooths the path by remembering past gradients.
- **Adam** adapts the learning rate per weight. **Default choice: Adam with lr = 0.001 and batch size 64.** Switch to SGD with momentum if you need to fine-tune.

---

## Part 4. Backpropagation

### 4.1 What backprop is
After the forward pass you have a loss. **Backpropagation** answers: *how much did each weight contribute to this loss?* It computes the gradient of the loss with respect to **every** weight, working backwards from the output. The tool is the **chain rule**.

**Chain rule:** if y = f(g(x)), then

```
dy/dx = (df/dg) × (dg/dx)
```

Multiply the local slopes along the path from the loss back to the weight.

### 4.2 A scalar chain, step by step
f(x) = (2x + 3)², at x = 1.

Break it into small steps (a **computational graph**):
- u = 2x + 3 → u = 5
- f = u² → f = 25

Backwards:
- df/du = 2u = 10
- du/dx = 2
- **df/dx = 10 × 2 = 20**

**Check with numerical differentiation:** (f(x + ε) − f(x − ε)) / (2ε) with a tiny ε gives 20.0000. This **gradient check** is how you verify a hand-written backward pass.

### 4.3 Backprop through a small network
Take a 2 → 2 → 1 network. Both layers use sigmoid, and the loss is BCE. Write z for pre-activations and a for activations.

**Forward:**
```
z1 = W1·x + b1        a1 = σ(z1)
z2 = W2·a1 + b2       ŷ  = σ(z2)
L  = BCE(ŷ, y)
```

**Backward (the four rules to remember):**
1. **Output error:** δ2 = ŷ − y. (This clean form appears because sigmoid + BCE cancel each other's awkward terms. With MSE there would be an extra factor ŷ(1 − ŷ).)
2. **Weight and bias of the last layer:** ∂L/∂W2 = δ2 · a1, ∂L/∂b2 = δ2.
3. **Send the error back one layer:** δ1 = (W2ᵀ δ2) ⊙ σ′(z1), where σ′(z1) = a1 (1 − a1).
4. **Weight and bias of the earlier layer:** ∂L/∂W1 = δ1 · xᵀ, ∂L/∂b1 = δ1.

Pattern: *gradient of a weight = (error at the neuron it feeds) × (the input that came through the weight).*

### 4.4 A full numeric example
x = (1, 2), W1 = [[0.1, 0.2], [0.3, 0.4]], b1 = 0, W2 = (0.5, 0.6), b2 = 0, y = 1.

**Forward:**
- z1 = (0.1×1 + 0.2×2, 0.3×1 + 0.4×2) = (0.5, 1.1)
- a1 = σ(z1) = (0.6225, 0.7503)
- z2 = 0.5×0.6225 + 0.6×0.7503 = 0.7614
- ŷ = σ(0.7614) = **0.6817**
- L = −log(0.6817) = **0.3832**

**Backward:**
- δ2 = ŷ − y = 0.6817 − 1 = **−0.3183**
- ∂L/∂W2 = δ2 · a1 = (−0.1982, −0.2388)
- δ1 = (W2 · δ2) ⊙ a1(1 − a1) = (0.5×(−0.3183), 0.6×(−0.3183)) ⊙ (0.2350, 0.1875) = **(−0.0374, −0.0358)**
- ∂L/∂W1 = δ1 · xᵀ = [[−0.0374, −0.0748], [−0.0358, −0.0716]]

A numerical check on W1[0][0] gives −0.03741, which matches.

**One update with η = 0.5** (w ← w − η × gradient):
- W2 = (0.5 + 0.0991, 0.6 + 0.1194) = (0.5991, 0.7194)
- W1 = [[0.1187, 0.2374], [0.3179, 0.4358]]
- New loss = **0.3305** (down from 0.3832). One step already helped.

### 4.5 Why backprop is efficient
It reuses the δ from the layer above for the layer below ("memoization"). One backward sweep gives *all* gradients, at about the cost of one extra forward pass.

### 4.6 In PyTorch you do not write backprop yourself
`loss.backward()` runs it for you (autograd, Week 1 Part 6.7). But you must be able to do it by hand for small networks, because exams ask for it.

---

## Part 5. The XOR problem (why hidden layers are necessary)

| x1 | x2 | AND | OR | XOR |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

AND and OR are **linearly separable**: one straight line splits the 0s from the 1s. XOR is not: the two 1s sit on opposite corners, and no single line separates them. In 1969 Minsky and Papert proved a single-layer network cannot solve XOR, which nearly stopped neural network research for a decade. The fix is a **hidden layer**.

### 5.1 Hand-built solution (forward pass)
Use a step activation (1 if the input is positive, else 0). XOR = "OR but not AND".
- Hidden neuron h1 = step(x1 + x2 − 0.5)  (this is OR)
- Hidden neuron h2 = step(x1 + x2 − 1.5)  (this is AND)
- Output y = step(h1 − h2 − 0.5)

| x1 | x2 | h1 (OR) | h2 (AND) | y |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | step(−0.5) = 0 |
| 0 | 1 | 1 | 0 | step(0.5) = 1 |
| 1 | 0 | 1 | 0 | step(0.5) = 1 |
| 1 | 1 | 1 | 1 | step(−0.5) = 0 |

The hidden layer *re-maps* the four points into a space where one line can separate them. That is the whole idea of hidden layers.

### 5.2 Learning XOR with backprop (no hand-crafting)
Start from random weights, use sigmoid, BCE and full-batch gradient descent with η = 1 for 10,000 epochs (tested in NumPy):
- With **2 hidden neurons** it solves XOR **most of the time but not always**. In a re-run with seeds 0 to 9 it succeeded 9 times out of 10; the failed run gets stuck with outputs near 0.5. The exact count depends on the seed and the initialization. **Bad luck with the starting weights is real.**
- With **4 hidden neurons** it solved XOR for 10 out of 10 starts (re-checked).

**Lesson:** more hidden neurons make training more reliable. A different random start can change the result. This is also why weight initialization matters (Part 6.5).

### 5.3 One more fact from Week 1
A **single** neuron with the non-monotonic activation f(z) = z² *can* represent XOR (weights w1 = 1, w2 = −1, b = 0 gives z = x1 − x2, and z² is exactly XOR). The "one neuron cannot do XOR" rule holds only for monotonic or step-like activations.

---

## Part 6. Project 1: Customer churn prediction (binary classification)

**The problem:** a telecom company wants to know which customers will cancel (churn = 1) or stay (0). If it predicts early, it can offer a discount.

| Feature | Type | Example |
|---|---|---|
| Tenure (months) | numerical | 12, 36, 72 |
| Monthly charges | numerical | 29.85, 89.10 |
| Total charges | numerical | 357.20 |
| Contract type | categorical | month-to-month, 1 year, 2 year |
| Gender | categorical | Male / Female |
| Churn (target) | binary | Yes / No |

**Pipeline:** load and explore → preprocess (encode categories, scale numbers, fix missing values) → stratified train/test split → build the network → set the initialization, loss and optimizer → train → evaluate.

### 6.1 Preprocessing
**Step 1. Encode categorical features.** A network needs numbers, not strings.
- **Label encoding** (Male → 0, Female → 1) is fine for two classes, or for ordered classes.
- **One-hot encoding** (a column per category) for unordered classes with more than two values. Any two different one-hot vectors have a dot product of 0 (they are orthogonal), so no fake order is invented.

**Step 2. Standardize numerical features:** x' = (x − mean) / std.
Why: total charges (about 8,000) would drown out tenure (0 to 72), making training slow and unstable. After standardizing, every feature has mean 0 and standard deviation 1.

**The golden rule (avoid data leakage):** compute the mean and std on the **training set only**, then use those *same* numbers to transform the validation and test sets.

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # learns mean/std from train
X_test  = scaler.transform(X_test)        # reuses the train mean/std
```

**Step 3. Stratified train/test split.** Churners may be only 20% of customers. A stratified split keeps that 20% in both sets.

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
```

### 6.2 Tensors and DataLoader
```python
import torch
from torch.utils.data import TensorDataset, DataLoader

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)  # (N,) -> (N, 1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                          batch_size=64, shuffle=True)
```
`DataLoader` gives you shuffled mini-batches automatically. Shuffle the training set, not the test set.

### 6.3 The model
Architecture: input(5) → 64 → ReLU → Dropout(0.3) → 32 → ReLU → Dropout(0.2) → 1.

```python
import torch.nn as nn

class ChurnNet(nn.Module):
    def __init__(self, n_in=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),   nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),            # NO sigmoid here
        )
    def forward(self, x):
        return self.net(x)               # returns a raw logit
```

**Parameter count:** (5×64 + 64) + (64×32 + 32) + (32×1 + 1) = 384 + 2,080 + 33 = **2,497**. (Dropout and ReLU have no parameters.)

**Why no sigmoid at the end?** `BCEWithLogitsLoss` applies it internally in a numerically stable way. A separate sigmoid followed by plain BCE can hit log(0).

### 6.4 Loss, optimizer, accuracy
```python
model = ChurnNet()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# optional: halve the learning rate every 30 epochs
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
```

**From logit to prediction:** `prob = torch.sigmoid(logit)`, then `pred = (prob > 0.5).float()`. Equivalent: a logit above 0 means probability above 0.5.

### 6.5 Weight initialization
Bad starting weights make signals **explode** or **vanish** as they pass through layers. Good initialization keeps the signal size stable.

| Method | Variance of weights | Best for |
|---|---|---|
| Xavier / Glorot | 2 / (fan_in + fan_out) | sigmoid, tanh |
| He / Kaiming | 2 / fan_in | ReLU (the usual choice) |
| All zeros | 0 | **never for weights** |

(fan_in = number of inputs to the layer, fan_out = number of outputs.)

**Never initialize all weights to zero (the symmetry problem).** Every neuron in a layer would compute the same thing, receive the same gradient and get the same update, so they stay identical forever. A "256-neuron layer" then behaves like one neuron. (Biases may be zero. Weights may not.)

```python
for m in model.modules():
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')   # He init
        nn.init.zeros_(m.bias)
```

### 6.6 The training loop
```python
for epoch in range(100):
    model.train()
    for xb, yb in train_loader:
        logits = model(xb)               # forward
        loss = criterion(logits, yb)     # loss
        optimizer.zero_grad()            # clear old gradients
        loss.backward()                  # backprop
        optimizer.step()                 # update weights
    scheduler.step()
```
The order inside the loop is always: **forward → loss → zero_grad → backward → step.**

### 6.7 Evaluation: why accuracy alone is a trap
```python
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(X_test_t))
    preds = (probs > 0.5).float()
```
**The trap:** if 90% of customers stay, a model that always says "stay" has **90% accuracy and catches 0% of churners.** So use the **confusion matrix** and the metrics built from it.

| | Predicted churn | Predicted stay |
|---|---|---|
| **Actually churned** | TP (caught) | FN (missed a churner) |
| **Actually stayed** | FP (false alarm) | TN |

```
Accuracy  = (TP + TN) / total
Precision = TP / (TP + FP)      "of the people I flagged, how many really churned?"
Recall    = TP / (TP + FN)      "of the real churners, how many did I catch?"
F1        = 2 · P · R / (P + R) "one number balancing precision and recall"
```

**Worked example:** TP = 40, FP = 10, FN = 20, TN = 130 (total 200).
- Accuracy = 170 / 200 = 0.85
- Precision = 40 / 50 = **0.80**
- Recall = 40 / 60 = **0.667**
- F1 = 2 × 0.8 × 0.667 / (0.8 + 0.667) = **0.727**

For churn, **recall usually matters most** (missing a churner loses a customer). You can trade precision for recall by lowering the 0.5 threshold.

---

## Part 7. Project 2: Fashion MNIST (multi-class classification with an MLP)

**The data:** 70,000 grayscale 28×28 images of 10 clothing types (60,000 train, 10,000 test): 0 T-shirt, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot.

### 7.1 Data processing
```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

transform = transforms.Compose([
    transforms.ToTensor(),                       # PIL image -> tensor in [0, 1], shape (1, 28, 28)
    transforms.Normalize((0.2860,), (0.3530,)),  # (x - mean) / std; one value because 1 channel
])
full_train = datasets.FashionMNIST('./data', train=True,  download=True, transform=transform)
test_set   = datasets.FashionMNIST('./data', train=False, download=True, transform=transform)
train_set, val_set = random_split(full_train, [50000, 10000])

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=256)
test_loader  = DataLoader(test_set,  batch_size=256)
```
**Three things that cost marks:**
- You must **pass `transform=transform`** to the dataset. If you forget, the dataset returns raw PIL images, not tensors.
- `Normalize` works on tensors, so it comes **after** `ToTensor()`. Reversing the order is an error.
- One-channel images need one mean and one std (the trailing comma makes a tuple). Three values are for RGB.

### 7.2 The model (784 → 256 → 128 → 10)
```python
class FashionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                       # (N,1,28,28) -> (N,784)
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 10),                 # raw logits, NO softmax
        )
    def forward(self, x):
        return self.net(x)
```
**Parameters:** (784×256 + 256) + (256×128 + 128) + (128×10 + 10) = 200,960 + 32,896 + 1,290 = **235,146**.

**What happens to one image:** 784 pixel values → layer 1 (256 neurons, about half stay active after ReLU) → layer 2 (128) → 10 logits. Softmax turns the 10 logits into 10 probabilities that sum to 1. The predicted class is the largest one (`argmax`).

### 7.3 Loss and training
```python
criterion = nn.CrossEntropyLoss()        # expects logits and class indices (long)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```
It is the same loop as churn, with `CrossEntropyLoss` instead of BCE and 10 output classes.

### 7.4 Training and validation loop together
```python
def run_epoch(loader, train):
    model.train(train)                    # train mode or eval mode
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
    return total_loss / n, correct / n

for epoch in range(20):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)
    print(epoch, tr_loss, va_loss, va_acc)
```

### 7.5 Overfitting: read the train/validation gap
Always watch **both** train loss and validation loss.

| What you see | Meaning | Fix |
|---|---|---|
| Both high | **Underfitting**: the model is too simple or has not trained enough | bigger model, train longer |
| Both go down together | healthy | continue |
| Train loss keeps falling, **validation loss starts rising** | **Overfitting**: it is memorizing the training set | more data, dropout, early stopping, weight decay, data augmentation |

### 7.6 The fixes for overfitting
**Dropout.** During training, randomly switch off each neuron with probability p, fresh on every batch. The network cannot rely on any single neuron, so it learns robust features.
- `nn.Dropout(p=0.3)` drops 30% of the neurons in that layer.
- The choice of dropped neurons is **random each step**. Which neurons were dropped last epoch tells you nothing about the next one.
- In **training mode** the survivors are scaled up by 1/(1 − p) (so the total signal stays the same). In **`eval()` mode no neuron is dropped** and no scaling is needed.
- Dropout and `model.eval()`: forgetting `model.eval()` at test time leaves dropout on, and predictions become random and noisy.

**Early stopping.** Track validation loss. If it has not improved for N epochs (the **patience**), stop and go back to the best saved weights.

```python
best, bad, patience = float('inf'), 0, 5
for epoch in range(200):
    ...                                   # train one epoch, compute va_loss
    if va_loss < best:
        best, bad = va_loss, 0
        torch.save(model.state_dict(), 'best.pt')
    else:
        bad += 1
        if bad >= patience:
            break
model.load_state_dict(torch.load('best.pt'))
```

**Weight decay (L2 regularization).** Adds a penalty on large weights: `torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)`. Smaller weights give smoother functions that overfit less.

**More data / data augmentation.** Randomly flip, rotate or add noise to training images, so the model sees many variants. **Augment the training set only, never the test set.** Noise-adding augmentation helps against overfitting; a fixed transform with no randomness does not.

### 7.7 Final evaluation
Only after choosing the model on the validation set, run the **test set once**. The test set is the exam you do not peek at. Reporting the test accuracy tells you how it will do on new data.

---

## Part 8. Common errors in Week 2 (and what causes them)

| Symptom | Cause | Fix |
|---|---|---|
| Loss is `nan` | learning rate too large; or `log(0)` from sigmoid + plain BCE | smaller lr; use `BCEWithLogitsLoss` |
| Model trains but poorly | softmax/sigmoid added before `CrossEntropyLoss`/`BCEWithLogitsLoss` | remove it, give raw logits |
| `Expected scalar type Long` | CrossEntropy target is float | `y.long()` |
| `Expected Float` / shape mismatch with BCE | target is int or shape (N,) vs (N,1) | `y.float().unsqueeze(1)` |
| Test accuracy is much lower than train | overfitting, or test data scaled with its own mean/std | regularize; reuse train statistics |
| Random test predictions | forgot `model.eval()`, dropout still active | call `model.eval()` |
| Dataset returns images, not tensors | `transform` not passed to the dataset | `transform=transform` |
| All neurons learn the same thing | all weights initialized to zero | He/Xavier init |
| 90% accuracy but no churners found | imbalanced data judged by accuracy | precision, recall, F1, stratified split |
| Gradients wrong or growing | missing `zero_grad()` | call it each iteration (Week 1) |

---

## Part 9. Quick formula sheet

```
MSE            = (1/N) Σ (ŷ − y)²
BCE            = −[ y log ŷ + (1 − y) log(1 − ŷ) ]
CE (softmax)   = −log p_correct
softmax(zᵢ)    = e^zᵢ / Σ e^zⱼ

Gradient descent:  w ← w − η · ∂L/∂w
Chain rule:        dy/dx = (dy/dg)(dg/dx)

Sigmoid + BCE output error:  δ = ŷ − y
Backprop (2-layer):  δ1 = (W2ᵀ δ2) ⊙ σ′(z1),   ∂L/∂W = δ · (input)ᵀ,   ∂L/∂b = δ
Sigmoid derivative:  σ′(z) = σ(z)(1 − σ(z)), maximum 0.25 at z = 0

Accuracy  = (TP + TN) / total
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2PR / (P + R)

Standardize:  x′ = (x − μ_train) / σ_train
He init variance = 2 / fan_in;  Xavier variance = 2 / (fan_in + fan_out)
Dropout (train): scale survivors by 1/(1 − p);  eval: no dropout

Parameters:  Linear(n_in, n_out) = n_in·n_out + n_out
  Churn 5→64→32→1 = 2,497     Fashion MLP 784→256→128→10 = 235,146
```

---

## Appendix A. Lecture map: nothing skipped (portal lectures 2.1 to 2.22)

| Lecture | Topic | Where in these notes |
|---|---|---|
| 2.1 | Universal Approximation Theorem | Part 1 |
| 2.2 | Forward pass and loss functions | Part 2 (and Appendix B for Huber) |
| 2.3 | Gradient descent | Part 3 |
| 2.4 | Customer churn: overview | Part 6 |
| 2.5 | Churn: data processing | Part 6.1 |
| 2.6 | Churn: NN packages and metrics | Parts 6.2 and 6.7 |
| 2.7 | Churn: NN implementation | Part 6.3 |
| 2.8 | Churn: weight initialization | Part 6.5 |
| 2.9 | Churn: training setup | Part 6.4 |
| 2.10 | Churn: training loop | Part 6.6 |
| 2.11 | Churn: evaluation | Part 6.7 |
| 2.12 | Backprop: scalar chain | Part 4.2 |
| 2.13 | Backprop: MLP | Parts 4.3 and 4.4 |
| 2.14 | XOR: introduction | Part 5 |
| 2.15 | XOR: forward pass | Part 5.1 |
| 2.16 | XOR: backpropagation | Part 5.2 |
| 2.17 | Fashion MNIST: overview and data | Part 7.1 |
| 2.18 | Fashion MNIST: MLP architecture | Part 7.2 |
| 2.19 | Fashion MNIST: forward pass | Part 7.2 |
| 2.20 | Fashion MNIST: training loop | Parts 7.3 and 7.4 |
| 2.21 | Fashion MNIST: validation and overfitting | Parts 7.5 and 7.6 |
| 2.22 | Fashion MNIST: full training | Parts 7.4 and 7.7 |

---

## Appendix B. Small additions from the lectures

**Huber loss** (the "robust" loss that appears in a past Quiz 2). It is quadratic for small errors and linear for large ones:

```
Huber(e) = ½ e²                  if |e| ≤ δ
         = δ ( |e| − ½ δ )       if |e| > δ        (e = prediction − target)
```
Worked example with δ = 1:
- e = 0.5 (small): ½ × 0.25 = **0.125** (behaves like MSE)
- e = 3 (large, an outlier): 1 × (3 − 0.5) = **2.5**, whereas squared error would give 9. The outlier is **down-weighted**.

**Why it is robust:** the gradient of the linear part is a constant (±δ), so one huge outlier cannot produce a huge update. It is **not** a loss that ignores large errors and it does **not** apply a logarithm. Compare: MSE punishes outliers heavily; MAE (mean absolute error) is robust but has a constant gradient even near the optimum; Huber combines the smooth quadratic near zero with the linear tail.

**The gradient-check formula** (lecture 2.13): `(f(x + ε) − f(x − ε)) / (2ε)` with a tiny ε. If your hand-derived gradient matches it, the backward pass is right.

**What "~50% of neurons active after ReLU" means** (lecture 2.19): after the first layer about half of the 256 pre-activations are negative and become 0, so about half the neurons output a non-zero value for a given image.

---

## Appendix C. Exam traps (from the Quiz PYQ patterns)

1. **Logits vs probabilities:** `CrossEntropyLoss` and `BCEWithLogitsLoss` take **raw logits**. A softmax or sigmoid inside the model before them is a bug.
2. **Target types and shapes:** CrossEntropy → class indices as `long`, shape (N). BCE → float, same shape as the prediction.
3. **Backprop by hand:** forward first (store z and a for every layer), then δ at the output, then pass it back with the weights and the activation derivative. Write the sign of the update: w ← w − η × gradient.
4. **Sigmoid + BCE:** the output δ is **ŷ − y**. With MSE and sigmoid there is an extra ŷ(1 − ŷ) (at most 0.25).
5. **Accumulating gradients:** without `zero_grad()` gradients add up between iterations.
6. **`model.eval()`** before testing; dropout is random and off at test time; survivors are scaled by 1/(1 − p) in training.
7. **Data leakage:** fit the scaler on the training set only; stratify the split when classes are imbalanced.
8. **Accuracy is not enough** when classes are imbalanced: use precision, recall, F1 and the confusion matrix. Recall = TP/(TP + FN).
9. **Overfitting signature:** train loss falls while validation loss rises. Fixes: more data, dropout, early stopping, weight decay, augmentation.
10. **Weights must not all start at zero** (symmetry); He for ReLU, Xavier for sigmoid/tanh.
11. **Universal approximation** is an existence statement: it does not say how many neurons or that training will find them.
12. **Parameter counts:** n_in × n_out + n_out per Linear; ReLU, Dropout and Flatten have none.

---

## Extra coding topics (not covered by the video)

The freeCodeCamp video teaches the PyTorch workflow, but the quizzes also test things it never makes you code. Do these exercises in addition to the video sections. Each block is self-contained: paste it into a notebook cell and run it, and check that your output matches the comment marked "expected". Save them as `code/week02/extra.ipynb`.

### Extra 2.1: Backprop by hand, checked against autograd
**Why:** the exam asks for gradients of a small network. You must be able to get them on paper, then confirm with PyTorch.

**How:** take a 2-2-1 network (sigmoid hidden, sigmoid output, binary cross-entropy loss). Compute by hand, then compare with `loss.backward()`.

```python
import torch
torch.manual_seed(0)
x = torch.tensor([1.0, 0.5])
y = torch.tensor(1.0)
W1 = torch.tensor([[0.1, 0.2], [0.3, 0.4]], requires_grad=True)   # hidden weights (2x2)
b1 = torch.zeros(2, requires_grad=True)
W2 = torch.tensor([0.5, -0.6], requires_grad=True)                # output weights
b2 = torch.zeros(1, requires_grad=True)

h = torch.sigmoid(W1 @ x + b1)
yhat = torch.sigmoid(W2 @ h + b2)
loss = -(y * torch.log(yhat) + (1 - y) * torch.log(1 - yhat))
loss.backward()

# manual backprop
with torch.no_grad():
    delta2 = yhat - y                      # for sigmoid + BCE the output error is simply (yhat - y)
    gW2 = delta2 * h
    delta1 = delta2 * W2 * h * (1 - h)     # chain rule through the sigmoid
    gW1 = torch.outer(delta1, x)
print(torch.allclose(gW2, W2.grad), torch.allclose(gW1, W1.grad))   # expected: True True
```

### Extra 2.2: Train XOR from scratch with NumPy (no autograd)
**Why:** writing the update yourself makes backprop stop being magic.

```python
import numpy as np
rng = np.random.default_rng(1)
X = np.array([[0,0],[0,1],[1,0],[1,1]], float)
Y = np.array([[0],[1],[1],[0]], float)
sig = lambda z: 1/(1+np.exp(-z))
W1 = rng.normal(size=(2,4)); b1 = np.zeros(4)
W2 = rng.normal(size=(4,1)); b2 = np.zeros(1)
lr = 1.0
for epoch in range(10000):
    H = sig(X@W1 + b1)
    P = sig(H@W2 + b2)
    d2 = P - Y                           # BCE + sigmoid
    d1 = (d2@W2.T) * H * (1-H)
    W2 -= lr * H.T@d2 / 4;  b2 -= lr * d2.mean(0)
    W1 -= lr * X.T@d1 / 4;  b1 -= lr * d1.mean(0)
print(P.round(2).ravel())               # expected close to [0, 1, 1, 0]
```
**Then try:** change 4 hidden units to 2 and run with 10 different seeds. Count how often it solves XOR (it fails in some seeds).

### Extra 2.3: Logits and the two loss functions
**Why:** a classic exam error is giving probabilities to a loss that wants logits.

```python
import torch, torch.nn as nn
logits = torch.tensor([[2.0, 0.5, -1.0]]); target = torch.tensor([0])
ce = nn.CrossEntropyLoss()(logits, target)                       # takes raw logits
manual = -torch.log(torch.softmax(logits, 1)[0, 0])
print(ce.item(), manual.item())                                  # equal
z = torch.tensor([0.8]); t = torch.tensor([1.0])
print(nn.BCEWithLogitsLoss()(z, t).item(), nn.BCELoss()(torch.sigmoid(z), t).item())   # equal
```

### Extra 2.4: Dropout behaves differently in train and eval
```python
import torch, torch.nn as nn
d = nn.Dropout(0.5); x = torch.ones(10)
d.train(); print(d(x))     # about half zeros, survivors scaled to 2.0
d.eval();  print(d(x))     # unchanged
```

---

