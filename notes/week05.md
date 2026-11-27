# Week 5: Optimization (Convexity, Momentum, Adaptive Methods, Learning-Rate Schedules)

**How to use these notes:** training a network means *minimizing a loss*. Weeks 1-4 used plain gradient descent as a black box. Week 5 opens the box: what makes a landscape easy or hard (convexity, curvature, saddle points), and how smarter update rules (momentum, Adagrad, RMSProp, Adam) and learning-rate schedules travel across it faster. Most exam questions here are small calculations (a momentum step, an Adagrad sum), so the worked numbers below matter more than the words. **Appendix A** maps every portal lecture (5.1 to 5.8) to the part that covers it, **Appendix B** adds the lecture topics missing from Parts 1 to 10 (challenges, strong convexity and smoothness, convergence rates, Nesterov, AdamW, the demos, Adam from scratch, the optimizer showdown), and **Appendix C lists the exam traps** from the Quiz 2 papers.

---

## Part 1. The optimization problem and plain gradient descent

We have a loss L(θ) that depends on the parameters θ (all the weights). We want the θ that makes L smallest. The **gradient** ∇L points in the direction of steepest *increase*, so we step the opposite way:

```
θ ← θ − η ∇L(θ)          (η = learning rate)
```
- **η too small:** progress is painfully slow.
- **η too large:** steps overshoot, the loss oscillates or explodes.
- **Example:** f(x) = x², ∇f = 2x, η = 0.1, start x = 5. Each step multiplies x by 1 − 2(0.1) = 0.8: 4.0, 3.2, 2.56, 2.048, 1.638 … (it crawls towards 0). With η = 1 the factor is −1 and x just flips between 5 and −5 forever; with η > 1 it diverges.

**Why this is hard for deep networks:** the landscape of a network has millions of dimensions, is not a nice bowl, and the gradient comes from a noisy mini-batch.

---

## Part 2. Convexity

### 2.1 Convex sets and functions
- A **set** is convex if the straight line between any two of its points stays inside it. The intersection of two convex sets is convex; the **union need not be** (two separate blobs).
- A **function** f is **convex** if the line segment between any two points on its graph lies **on or above** the graph:

```
f( λx + (1−λ)y ) ≤ λ f(x) + (1−λ) f(y)        for all λ in [0,1]       (Jensen's inequality)
```
- **Concave** is the reverse (−f is convex). A straight line (affine function) is both convex and concave. A function with points violating the inequality in both directions is **neither**.

### 2.2 Tests for convexity
- **Second-derivative test (one variable):** f″(x) ≥ 0 everywhere ⇒ convex.
- **Hessian test (many variables):** a twice-differentiable f is convex **if and only if** its Hessian (matrix of second derivatives) is **positive semidefinite** at every point of the domain. Positive semidefinite means all eigenvalues ≥ 0 (every direction curves upward or is flat).

### 2.3 Standard examples
| Function | Convex? |
|---|---|
| x² , eˣ , \|x\| , x⁴ | yes |
| ax + b | yes (and concave) |
| −x² , log x (x > 0) | concave, not convex |
| x³ , sin x | neither (on the whole line) |
| x² − y² | neither (saddle) |
| sum of convex functions, max of convex functions | convex |

(\|x\| is convex even though it is not differentiable at 0: the V shape lies below its chords.)

### 2.4 Why convexity is wonderful
For a convex function **every local minimum is a global minimum**, and for a convex *differentiable* function every stationary point (∇f = 0) is a global minimizer. Gradient descent with a small enough step cannot get trapped.

**Careful with the reverse:** "every local minimum is a global minimum" does **not** imply convex (there are non-convex functions with only one minimum). Deep-network losses are **not convex**.

---

## Part 3. Stationary points, the Hessian and saddle points

A **stationary (critical) point** has ∇f = 0. There are three kinds:

| Hessian at that point | Kind |
|---|---|
| all eigenvalues > 0 (positive definite) | local minimum |
| all eigenvalues < 0 | local maximum |
| some > 0, some < 0 | **saddle point** |

**Example:** f(x, y) = x² − y². ∇f = (2x, −2y) = 0 at (0, 0). The Hessian is `[[2, 0], [0, −2]]`: eigenvalues +2 and −2 → **saddle point** (a minimum along x, a maximum along y; shaped like a horse saddle).

**Example in one variable:** f(x) = x³ has f′(0) = 0 but f″(0) = 0 and it keeps decreasing on the left: a stationary point that is **not** a minimum. This is a counterexample to "every stationary point is a minimum".

**Why saddle points matter:** in the high dimensions of deep learning, most stationary points are saddle points, not bad local minima. Near a saddle the gradient is tiny, so plain gradient descent crawls. Noise (SGD) and momentum help it escape.

---

## Part 4. Second-order information: Newton's method

Gradient descent uses only the slope. **Newton's method** also uses the curvature (Hessian H):

```
θ ← θ − H⁻¹ ∇L(θ)
```
- For a quadratic (bowl-shaped) function, Newton lands on the minimum in **one step**, whatever the shape. Example f = ½(x² + 25y²) from (10, 1): H = diag(1, 25), ∇f = (10, 25), H⁻¹∇f = (10, 1), so the new point is (0, 0).
- **Why it is not used for deep nets:** with n parameters H is n × n. For a million parameters that is 10¹² numbers, and inverting it costs about n³ operations. Also the Hessian may not be positive definite (saddles).
- **Condition number:** the ratio of the largest to smallest Hessian eigenvalue (25 in the example). A large ratio makes a long narrow valley; gradient descent zig-zags across it because one learning rate cannot suit both a steep and a flat direction. Momentum and adaptive methods are practical ways to cope without computing H.

---

## Part 5. SGD, mini-batches and noise (recap)

- **Batch GD** uses all data per step (exact gradient, slow). **SGD** uses one example (noisy, fast). **Mini-batch** uses 32-256 examples (the standard compromise).
- The noise is not all bad: it can shake the weights out of saddle points and sharp minima. But with a fixed η the loss keeps bouncing around the minimum, which motivates decaying the learning rate (Part 9).

---

## Part 6. Momentum

**Intuition:** a ball rolling downhill builds up speed and keeps going in a consistent direction; small bumps do not stop it. Momentum keeps a **velocity** v, a running memory of past gradients.

```
v ← β v + ∇L(θ)           (β ≈ 0.9: how much of the old velocity is kept)
θ ← θ − η v
```
Some books use the averaged form `v ← β v + (1 − β) ∇L`. The two differ by a constant factor (1 − β) in the size of v, so read which one a question uses.

### 6.1 Worked example
f(x) = x², η = 0.1, β = 0.9, start x = 5 (gradient 2x):

| step | v | x |
|---|---|---|
| 1 | 10 | 4.0 |
| 2 | 0.9×10 + 8 = 17 | 2.3 |
| 3 | 0.9×17 + 4.6 = 19.9 | 0.31 |
| 4 | 0.9×19.9 + 0.62 = 18.53 | −1.543 |

Momentum has already reached x = 0.31 after 3 steps (plain GD: 2.56) but **overshoots** past 0 and oscillates back. That is the price of speed.

### 6.2 Terminal velocity
On a perfectly flat slope with constant gradient g, the velocity grows until it stops changing: v = βv + g ⇒ **v = g / (1 − β)**.
- Standard form: the momentum step is **1/(1 − β) times** the plain GD step (β = 0.9 → 10 times larger).
- Averaged form (`(1−β) g`): the terminal velocity is just g, i.e. the **same** as GD (1× larger).

### 6.3 Properties
- Momentum **can speed up convergence even with a constant learning rate**. It is not necessary to decay the learning rate for momentum to help.
- It damps oscillations across narrow valleys (the zig-zag components cancel, the consistent component adds up).
- Nesterov momentum evaluates the gradient at the "looked-ahead" position θ − ηβv: a small correction that reacts earlier.
- β = 0 is plain SGD. Larger β = more memory (and more overshoot).

---

## Part 7. Adaptive learning rates: Adagrad, RMSProp, Adam

Problem: one learning rate for every parameter is wasteful. Some parameters have steep, frequent gradients; others (for example weights of rare words or sparse features) get small, rare gradients. Adaptive methods **give each parameter its own step size**, divided by the history of its gradient sizes.

### 7.1 Adagrad
Keep a running **sum** of squared gradients for each parameter:

```
G_t = G_{t−1} + g_t²
θ ← θ − η / (√G_t + ε) · g_t
```
- Large past gradients make G big ⇒ smaller steps. Rarely-updated (sparse) parameters keep a small G ⇒ larger effective steps. That is why Adagrad is great for **sparse features**.
- **Weakness:** G only ever grows, so the effective learning rate only ever **shrinks** (it can never increase) and eventually becomes so small that learning stops.
- **Worked example:** gradient 1 at every step, η = 1: steps 1/√1 = 1, 1/√2 = 0.707, 1/√3 = 0.577, 1/√4 = 0.5 … shrinking.
- **Worked example:** squared gradients 0.1, 1, 9, 25 over four steps ⇒ G₄ = 0.1 + 1 + 9 + 25 = **35.1**.

### 7.2 RMSProp
Fix Adagrad's dying learning rate by using an **exponentially decaying average** instead of the infinite sum:

```
s_t = ρ s_{t−1} + (1 − ρ) g_t²          (ρ ≈ 0.9)
θ ← θ − η / (√s_t + ε) · g_t
```
Old gradients are forgotten, so if a parameter starts getting much smaller gradients, s shrinks and its effective learning rate can **go back up**. Example, g = 1, 1, 0.1 with ρ = 0.9: s = 0.1, 0.19, 0.172 (the effective step factor 1/√s is 3.16, 2.29, 2.41: it rose again).

Summary: Adagrad's accumulator **sums** everything (never forgets); RMSProp's is a moving average that **converges to a recent-average** of squared gradients, **not** the total sum.

### 7.3 Adam
Adam = **momentum** (first moment) + **RMSProp** (second moment) + bias correction:

```
m_t = β₁ m_{t−1} + (1 − β₁) g_t              (moving average of gradients)
s_t = β₂ s_{t−1} + (1 − β₂) g_t²             (moving average of squared gradients)
m̂ = m_t / (1 − β₁ᵗ),   ŝ = s_t / (1 − β₂ᵗ)    (bias correction: m, s start at 0)
θ ← θ − η · m̂ / (√ŝ + ε)
```
Defaults: β₁ = 0.9, β₂ = 0.999, ε = 1e-8, η = 1e-3. **Bias correction** matters in the first steps: with m₀ = 0 the raw averages are far too small. With g = 2 on step 1: m = 0.2, s = 0.004, after correction m̂ = 2 and ŝ = 4, so the step is η · 2/2 = **η** (about the learning rate in size, whatever the scale of g).

Adam is the default optimizer for most deep learning. SGD with momentum often generalizes slightly better for CNNs but needs more tuning.

### 7.4 Comparison
| Method | Memory of past | Per-parameter rate | Typical weakness |
|---|---|---|---|
| SGD | none | no | slow in valleys |
| Momentum | gradients (velocity) | no | overshoot |
| Adagrad | sum of g² | yes | rate decays to zero |
| RMSProp | moving average of g² | yes | no momentum |
| Adam | both averages | yes | needs bias correction; may generalize slightly worse than tuned SGD |

---

## Part 8. Other practical details

- **Gradient clipping:** if the gradient norm exceeds a threshold, scale it down (`torch.nn.utils.clip_grad_norm_`). Stops exploding gradients.
- **Weight decay** (L2): adds a pull toward zero on weights (Week 2). In Adam, the correct version is AdamW (decoupled weight decay).
- **Good initialization and BatchNorm** keep the landscape well-behaved.

---

## Part 9. Learning-rate schedules

A large learning rate helps early (fast progress, escape saddles) and a small one helps late (settle into the minimum). A **schedule** changes η over training. It is separate from momentum, and the two are **used together**.

| Schedule | Rule | Example (η₀ = 0.1) |
|---|---|---|
| Step decay | multiply by γ every N epochs | γ = 0.5, N = 10: 0.1 for epochs 0-9, 0.05 for 10-19, 0.025 for 20-29 |
| Exponential decay | η = η₀ e^(−kt) | smooth shrinking |
| Cosine decay | η = ½ η₀ (1 + cos(π t / T)) | 0.1 → 0.05 at T/2 → 0 at T |
| Warm-up | start tiny, ramp up for the first few steps | stabilizes Adam and transformers |
| ReduceLROnPlateau | cut η when the validation loss stops improving | reactive |

Note: schedules do **not** keep a memory of past gradients (momentum and Adam do). A schedule only changes the number η as a function of time.

### 9.1 PyTorch
```python
model = nn.Linear(10, 1)

# SGD with momentum
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
# other optimizers
opt = torch.optim.Adagrad(model.parameters(), lr=0.01)
opt = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9)     # alpha is RMSProp's rho
opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))

# learning-rate schedules
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

for epoch in range(epochs):
    train_one_epoch()
    sched.step()                    # StepLR/Cosine: once per epoch, AFTER the optimizer steps
    # ReduceLROnPlateau needs the metric:  sched.step(val_loss)
    print(opt.param_groups[0]["lr"])        # current learning rate
```
Code order inside a batch: `zero_grad()` → forward → loss → `backward()` → `optimizer.step()`.

### 9.2 An optimizer in 6 lines (so you can follow any exam snippet)
```python
# SGD with momentum written by hand
v = 0
for step in range(100):
    g = grad(theta)
    v = beta * v + g
    theta = theta - lr * v
```

---

## Part 10. Quick formula sheet

```
GD:                θ ← θ − η g
Momentum:          v ← β v + g ;  θ ← θ − η v      terminal v = g/(1−β) → step is 1/(1−β) × GD
Averaged form:     v ← β v + (1−β) g               terminal v = g (same as GD)
Newton:            θ ← θ − H⁻¹ g                   (one step on a quadratic)
Adagrad:           G ← G + g² ;  θ ← θ − η g/(√G + ε)       G never decreases
RMSProp:           s ← ρ s + (1−ρ) g² ;  θ ← θ − η g/(√s + ε)
Adam:              m ← β₁m + (1−β₁)g ; s ← β₂s + (1−β₂)g² ; bias-correct; θ ← θ − η m̂/(√ŝ+ε)
                   defaults β₁=0.9, β₂=0.999, η=1e-3
Convex:            f(λx+(1−λ)y) ≤ λf(x)+(1−λ)f(y);   Hessian PSD ⇔ convex
Saddle:            ∇f = 0 and Hessian has eigenvalues of both signs;  x²−y² at (0,0)
Step decay:        η = η₀ γ^floor(t/N)
Cosine:            η = ½η₀(1+cos(πt/T))
```

---

## Appendix A. Lecture map: nothing skipped (portal lectures 5.1 to 5.8)

| Lecture | Topic | Where in these notes |
|---|---|---|
| 5.1 | Optimization in DL: challenges | Parts 1, 3, 4, 5 and Appendix B.1 |
| 5.2 | Convex optimization | Part 2 and Appendix B.2 |
| 5.3 | Gradient descent algorithm | Parts 1, 5, 9 and Appendix B.3 |
| 5.4 | Accelerating gradient descent | Parts 6 and 7 and Appendix B.4 |
| 5.5 | Gradient descent demo | Appendix B.5 |
| 5.6 | Accelerating gradient descent: demo | Appendix B.5 |
| 5.7 | Adam optimizer from scratch | Part 7.3 and Appendix B.6 |
| 5.8 | Neural network training: optimizer showdown | Appendix B.7 |

---

## Appendix B. Lecture topics not covered above

### B.1 The six challenges of deep-learning optimization (lecture 5.1)
| Challenge | What it means | Remedy |
|---|---|---|
| **Non-convexity** | many local minima, saddle points, flat regions | SGD noise, momentum, good initialization |
| **Saddle points** | gradient is zero but it is a minimum in some directions and a maximum in others | momentum, noise |
| **Ill-conditioning** | very different curvature in different directions: narrow valley. **Condition number κ = λ_max / λ_min**; κ ≈ 1 is easy, κ ≫ 1 zig-zags | momentum, adaptive methods, normalization |
| **Vanishing / exploding gradients** | the chain rule multiplies many numbers below / above 1 | ReLU, He/Xavier initialization, residual connections, gradient clipping, batch norm |
| **Sharp vs flat minima** | sharp minima generalize poorly (a small shift in the parameters changes the loss a lot), flat ones generalize better. SGD's noise tends to find flat ones | small batches, noise |
| **Mini-batch noise** | a batch of size B gives a gradient estimate whose **variance is proportional to 1/B** | trade-off: noise helps escape but slows exact convergence |

**Why saddle points dominate in high dimensions:** a critical point is a local minimum only if the Hessian is positive in **all** d directions. The chance of that falls exponentially with d, so in a million-parameter network almost all critical points are saddles.

**Optimization versus generalization:** the goal is not the lowest training loss at any cost (that can overfit) but a "good enough" minimum that generalizes.

**Exploding gradients are fixed by clipping the norm:**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # called after backward(), before step()
```

### B.2 Strong convexity and smoothness (lecture 5.2)
- **μ-strongly convex:** f(y) ≥ f(x) + ∇f(x)ᵀ(y − x) + (μ/2)‖y − x‖². The function curves up at least as fast as a bowl with curvature μ: a **unique** global minimum.
- **L-smooth:** ‖∇f(x) − ∇f(y)‖ ≤ L‖x − y‖. The gradient cannot change faster than L, so the curvature is at most L. This tells you the **largest safe learning rate: η ≤ 1/L** guarantees no divergence.
- **Condition number κ = L / μ** controls the speed: with η = 1/L gradient descent converges at rate **(1 − μ/L)ᵗ = (1 − 1/κ)ᵗ**.
- **Convex does not mean strongly convex:** f(x) = x⁴ and f(x) = |x| are convex but not strongly convex.

**Worked example (recomputed):** f(x, y) = ½(x² + 25y²). The curvatures are 1 and 25, so μ = 1, L = 25, κ = 25.
- Safe step: η ≤ 1/L = 0.04. Gradient descent is stable for any **η < 2/L = 0.08**: it converges for 0.04, 0.05 and 0.079 and **diverges at 0.081 and 0.09**.
- With η = 1/L the error shrinks by about 0.96 per step. To shrink the error 1,000 times takes ln(1000) / (−ln 0.96) ≈ **170 steps**.

### B.3 Convergence rates (lecture 5.3)
| Setting | Rate | Notes |
|---|---|---|
| Convex, L-smooth | O(1/T) | sublinear; η ≤ 1/L |
| Strongly convex, L-smooth | O((1 − μ/L)ᵀ) | linear (exponential decay); κ = L/μ |
| Non-convex, L-smooth | O(1/√T) | reaches a **stationary point** (∇L ≈ 0), not necessarily a minimum |
| SGD (convex) | O(1/√T) | slower because of variance; needs a decaying learning rate |

**The three update rules side by side:**
```
Batch GD:        θ ← θ − η · (1/N) Σ_i ∇ℓ_i         all N samples, exact gradient, slow, memory heavy
SGD:             θ ← θ − η · ∇ℓ_i                    one random sample: unbiased (E[∇ℓ_i] = ∇L) but high variance
Mini-batch SGD:  θ ← θ − η · (1/B) Σ_{j in batch} ∇ℓ_j        what everyone uses
```

### B.4 More on the accelerated methods (lecture 5.4)
**Nesterov accelerated gradient (NAG):** compute the gradient at the **look-ahead position** (where momentum is about to take you), not the current one.
```
θ_look = θ_t − η β v_{t−1}
v_t    = β v_{t−1} + ∇L(θ_look)
θ_{t+1} = θ_t − η v_t
```
It reacts earlier if momentum is overshooting, so it overshoots a little less than ordinary momentum. (Implementations differ in details, read what the question gives.)

**AdamW:** Adam with **decoupled weight decay**. Plain Adam with L2 regularization adds λw to the gradient, so the adaptive division by √v **also shrinks the penalty** for parameters with large gradients. AdamW applies the decay directly to the weights, **after** the adaptive step, so regularization is the same for every parameter:
```
AdamW:  θ ← θ − η ( m̂ / (√ŝ + ε) + λ θ )
```
Most large language models are trained with AdamW.

**Optimizer comparison with the "best for" column:**
| Optimizer | Adaptive LR? | Momentum? | Best for |
|---|---|---|---|
| SGD | no | no | simple, with a schedule |
| SGD + momentum | no | yes | CNNs, with tuning |
| AdaGrad | yes | no | sparse data (NLP) |
| RMSProp | yes | no | RNNs, non-stationary problems |
| Adam | yes | yes | default for most tasks |
| AdamW | yes | yes | Transformers, fine-tuning |

**Practical recommendation:** start with AdamW (lr 1e-3 or 3e-4). For better generalization on image classification try SGD + momentum (lr 0.1, momentum 0.9) with a cosine schedule: SGD often generalizes better than Adam on CNNs but needs more tuning.

### B.5 What the demos show (lectures 5.5 and 5.6)
**Gradient descent on an ill-conditioned surface (a narrow canyon):** plain GD **oscillates across** the steep direction and makes slow progress along the flat one. Making the surface worse conditioned makes it zig-zag more.

**Optimizers on the same surface:**
| Optimizer | Observed behaviour |
|---|---|
| SGD | strong oscillation in the steep direction, slow progress along the valley, many iterations |
| SGD + momentum | oscillation damped, progress along the valley accelerated, much faster; may overshoot at first |
| Nesterov | like momentum but smoother, a little less overshoot |
| RMSProp | per-parameter rates: smaller steps in the steep direction, larger in the flat one; nearly a straight path |
| Adam | momentum smoothing plus adaptive rates: fast and smooth, a small wobble early (bias correction) |

### B.6 Adam from scratch (lecture 5.7)
```python
m = v = 0                                     # first and second moment estimates start at zero
for t in range(1, T + 1):
    g = grad(theta)
    m = beta1 * m + (1 - beta1) * g           # momentum (average of gradients)
    v = beta2 * v + (1 - beta2) * g * g       # average of squared gradients
    m_hat = m / (1 - beta1 ** t)              # bias correction
    v_hat = v / (1 - beta2 ** t)
    theta = theta - lr * m_hat / (v_hat ** 0.5 + eps)
```
**Why bias correction:** m and v start at 0, so early on they are too small. At t = 1: m₁ = 0.1 g₁ (biased toward 0), corrected m̂₁ = 0.1 g₁ / (1 − 0.9) = **g₁**. As t grows, β^t → 0 and the correction becomes 1 (no effect).

**Check (recomputed):** with lr = 0.1 and gradient 2.0 on two successive steps, starting at w = 1.0, both PyTorch's `Adam` and the code above give **w = 0.8**: each early step moves by about the learning rate, whatever the size of the gradient.

**Adam vs AdamW** in one line: Adam + L2 puts the penalty inside the gradient (and so inside the adaptive scaling); AdamW decays the weights separately.

**Adagrad check (recomputed):** gradient 1 every step with lr = 1: the steps are 1.0, 0.707, 0.577, 0.5, i.e. 1/√t. They only shrink.

### B.7 Optimizer showdown on a real task (lecture 5.8)
Concentric-circles classification (a network must learn a non-linear boundary). Typical results from the lecture page (approximate; your numbers will vary):

| Optimizer | Final loss | Test accuracy | Convergence |
|---|---|---|---|
| SGD | ~0.45 | ~78% | slow, oscillating |
| Momentum | ~0.12 | ~92% | faster, smoother |
| Nesterov | ~0.10 | ~93% | a little better than momentum |
| Adagrad | ~0.30 | ~85% | quick start, stalls early |
| RMSProp | ~0.05 | ~96% | fast, adaptive |
| Adam | ~0.03 | ~97% | fast, stable |
| AdamW | ~0.04 | ~97% | like Adam, better generalization |

**Practical selection rules**
- Default: AdamW (lr 1e-3 to 3e-4).
- CNNs: SGD + momentum + cosine schedule often wins in the end.
- Transformers/NLP: AdamW with warm-up and linear decay.
- Small datasets: SGD often generalizes better (less overfitting).
- **Debugging:** if training will not converge, try Adam first. If Adam cannot optimize it either, the bug is in the model or data, not the optimizer.

**Learning-rate scheduler facts (recomputed in PyTorch):** `ReduceLROnPlateau(factor=0.5, patience=2)` tolerates 2 epochs with no improvement and cuts the rate on the **third** bad epoch. With validation losses 1.0, 0.9, 0.95, 0.95, 0.95, 0.95 the rate stays at 0.1 for the first four epochs and drops to 0.05 on the fifth. **`patience` = how many epochs with no improvement are tolerated before the learning rate is reduced.** (It is not the number of epochs the rate stays frozen, and it does not restart training.)

---

## Appendix C. Exam traps (from the Quiz 2 PYQ patterns)

1. **What does momentum fix?** Zig-zag oscillation in narrow valleys (consecutive gradients flip direction in the steep direction and add up in the consistent one). It does **not** fix vanishing gradients caused by activations, and it does not by itself prevent overfitting.
2. **Momentum step size:** terminal velocity g/(1 − β) in the standard form, so the step is 1/(1 − β) times the plain step (10× for β = 0.9). In the averaged form it is the same as GD. Check which form the question uses.
3. **Adagrad vs RMSProp:** Adagrad **sums** all squared gradients (rate only ever shrinks); RMSProp uses an **exponential moving average** (rate can recover).
4. **Adam = momentum + RMSProp + bias correction.** Defaults β₁ = 0.9, β₂ = 0.999, ε = 1e-8, lr = 1e-3.
5. **Convex facts:** every local minimum is a global minimum; Hessian positive semidefinite ⇔ convex; union of convex sets need not be convex; sum and max of convex functions are convex; x³ and sin x are neither; neural-network losses are not convex.
6. **Saddle point:** gradient zero, Hessian with both positive and negative eigenvalues (x² − y² at the origin).
7. **Learning rate:** too small is slow, too large oscillates or diverges. Stable for η < 2/L on a quadratic; η ≤ 1/L is the safe rule.
8. **Batch size:** smaller batch → noisier gradient (variance ∝ 1/B), can escape sharp minima and saddles, but noisier convergence. Batch GD is exact but slow and memory heavy. SGD with batch size 1 is the noisiest setting.
9. **Schedulers change η only.** They keep no memory of past gradients (momentum and Adam do), and they are used **together** with momentum.
10. **`ReduceLROnPlateau` patience** counts bad epochs before the cut (see B.7).
11. **Code order in a batch:** `zero_grad()` → forward → loss → `backward()` → `optimizer.step()`; `scheduler.step()` after the epoch (with the metric for ReduceLROnPlateau).
12. **Newton's method** needs the Hessian (n × n), so it is too costly for deep networks; on a quadratic it lands on the minimum in one step.

---

## Extra coding topics (not covered by the video)

The freeCodeCamp video teaches the PyTorch workflow, but the quizzes also test things it never makes you code. Do these exercises in addition to the video sections. Each block is self-contained: paste it into a notebook cell and run it, and check that your output matches the comment marked "expected". Save them as `code/week05/extra.ipynb`.

### Extra 5.1: All optimizers by hand on one function
**Why:** if you can write the update rule, every optimizer question becomes easy.

```python
import numpy as np
def f(w):  return 0.5*(w[0]**2 + 25*w[1]**2)          # a long narrow valley
def g(w):  return np.array([w[0], 25*w[1]])

def run(update, steps=60):
    w = np.array([10.0, 1.0]); state = {}; path = [w.copy()]
    for t in range(1, steps+1):
        w = update(w, g(w), state, t); path.append(w.copy())
    return np.array(path)

def gd(w, gr, s, t, lr=0.03): return w - lr*gr
def momentum(w, gr, s, t, lr=0.03, b=0.9):
    s['v'] = b*s.get('v', 0) + gr;  return w - lr*s['v']
def adagrad(w, gr, s, t, lr=1.0, eps=1e-8):
    s['G'] = s.get('G', 0) + gr**2;  return w - lr*gr/(np.sqrt(s['G'])+eps)
def rmsprop(w, gr, s, t, lr=0.3, rho=0.9, eps=1e-8):
    s['s'] = rho*s.get('s', 0) + (1-rho)*gr**2;  return w - lr*gr/(np.sqrt(s['s'])+eps)
def adam(w, gr, s, t, lr=0.5, b1=0.9, b2=0.999, eps=1e-8):
    s['m'] = b1*s.get('m', 0) + (1-b1)*gr
    s['s'] = b2*s.get('s', 0) + (1-b2)*gr**2
    mh = s['m']/(1-b1**t); sh = s['s']/(1-b2**t)
    return w - lr*mh/(np.sqrt(sh)+eps)

import matplotlib.pyplot as plt
for name, fn in [('GD',gd),('Momentum',momentum),('Adagrad',adagrad),('RMSProp',rmsprop),('Adam',adam)]:
    p = run(fn); plt.plot([f(w) for w in p], label=name)
    print(name, round(f(p[-1]), 4))
plt.yscale('log'); plt.legend(); plt.xlabel('step'); plt.ylabel('loss'); plt.show()
```
**Then try:** change each learning rate and watch which method blows up or crawls.

### Extra 5.2: The worked numbers from the notes
```python
x, v, lr, b = 5.0, 0.0, 0.1, 0.9
for _ in range(4):
    g = 2*x; v = b*v + g; x -= lr*v; print(round(v,3), round(x,3))   # 10 4.0 | 17 2.3 | 19.9 0.31 | 18.53 -1.543
G = 0
for gsq in [0.1, 1, 9, 25]: G += gsq
print(G)                                                           # 35.1
```

### Extra 5.3: Hessian and saddle point
```python
import torch
f = lambda v: v[0]**2 - v[1]**2
H = torch.autograd.functional.hessian(f, torch.zeros(2))
print(H, torch.linalg.eigvalsh(H))                                 # eigenvalues -2 and 2: a saddle
```

### Extra 5.4: Learning-rate schedules
```python
import torch, matplotlib.pyplot as plt
def curve(make):
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    sch = make(opt); lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]['lr']); opt.step(); sch.step()
    return lrs
plt.plot(curve(lambda o: torch.optim.lr_scheduler.StepLR(o, 20, 0.5)), label='step')
plt.plot(curve(lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, 100)), label='cosine')
plt.plot(curve(lambda o: torch.optim.lr_scheduler.ExponentialLR(o, 0.97)), label='exponential')
plt.legend(); plt.show()
```

### Extra 5.5: Compare the real PyTorch optimizers on a small network
```python
import torch, torch.nn as nn
torch.manual_seed(0)
X = torch.randn(512, 10); y = (X[:, :3].sum(1, keepdim=True) > 0).float()
def train(make_opt, epochs=100):
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(10,16), nn.ReLU(), nn.Linear(16,1)); opt = make_opt(m.parameters())
    for _ in range(epochs):
        loss = nn.BCEWithLogitsLoss()(m(X), y); opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()
for name, mk in [('SGD', lambda p: torch.optim.SGD(p, 0.1)),
                 ('Momentum', lambda p: torch.optim.SGD(p, 0.1, momentum=0.9)),
                 ('Adagrad', lambda p: torch.optim.Adagrad(p, 0.1)),
                 ('RMSProp', lambda p: torch.optim.RMSprop(p, 0.01)),
                 ('Adam', lambda p: torch.optim.Adam(p, 0.01))]:
    print(name, round(train(mk), 4))
```

---

