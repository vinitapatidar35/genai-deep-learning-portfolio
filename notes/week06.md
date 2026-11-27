# Week 6: Generative Models (Autoencoders, VAE, GAN, Flows, Diffusion) and How to Evaluate Them

**How to use these notes:** until now every model *recognized* things (is this a shirt or a shoe?). Generative models *create* things (draw a new shirt). First learn the idea (Parts 1-2), then the three big families in order of importance for the exam: autoencoders/VAE (Parts 3-4), **GANs (Part 5, the most examined)**, then flows and diffusion (Parts 6-7). Part 8 covers the **metrics** (perplexity, BLEU, FID, IS, CLIP score, KL) which appear in almost every paper. **Appendix A** maps every study-page lecture (6.1 to 6.22) to the part that covers it and says which lectures are on the portal list, **Appendix B** adds everything missing from Parts 1 to 10 (latent-space properties, taxonomy, the Fashion MNIST GAN project, DCGAN, WGAN, conditional GAN, Beta-VAE, VQ-VAE, BiGAN, the 2-D circle projects), and **Appendix C lists the exam traps** from the Quiz 2 papers.

---

## Part 1. Discriminative versus generative

- **Discriminative model:** learns p(y | x), "given this image, which class?". It draws a boundary between classes. Everything in Weeks 1-5.
- **Generative model:** learns p(x), the **distribution of the data itself** (or p(x | y) for class-conditional generation). Once you have it you can **sample** brand-new data that looks like the training data.

Think of it as: a discriminative model is an art critic who can tell a Monet from a Picasso; a generative model is a painter who can paint a new Monet.

**Uses:** image, text and music synthesis, data augmentation, denoising, super-resolution, anomaly detection (what the model finds improbable).

**The four families** (all learn to turn simple random numbers into realistic data, they differ in how they are trained):

| Family | Trained by | Strength | Weakness |
|---|---|---|---|
| Autoencoder / VAE | reconstruction + KL | stable, meaningful latent space | blurry samples |
| GAN | generator vs discriminator game | very sharp samples | unstable training, mode collapse |
| Normalizing flow | exact likelihood via invertible maps | exact density | restrictive architectures |
| Diffusion | learn to remove noise step by step | best quality and diversity | slow sampling (many steps) |

---

## Part 2. Latent space

Real data (an image with thousands of pixels) lives on a much smaller hidden set of factors: digit identity, stroke thickness, slant. A **latent vector z** (for example 100 numbers) is a compact code for these factors. A generator takes z and produces x:

```
z (random noise, e.g. z ~ N(0, I))  →  Generator  →  fake image x
```
- **Latent space:** the space where z lives. Nearby z should give similar images, and walking from one z to another should smoothly change the image (interpolation).
- You sample z from a simple known distribution (a standard Gaussian), so generating a new image is "draw random z, push through the generator".
- **Latent size** (the dimension of z) is a hyperparameter you choose (for example `latent_size = 100`).

---

## Part 3. Autoencoders (AE)

An autoencoder is two networks back to back:

```
x  →  Encoder  →  z (small bottleneck)  →  Decoder  →  x̂   (try to reproduce x)
loss = ‖x − x̂‖²   (reconstruction loss, MSE; or BCE for pixels in [0,1])
```
- No labels needed: the input is its own target (**unsupervised**).
- The **bottleneck** (z is much smaller than x) forces the network to keep only the essentials. This is compression/representation learning.
- **Uses:** dimensionality reduction, denoising (feed noisy input, ask for the clean target), anomaly detection (high reconstruction error = unusual).
- **Limitation as a generator:** the latent space has gaps. Pick a random z and the decoder may output garbage, because the encoder never learned to organize the space. This leads to the VAE.

### 3.1 A small AE in PyTorch
```python
class AE(nn.Module):
    def __init__(self, d_in=784, d_z=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, d_z))
        self.dec = nn.Sequential(nn.Linear(d_z, 128), nn.ReLU(), nn.Linear(128, d_in), nn.Sigmoid())
    def forward(self, x):
        return self.dec(self.enc(x))

loss = F.mse_loss(model(x), x)        # target is the input itself
```
Parameters for 784 → 128 → 32 → 128 → 784: 100,480 + 4,128 + 4,224 + 101,136 = **209,968**.

---

## Part 4. Variational Autoencoder (VAE)

**Fix for the gaps:** make the encoder output not a single point but a **distribution**, and force all those distributions to sit close to a standard Gaussian N(0, I). Then any z drawn from N(0, I) decodes to something sensible.

### 4.1 The pieces
1. **Encoder** outputs a mean μ and a log-variance log σ² (two vectors of size latent).
2. **Reparameterization trick:** sample z = μ + σ ⊙ ε with ε ~ N(0, I). The randomness is moved into ε, so z is a differentiable function of μ and σ and gradients can flow back into the encoder. (Sampling directly from N(μ, σ²) would block backpropagation.)
3. **Decoder** maps z to the reconstruction x̂.

### 4.2 The loss (the ELBO, negated)
```
loss = reconstruction loss  +  KL( N(μ, σ²) ‖ N(0, I) )
KL = −½ Σ ( 1 + log σ² − μ² − σ² )          (closed form, per example, summed over latent dims)
```
- **Reconstruction term:** output should look like the input.
- **KL term:** keeps the code distribution close to N(0, I), so the latent space is smooth and sampling works.
- **Trade-off:** too much KL weight → blurry, ignores the input ("posterior collapse"); too little → behaves like a plain autoencoder.
- Numeric check: μ = (0.5, −1.0), log σ² = (0, 0.5): KL = 0.6994.

### 4.3 Generating
After training, throw the encoder away: draw z ~ N(0, I) and run the decoder.

---

## Part 5. Generative Adversarial Networks (GAN)

### 5.1 The game
Two networks fight, and both improve:
- **Generator G:** takes noise z and produces a fake. Wants to **fool** D. (The forger.)
- **Discriminator D:** takes an image and outputs the probability that it is **real**. Wants to tell real from fake. (The detective.)

Objective (minimax): `min_G max_D  E[log D(x_real)] + E[log(1 − D(G(z)))]`.

### 5.2 What the outputs should be
- D outputs a probability: D(real) should be near 1 and D(fake) near 0 for a strong detective.
- **The ideal equilibrium: D(real) = D(fake) = 0.5.** The fakes are so good that D can only guess. The discriminator loss then equals 2 ln 2 = 1.386 (D cannot do better than a coin flip).
- **Warning sign:** D(real) = 0.999 and D(fake) = 0.0001 means D has become **too strong**. Its output is saturated, so G receives vanishing gradients and stops learning. (It is not "mode collapse" and it does not mean G has won.)

### 5.3 Final-layer activations
- **Discriminator:** a single output in (0, 1) → **sigmoid** (or output a logit and use `BCEWithLogitsLoss`).
- **Generator:** if the real images were normalized to [−1, 1] (for example `Normalize(0.5, 0.5)`), the generator's last activation is **Tanh**, whose range is [−1, 1]. Pixels in [0, 1] would use sigmoid. **Match the generator's output range to the data's range.**

### 5.4 The training loop (learn this one thoroughly)
```python
G = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, 784), nn.Tanh())
D = nn.Sequential(nn.Linear(784, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1), nn.Sigmoid())
criterion = nn.BCELoss()
optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

for real, _ in loader:
    bs = real.size(0)
    real_labels = torch.ones(bs, 1)
    fake_labels = torch.zeros(bs, 1)

    # ---- 1. train the discriminator ----
    z = torch.randn(bs, latent_size).to(device)        # noise shape (batch, latent_size)
    fake = G(z)
    optD.zero_grad()                                   # reset old gradients
    loss_real = criterion(D(real), real_labels)        # real images -> label 1
    loss_fake = criterion(D(fake.detach()), fake_labels)   # fake images -> label 0, DETACH
    loss_D = loss_real + loss_fake
    loss_D.backward()
    optD.step()

    # ---- 2. train the generator ----
    optG.zero_grad()
    loss_G = criterion(D(fake), real_labels)           # G wants D to say "real" (label 1)
    loss_G.backward()
    optG.step()
```
**Why each detail matters (common sources of bugs):**
- **`z = torch.randn(batch_size, latent_size)`**: the input noise has batch size first; `.to(device)` puts it on the same device as the model.
- **`fake.detach()` in the D step:** stops the backward pass from flowing into G. When updating D you do not want to change G.
- **Fake loss uses `fake_labels` (zeros)** in the D step. Using real labels there would teach D to call fakes real.
- **`zero_grad()` before each backward pass,** or old gradients accumulate.
- **G step uses `real_labels`** ("non-saturating" trick): G maximizes log D(G(z)) instead of minimizing log(1 − D(G(z))), which gives much stronger gradients early on when D easily rejects the fakes.
- **Alternating updates:** one D step then one G step. Only the relevant optimizer steps each time.
- **Discriminator architecture check:** a valid image discriminator takes the flattened image (784) and ends with one sigmoid unit; a generator ends with a layer whose size equals the flattened image.

### 5.5 Gradient accumulation in GANs (an exam calculation)
If `zero_grad()` is called only on the discriminator's optimizer and **never on the generator's**, the generator's gradients pile up across iterations. With α = 0.01, the true generator gradients 0.5 (iteration 1) and 0.2 (iteration 2): accumulated gradient 0.7, so the update after iteration 2 uses 0.7, i.e. θ_G decreases by 0.01 × 0.7 = **0.007**. The discriminator (reset each time) only sees the new gradient 0.4, so θ_D decreases by 0.01 × 0.4 = **0.004**.

### 5.6 Things that go wrong
| Problem | Meaning |
|---|---|
| **Mode collapse** | G produces only a few kinds of output (always the same digit) because they fool D. Low diversity. |
| **Vanishing gradients for G** | D too strong (D(fake) ≈ 0); G learns nothing. |
| **Non-convergence / oscillation** | G and D keep undoing each other; the losses do not settle. |
| **Hard to evaluate** | the losses do not tell you image quality, so use FID/IS (Part 8). |

Tricks: LeakyReLU in D, BatchNorm in G, Adam with β₁ = 0.5, label smoothing, balance the strength of D and G. Convolutional version = **DCGAN** (transposed convolutions in G). **Conditional GAN:** feed the class label to both G and D to control what is generated.

### 5.7 Counting parameters (a GAN calculation)
Generator: latent 100 → 50 → 50 → 16 (4×4 image), no biases: 100×50 + 50×50 + 50×16 = 5,000 + 2,500 + 800 = **8,300**.

---

## Part 6. Normalizing flows (overview)

A flow transforms a simple distribution (Gaussian) into the data distribution through a chain of **invertible** functions: x = f(z). Because every step is invertible with a computable Jacobian, we can compute the **exact likelihood** with the change-of-variables formula:

```
log p(x) = log p(z) + log | det ∂z/∂x |          where z = f⁻¹(x)
```
- Pro: exact likelihood, exact inversion (data → latent), stable training by maximum likelihood.
- Con: every layer must be invertible with a cheap determinant, which restricts the architecture; latent size must equal the data size.

---

## Part 7. Diffusion models (overview)

Idea: destroying an image with noise is easy; **learn to reverse it**.
1. **Forward process (fixed, no learning):** add a little Gaussian noise at each of T steps (T ≈ 1000) until the image is pure noise. In closed form x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε, with ε ~ N(0, I) (ᾱ_t shrinks from about 1 to about 0).
2. **Reverse process (learned):** a neural network (usually a U-Net) is trained to **predict the noise ε** that was added at step t. Loss = MSE between the true and predicted noise.
3. **Sampling:** start from pure noise, repeatedly denoise T steps → new image.

Compared with GANs: far more stable and more diverse, but slow (many network evaluations per image). Stable Diffusion runs the process in a compressed **latent space** of an autoencoder to make it cheaper, and can be **text-conditioned** (CLIP text embedding guides the denoising).

---

## Part 8. Evaluation metrics

### 8.1 Perplexity (text language models)
`perplexity = exp(cross-entropy loss)` (using natural log). It is the effective number of words the model is "choosing between" at each step. **Lower is better.**
Example: cross-entropy 2.0 → exp(2.0) = 7.39; cross-entropy 1.5 → exp(1.5) = 4.48. The model with the lower loss has the **lower perplexity**.

### 8.2 BLEU (machine translation / text; higher is better, 0 to 1)
Compares the n-grams of the generated sentence with the reference(s).
- **Precision (1-gram):** (number of predicted words that appear in the reference, **clipped** by how often they appear in the reference) ÷ (number of predicted words). Clipping means a word cannot be counted more times than it occurs in the reference.
- **Brevity penalty (BP)** punishes too-short outputs: BP = 1 if prediction length c ≥ reference length r, else exp(1 − r/c).
- **BLEU-1 = BP × precision₁.**

Example. Reference: `machine learning is very fun` (5 words).
- Prediction `machine learning is fun fun` (5 words): `fun` appears once in the reference, so only one `fun` counts. Matches = 4 of 5 → precision 0.8, BP = 1 (same length) → **BLEU-1 = 0.8**.
- Prediction `machine learning is fun` (4 words): all 4 match → precision 1.0, BP = exp(1 − 5/4) = 0.7788 → **BLEU-1 = 0.779**.

### 8.3 FID, Inception Score, CLIP score (image generation)
- **FID (Fréchet Inception Distance):** run real and generated images through a pretrained Inception network and compare the two clouds of feature vectors (means and covariances). **Lower = better** (distributions are closer). It catches both quality and diversity.
- **IS (Inception Score):** high when each image is classified confidently (sharp) and the set covers many classes (diverse). **Higher = better.** It does not compare with real data.
- **CLIP score:** similarity between the image and its text prompt using CLIP embeddings. **Higher = better** (image matches the caption).

### 8.4 KL divergence (how different are two distributions)
```
KL(P ‖ Q) = Σ P(x) log( P(x) / Q(x) )
```
- **Always ≥ 0, and = 0 exactly when P = Q.** It cannot be negative.
- **Not symmetric:** KL(P‖Q) ≠ KL(Q‖P) in general.
- It **does depend on Q's probabilities** (a Q that gives low probability where P is high makes KL large).
- Example: P = (0.6, 0.3, 0.1), Q = (0.5, 0.4, 0.1): KL(P‖Q) = 0.6 ln(1.2) + 0.3 ln(0.75) + 0.1 ln(1) = 0.1094 − 0.0863 + 0 = **0.0231**.

### 8.5 Summary of "good" directions
| Metric | Good value |
|---|---|
| Perplexity | **low** |
| BLEU | **high** |
| FID | **low** |
| Inception Score | **high** |
| CLIP score | **high** |
| KL divergence | low (0 = identical) |

---

## Part 9. Common mistakes in Week 6

| Mistake | Fix |
|---|---|
| Forgetting `.detach()` on fakes in the D step | G gets gradients it should not, or the graph is freed twice |
| Using real labels for the fake loss in the D step | fake loss uses zeros |
| Not calling `zero_grad()` | gradients accumulate |
| Noise shaped (latent, batch) | use `torch.randn(batch_size, latent_size)` |
| Tanh generator but data in [0, 1] | normalize to [−1, 1], or use sigmoid |
| Sampling z with `randint` or a wrong shape | use `randn` |
| VAE sampling without reparameterization | gradients cannot reach the encoder |
| Reading a lower GAN loss as better images | judge with FID/IS and by looking |

---

## Part 10. Quick formula sheet

```
Latent: z ~ N(0, I), shape (batch, latent_size)
AE loss: ‖x − x̂‖²
VAE:  z = μ + σ ε,  ε~N(0,I);   loss = recon + KL;   KL = −½ Σ(1 + log σ² − μ² − σ²)
GAN:  min_G max_D  E log D(x) + E log(1 − D(G(z)))
      D step: real→1, fake.detach()→0;  G step: fake→1 (non-saturating)
      ideal: D(real) = D(fake) = 0.5,  D loss = 2 ln 2 = 1.386
Final activations: D sigmoid; G tanh for data in [−1,1]
Flow: log p(x) = log p(z) + log|det ∂z/∂x|
Diffusion: x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε;  network predicts ε
Perplexity = exp(cross-entropy)           lower better
BLEU-1 = BP × clipped precision;  BP = min(1, exp(1 − r/c))     higher better
FID lower better; IS higher better; CLIP higher better
KL(P‖Q) = Σ P log(P/Q) ≥ 0, = 0 iff P = Q, not symmetric
Linear layer params (no bias): in × out
```

---

## Appendix A. Lecture map: nothing skipped (study-page lectures 6.1 to 6.22)

**Priority warning.** The portal screenshots list Week 6 as: generative models, latent space, types of generative models, GAN introduction, and the Fashion MNIST GAN (data, model, training loop, evaluation). That is lectures **6.1 to 6.8**. Lectures **6.9 to 6.22** (DCGAN, WGAN, cGAN, VAE theory, Beta-VAE, VQ-VAE, BiGAN and the 2-D circle projects) are on the unofficial study page and were **not** on the portal list. The three past Quiz 2 papers asked only GAN questions from this week (equilibrium, latent size, mode collapse, training loop, gradient accumulation) plus metrics. So learn 6.1 to 6.8 thoroughly first and treat 6.9 to 6.22 as the second pass.

| Lecture | Topic | Where |
|---|---|---|
| 6.1 | Introduction to generative models | Part 1, Appendix B.1 |
| 6.2 | Latent space | Part 2, Appendix B.2 |
| 6.3 | Types of generative models | Part 1, Appendix B.3 |
| 6.4 | Introduction to GANs | Part 5, Appendix B.4 |
| 6.5 | Fashion MNIST GAN: overview and data | Appendix B.5 |
| 6.6 | Fashion MNIST GAN: implementation | Part 5.4, Appendix B.5 |
| 6.7 | Fashion MNIST GAN: training loop | Parts 5.4 and 5.5, Appendix B.5 |
| 6.8 | Fashion MNIST GAN: evaluation | Parts 5.6 and 8, Appendix B.5 |
| 6.9 | DCGAN | Appendix B.6 |
| 6.10 | WGAN | Appendix B.6 |
| 6.11 | Conditional GAN | Appendix B.6 |
| 6.12 | VAE theory | Part 4 and Appendix B.7 |
| 6.13 | Beta-VAE implementation | Appendix B.7 |
| 6.14 | Generative models comparison | Appendix B.8 |
| 6.15 | VQ-VAE | Appendix B.7 |
| 6.16 | BiGAN | Appendix B.6 |
| 6.17 | Project: 2-D circle dataset and vanilla GAN | Appendix B.9 |
| 6.18 | Project: WGAN-GP | Appendices B.6 and B.9 |
| 6.19 | Project: VAE | Appendix B.9 |
| 6.20 | Project: VAE with radial penalty | Appendix B.9 |
| 6.21 | Project: DDPM (diffusion) | Appendix B.9 and Part 7 |
| 6.22 | Project: model comparison | Appendix B.9 |

---

## Appendix B. Lecture topics not covered above

### B.1 Discriminative vs generative, and the manifold idea (6.1)
| Aspect | Discriminative | Generative |
|---|---|---|
| Learns | P(y \| x): the **boundary** between classes | P(x): the **data distribution itself** |
| Goal | classify or predict | generate new data |
| Examples | CNN, SVM, logistic regression | GAN, VAE, diffusion, autoregressive |
| Output | label or number | new images, text, audio |

**Uses of generative models:** image synthesis, data augmentation (synthetic samples for rare classes), super-resolution, **inpainting** (filling missing parts), style transfer, drug discovery (new molecules), text generation (LLMs).

**The core challenge:** a 256×256 RGB image has 196,608 dimensions, but realistic images occupy a tiny, complex region of that space. **Manifold hypothesis:** high-dimensional data lies on or near a much lower-dimensional manifold (for faces: pose, lighting, expression, identity). A generative model learns that manifold and samples from it.

*Analogy:* a discriminative model is a security guard checking IDs; a generative model is an artist who has studied thousands of faces and paints new ones.

### B.2 Latent space: properties and arithmetic (6.2)
A latent space is a compressed, lower-dimensional space in which each point corresponds to a possible sample (for example 196K pixels ↔ z in R^128).

**Properties of a good latent space**
- **Smoothness:** nearby points give similar outputs; a small move gives a small change.
- **Completeness:** every point decodes to a realistic sample (no garbage regions).
- **Disentanglement:** different dimensions capture independent factors (one for pose, one for lighting).
- **Interpolation:** walking linearly between two latent points gives a smooth transition between the two images.

**Latent arithmetic:** `z(man with glasses) − z(man) + z(woman) ≈ z(woman with glasses)` and similarly for smiling faces.

**Standard autoencoder vs VAE:** an AE maps each input to a **single point**; a VAE maps it to a **distribution** (μ, σ²) and samples from it, which makes the space smooth and complete. Reparameterization: z = μ + σ·ε, with ε ~ N(0, 1), so gradients flow. Loss = reconstruction + KL(q(z|x) ‖ p(z)).

### B.3 Taxonomy of generative models (6.3)
| Type | Key idea | Examples | Pros | Cons |
|---|---|---|---|---|
| **Autoregressive** | generate one element at a time, conditioned on the previous ones | GPT, PixelCNN, WaveNet | exact likelihood, high quality | slow, sequential generation |
| **VAE** | encode to a distribution, sample, decode | VAE, β-VAE, VQ-VAE | smooth latent space, fast sampling | blurry outputs |
| **GAN** | two networks compete (generator vs discriminator) | DCGAN, StyleGAN, CycleGAN | sharp, realistic | hard to train, mode collapse |
| **Flow-based** | invertible transformations, exact likelihood | RealNVP, Glow, NICE | exact likelihood, invertible | architecture constraints |
| **Diffusion** | add noise gradually, learn to reverse it | DDPM, Stable Diffusion, DALL-E 2 | best quality, stable training | slow sampling (many steps) |
| **Energy-based** | learn an energy function, sample from low-energy regions | Boltzmann machines | flexible | sampling is expensive |

**Explicit vs implicit density:** **explicit** models define P(x) and optimize its likelihood (VAE, flows, autoregressive). **Implicit** models can sample from P(x) without writing it down (**GANs**).

**Timeline:** 2014 GAN and VAE; 2016 DCGAN; 2018 StyleGAN; 2020 StyleGAN2 and the rise of diffusion; 2022+ diffusion (Stable Diffusion, DALL-E) leads image generation. GANs remain important because adversarial training influenced everything after.

### B.4 GAN details (6.4)
**The minimax objective:** `min_G max_D V(D, G) = E_x~p_data[log D(x)] + E_z~p_z[log(1 − D(G(z)))]`.
- D wants to maximize it: D(real) → 1 and D(fake) → 0.
- G wants to minimize it: D(G(z)) → 1.

**Training alternates:** (1) train D on real images (label 1) and fake images (label 0); (2) train G so that D says "real" for its fakes; repeat.

**Equilibrium:** at the Nash equilibrium D(x) = 0.5 for every x; the generator has learned P_G = P_data. (Quiz 2: D(G(z)) = **0.5**.)

**Training challenges and mitigations**
| Problem | Description | Mitigation |
|---|---|---|
| Mode collapse | G produces only a few kinds of output | mini-batch discrimination, feature matching |
| Instability | G and D oscillate, loss does not converge meaningfully | spectral normalization, gradient penalty |
| Vanishing gradients | D too strong, G gets no signal | use the non-saturating loss |
| Evaluation | no single loss tracks quality | FID, IS, visual inspection |

**Non-saturating loss:** in practice G **maximizes log D(G(z))** instead of minimizing log(1 − D(G(z))). Early on D rejects fakes easily, and log(1 − D(G(z))) is flat there (tiny gradient) while log D(G(z)) is steep. This is the standard in practice, and it is why the G step uses the **real** labels.

**Too few latent dimensions (Quiz 2):** the generated images **lack diversity** and may all look similar (the latent space cannot represent the variety of the data).

### B.5 The Fashion MNIST GAN project (6.5 to 6.8)
**Data (6.5):** normalize real images to **[−1, 1]** (`Normalize((0.5,), (0.5,))`) because the generator ends with **tanh** (range [−1, 1]). If the real data stayed in [0, 1] while fakes are in [−1, 1], D would spot fakes instantly. *Match the data range to the generator's output activation.*

**Models (6.6):** the generator maps noise z in R^64 to a flattened image in R^784; the discriminator maps a flattened image to a probability.

| Design choice | Reason |
|---|---|
| LeakyReLU (not ReLU) | no dead neurons; gradients flow for negative inputs |
| BatchNorm in the generator | stabilizes training, helps gradients flow |
| Dropout in the discriminator | stops D from becoming too strong too fast |
| Tanh at the generator output | matches data in [−1, 1] |
| Sigmoid at the discriminator output | probability in [0, 1] |
| No BatchNorm in the discriminator | can destabilize GAN training (common practice) |

**Training (6.7):** BCE loss, Adam. Tips:
- learning rate **2e-4 with β₁ = 0.5** (the DCGAN standard);
- **label smoothing:** use 0.9 instead of 1.0 for real labels so D is not over-confident;
- some people train D for k steps per G step to keep D strong enough to give useful gradients;
- monitor **both** losses; neither should go to 0.
- `fake.detach()` in the D step stops gradients reaching G.

**Evaluation (6.8):**
- **Visual inspection** of a grid of generated images over epochs.
- **FID** (Fréchet Inception Distance): `‖μ_real − μ_fake‖² + Tr(Σ_r + Σ_f − 2(Σ_r Σ_f)^½)` on Inception features. **Lower is better.**
- **Inception Score:** high when each image is classified confidently (low entropy) and the set is diverse (high entropy across classes). **Higher is better.**
- **Latent interpolation:** a smooth morph between two generated images (sneaker → boot) means a well-structured latent space.

| Sign in the loss curves | Meaning |
|---|---|
| D loss → 0 and G loss → ∞ | D is too strong; G cannot learn. Weaken D |
| G loss → 0 and D loss → ∞ | G found an exploit; mode collapse likely |
| both losses oscillate roughly 0.5 to 1.5 | healthy; check the visual quality |
| all generated images look the same | mode collapse |
| smooth interpolation | good latent space |

### B.6 GAN variants (6.9, 6.10, 6.11, 6.16)
**DCGAN (6.9):** replaces fully connected layers with convolutions: **strided convolutions** in the discriminator, **transposed convolutions** in the generator.
- Replace pooling by strided (D) and transposed (G) convolutions; BatchNorm in both (not at G's output or D's input); **ReLU in G** (Tanh at the output) and **LeakyReLU in D**; no fully connected hidden layers.
- **Transposed-convolution output size:** `(N − 1)·S − 2P + K`. Recomputed: 7 → 14 with K = 4, S = 2, P = 1; 14 → 28 the same way; a 1×1 latent grid with K = 7, S = 1, P = 0 gives 7.
- Generator: z (100) → reshape (100, 1, 1) → ConvT → (256, 7, 7) → ConvT → (128, 14, 14) → ConvT → (1, 28, 28) + Tanh. Discriminator: image → Conv → (64, 14, 14) → Conv → (128, 7, 7) → flatten → Linear → sigmoid.
- DCGAN was the first GAN to give consistently good results and showed latent arithmetic.

**WGAN (6.10):** the standard GAN minimizes the Jensen-Shannon divergence, which is **constant** (no gradient) when the real and fake distributions do not overlap. **Wasserstein (earth-mover) distance** gives smooth gradients even without overlap.

| Aspect | Standard GAN | WGAN |
|---|---|---|
| Discriminator output | probability (sigmoid) | raw score, called the **critic** (no sigmoid) |
| Loss | BCE | E[C(x_real)] − E[C(G(z))] |
| Lipschitz constraint | none | weight clipping to [−c, c] |
| Optimizer | Adam | RMSprop |
| Critic steps per G step | 1 | about 5 |

**WGAN-GP:** replaces clipping by a **gradient penalty**: penalize the critic when the gradient norm on interpolated real/fake samples differs from 1. `L_critic = E[C(fake)] − E[C(real)] + λ·E[(‖∇C(x̂)‖₂ − 1)²]`. The standard approach now.

**Conditional GAN (6.11):** feed a label (class, text, image) to **both** G and D so you can control the output. The label goes through an **embedding** and is **concatenated** with the noise (for G) or with the flattened image (for D). `G(z, y)` and `D(x, y)`. Applications: text-to-image, Pix2Pix (sketch → photo), SRGAN (super-resolution), class-conditional synthesis.

**BiGAN (6.16):** adds an **encoder E: x → z**; the discriminator judges **(x, z) pairs**: real (x, E(x)) versus fake (G(z), z). G and E become consistent inverses: G(E(x)) ≈ x and E(G(z)) ≈ z. Gives learned inference and useful representations. (ALI is the same idea.)

### B.7 VAE extras: Beta-VAE and VQ-VAE (6.12, 6.13, 6.15)
**Why both VAE terms matter**
| Term | Role | If removed |
|---|---|---|
| Reconstruction | faithful encoding and decoding | outputs unrelated to input |
| KL divergence | makes the latent space smooth and continuous | unstructured latent space, sampling gives garbage |

**Beta-VAE:** `L = reconstruction + β · KL`.
- β = 1 → ordinary VAE.
- **β > 1** → stronger regularization → more **disentangled** latent dimensions (each dimension controls one factor: rotation, thickness, identity), but blurrier reconstructions.
- **β < 1** → better reconstruction, less structured latent space.
- Practical tips: start at β = 1 and go to 4 to 10 for more disentanglement; monitor reconstruction and KL **separately**; latent size 10 to 20 for MNIST, 64 to 256 for complex images.

**VAE vs GAN:** VAEs have a principled objective (ELBO) and stable training but **blurry** outputs (they average over possible reconstructions); GANs are sharp but unstable and can collapse.

**VQ-VAE (Vector Quantized VAE):** latents are **discrete**. The encoder output z_e is replaced by the **nearest entry of a learned codebook** (K embedding vectors).
- **Straight-through estimator:** the nearest-code lookup (argmin) has no gradient, so during backprop the gradient is **copied** from z_q to z_e as if the quantization were the identity.
- Loss = reconstruction + ‖sg[z_e] − e‖² + β‖z_e − sg[e]‖², where sg = stop-gradient. The second term moves the codebook towards encoder outputs; the third (**commitment loss**) stops the encoder from jumping between codes.
- No KL term, so **no posterior collapse**. But there is no built-in prior: to generate you need a **separate prior model** (a Gaussian mixture, PixelCNN or a Transformer) over the codes. Used in DALL-E and AudioLM.

### B.8 Comparison of the four families (6.14)
| Model | Mechanism | Pros | Cons |
|---|---|---|---|
| GAN | adversarial game | sharp images, fast sampling | unstable training, mode collapse |
| VAE | encode → latent → decode with ELBO | stable, structured latent space | blurry |
| Diffusion | iteratively denoise | best quality, stable | slow sampling |
| Autoregressive | predict next token or pixel | exact likelihood, great for text | very slow generation |

| GAN variant | Key idea | Solves |
|---|---|---|
| Vanilla GAN | MLP generator and discriminator | foundational concept |
| DCGAN | convolutions | stability, image quality |
| WGAN | Wasserstein distance, critic | training stability, meaningful loss |
| WGAN-GP | gradient penalty | clipping artifacts |
| Conditional GAN | condition on labels or text | controllable generation |
| BiGAN | learn an encoder too | representation learning |
| StyleGAN | style-based generator (AdaIN) | high-resolution faces, style control |
| Pix2Pix | image-to-image conditional GAN | paired translation |
| CycleGAN | unpaired translation with cycle loss | no paired data |

**The general principle:** (1) assume a parametric family p_θ for the data density and represent it with a deep network; (2) choose a **divergence** between p_θ and the data distribution (KL, JS, Wasserstein); (3) minimize it over θ. Sampling: z ~ N(0, I) → g_θ(z) → x̂.

### B.9 The 2-D circle projects (6.17 to 6.22)
Five models are trained on the same toy data: points on the unit circle, **x = z / ‖z‖ with z ~ N(0, I₂)**. With 2-D data you can scatter-plot real versus generated points every epoch and literally watch mode collapse and convergence.

- **Vanilla GAN:** two small MLPs, `BCEWithLogitsLoss`.
- **WGAN-GP:** critic with no sigmoid; `L_critic = E[C(x_fake)] − E[C(x_real)] + λ·E[(‖∇C(x̂)‖₂ − 1)²]`; **n_critic = 5 to 10** critic updates per generator step.
- **VAE:** `L = E‖x − x̂‖² + β·KL`. On manifold data like the circle the VAE **fills the interior** of the circle (MSE pulls decoded points toward the centre; the KL does not respect the circular shape).
- **VAE with radial penalty:** `L = L_recon + λ_radial·E[(‖x̂‖ − 1)²] + β·KL` with **low β = 0.01**, λ_radial = 1.0, wider network (256). Domain knowledge as a loss term gives a tight circle.
- **DDPM (diffusion):** forward process `q(x_t | x₀) = N(√ᾱ_t · x₀, (1 − ᾱ_t) I)` with ᾱ_t = ∏ᵢ (1 − βᵢ) and a **linear β schedule from 1e-4 to 0.02 over T = 200 steps**. The network (a 3-layer MLP with SiLU and a **sinusoidal time embedding**, the same idea as positional encoding) predicts the **noise ε**; loss = **MSE between predicted and true noise**. Reverse step: `x_{t−1} = (1/√α_t)(x_t − (1 − α_t)/√(1 − ᾱ_t) · ε_θ(x_t, t)) + σ_t z`. No adversarial training. *Recomputed:* with this schedule ᾱ₁ = 0.9999, ᾱ₁₀₀ = 0.60 and ᾱ₂₀₀ = 0.13, so even at the last step some signal remains (√ᾱ_T ≈ 0.36); T = 1000 with a larger final β makes it nearly pure noise.

| Model | Training signal | Circle quality | Pros | Cons |
|---|---|---|---|---|
| Vanilla GAN | BCE adversarial | good coverage, some scatter | simple, fast | mode collapse, unstable |
| WGAN-GP | Wasserstein + gradient penalty | tight circle | stable, meaningful loss | slower (n_critic), more compute |
| VAE | ELBO | fills the interior, blurry | latent space, stable | struggles with manifolds |
| VAE + radial | ELBO + radial penalty | tight circle | domain knowledge as a loss | needs the geometry in advance |
| DDPM | ε-prediction MSE | excellent | no adversary, simple objective | slow sampling (T steps) |

**Takeaway:** GANs sample fast but are tricky to train; VAEs give a structured latent space but blur without domain losses; diffusion has the simplest objective but needs many steps.

---

## Appendix C. Exam traps (from the Quiz 2 PYQ patterns)

1. **D(G(z)) at equilibrium = 0.5.** Not 0, 0.25 or 1.
2. **Latent space too small** → low diversity, similar-looking images.
3. **Mode collapse** = G outputs only a few kinds of samples. **Discriminator too strong** = D(real) near 1 and D(fake) near 0, G gets vanishing gradients (this is not mode collapse).
4. **Output activations:** D sigmoid (or a logit with `BCEWithLogitsLoss`); G tanh for data in [−1, 1], sigmoid for data in [0, 1].
5. **The training loop (code questions):**
   - D step: `fake.detach()`, real labels 1, fake labels 0, `optD.zero_grad()` before `backward()`;
   - G step: labels **1** for the fakes (non-saturating), `optG.zero_grad()`;
   - noise `torch.randn(batch, latent)` on the model's device.
   A missing `zero_grad()` makes gradients accumulate (Part 5.5 calculation); a missing `detach()` lets the D loss backpropagate into G.
6. **Mixed-up labels:** using real labels for the fake loss in the D step teaches D to call fakes real.
7. **Reparameterization:** z = μ + σ·ε is what lets gradients reach the encoder.
8. **KL(P‖Q)** is ≥ 0, = 0 only when P = Q, and **not symmetric**.
9. **Metric directions:** perplexity low, BLEU high, FID low, IS high, CLIP score high.
10. **BLEU-1** = brevity penalty × **clipped** unigram precision; BP = min(1, exp(1 − r/c)).
11. **Counting a generator or discriminator:** (in × out + out) per Linear; skip the bias if the question says `bias=False`.
12. **Loss values do not measure image quality.** Look at the samples and use FID/IS.

---

## Extra coding topics (not covered by the video)

The freeCodeCamp video teaches the PyTorch workflow, but the quizzes also test things it never makes you code. Do these exercises in addition to the video sections. Each block is self-contained: paste it into a notebook cell and run it, and check that your output matches the comment marked "expected". Save them as `code/week06/extra.ipynb`.

### Extra 6.1: Autoencoder
```python
import torch, torch.nn as nn
torch.manual_seed(0)
X = torch.rand(1024, 64)                                           # stand-in for flattened images in [0,1]
enc = nn.Sequential(nn.Linear(64,16), nn.ReLU(), nn.Linear(16,4))
dec = nn.Sequential(nn.Linear(4,16), nn.ReLU(), nn.Linear(16,64), nn.Sigmoid())
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-2)
for ep in range(300):
    loss = nn.functional.mse_loss(dec(enc(X)), X); opt.zero_grad(); loss.backward(); opt.step()
print(loss.item())                                                 # falls steadily; the target is the input itself
```
**Then try:** replace `X` with Fashion MNIST (flatten to 784, set the sizes to 784-128-32) and plot originals next to reconstructions.

### Extra 6.2: VAE (reparameterization and KL)
```python
import torch, torch.nn as nn, torch.nn.functional as F
class VAE(nn.Module):
    def __init__(self, d=64, z=4):
        super().__init__()
        self.enc = nn.Linear(d, 32); self.mu = nn.Linear(32, z); self.lv = nn.Linear(32, z)
        self.dec = nn.Sequential(nn.Linear(z, 32), nn.ReLU(), nn.Linear(32, d), nn.Sigmoid())
    def forward(self, x):
        h = F.relu(self.enc(x)); mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.exp(0.5*lv) * torch.randn_like(mu)          # reparameterization trick
        return self.dec(z), mu, lv
def vae_loss(xh, x, mu, lv):
    rec = F.binary_cross_entropy(xh, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + lv - mu**2 - lv.exp())
    return (rec + kl) / x.size(0)
m = VAE(); opt = torch.optim.Adam(m.parameters(), 1e-3); X = torch.rand(512, 64)
for ep in range(200):
    xh, mu, lv = m(X); loss = vae_loss(xh, X, mu, lv); opt.zero_grad(); loss.backward(); opt.step()
print(loss.item())
with torch.no_grad(): print(m.dec(torch.randn(3, 4)).shape)       # generate: sample z ~ N(0,I), run only the decoder
```

### Extra 6.3: GAN on 1-D data (every line of the loop matters)
```python
import torch, torch.nn as nn
torch.manual_seed(0)
G = nn.Sequential(nn.Linear(8,32), nn.ReLU(), nn.Linear(32,1))
D = nn.Sequential(nn.Linear(1,32), nn.LeakyReLU(0.2), nn.Linear(32,1))     # logits, so use BCEWithLogitsLoss
oG = torch.optim.Adam(G.parameters(), 2e-3, betas=(0.5,0.999))
oD = torch.optim.Adam(D.parameters(), 2e-3, betas=(0.5,0.999))
bce = nn.BCEWithLogitsLoss()
for it in range(3000):
    real = torch.randn(64,1)*0.5 + 3                                # "real" data: mean 3, std 0.5
    z = torch.randn(64, 8); fake = G(z)
    oD.zero_grad()                                                  # 1) discriminator step
    lD = bce(D(real), torch.ones(64,1)) + bce(D(fake.detach()), torch.zeros(64,1))   # detach!
    lD.backward(); oD.step()
    oG.zero_grad()                                                  # 2) generator step
    lG = bce(D(fake), torch.ones(64,1))                             # G wants D to say "real"
    lG.backward(); oG.step()
with torch.no_grad():
    s = G(torch.randn(2000, 8)); print(s.mean().item(), s.std().item())   # mean near 3, std a bit under 0.5 (typical for a GAN)
```
**Then try, one at a time, and observe:** remove `.detach()`; remove `oD.zero_grad()`; use zeros for the fake loss in the generator step. Note what breaks. These are the classic GAN bugs.

### Extra 6.4: Metrics from scratch
```python
import math
from collections import Counter
def bleu1(pred, ref):
    p, r = pred.split(), ref.split()
    cp, cr = Counter(p), Counter(r)
    matches = sum(min(c, cr[w]) for w, c in cp.items())            # clipped counts
    prec = matches / len(p)
    bp = 1.0 if len(p) >= len(r) else math.exp(1 - len(r)/len(p))
    return bp * prec
ref = "machine learning is very fun"
print(bleu1("machine learning is fun fun", ref))                   # 0.8
print(bleu1("machine learning is fun", ref))                       # 0.7788

def kl(P, Q): return sum(p*math.log(p/q) for p, q in zip(P, Q) if p > 0)
print(kl([0.6,0.3,0.1], [0.5,0.4,0.1]))                            # 0.0231
print(math.exp(2.0), math.exp(1.5))                                # perplexities 7.39 and 4.48
```

### Extra 6.5: Parameter count of a generator
```python
import torch.nn as nn
G = nn.Sequential(nn.Linear(100,50,bias=False), nn.ReLU(), nn.Linear(50,50,bias=False), nn.ReLU(), nn.Linear(50,16,bias=False))
print(sum(p.numel() for p in G.parameters()))                      # 8300
```

---

