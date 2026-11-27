# DA2001 Week 3 Notes: Vision Modelling and Convolutional Neural Networks (CNN Theory)

**How to use these notes:** read Parts 1-2 first (why images need a new kind of layer), then Parts 3-6 (the theory: filters, receptive field, stride, padding, layers, architecture, augmentation), then Parts 7-10 (convolution and pooling from scratch, then in PyTorch), then Part 11 (a full CNN classifier) and Parts 12-14 (errors, exam traps, formulas). The exam loves **output sizes, parameter counts, receptive field and tensor shapes**, so the worked numbers matter more than the words.

> **Check against the portal.** The lecture list and wording come from the unofficial degreedost study page, not the portal video. One number on that page is wrong (the 5×5 convolution example in lecture 3.2 shows 4 in the top-left corner; the correct value is 5, see Part 2.4). All numbers in these notes were recomputed.

---

## Part 1. Introduction to vision modelling (lecture 3.1)

**How your own eyes work (the idea CNNs copy):** edges first, then shapes (eyes, nose), then the whole face. A CNN builds the same hierarchy layer by layer.

### 1.1 Computer vision tasks
| Task | What it does | Output |
|---|---|---|
| Image classification | one label for the whole image | a single class |
| Object detection | find objects and classify them | boxes + labels |
| Semantic segmentation | classify **every pixel** | a pixel-level mask |
| Instance segmentation | separate individual objects of the same class | one mask per object |
| Image generation | create new images from noise or text | generated images |

### 1.2 How a machine sees an image
An image is a grid of pixels.
- **Grayscale:** 1 channel, each pixel 0 (black) to 255 (white). Shape (H, W), or (1, H, W) in PyTorch.
- **RGB colour:** 3 channels (Red, Green, Blue), each 0-255. Shape **(3, H, W) in PyTorch**.

**The layout trap:** PyTorch stores images **channels first (C, H, W)**. Matplotlib and OpenCV use **channels last (H, W, C)**. To show a PyTorch image with matplotlib use `img.permute(1, 2, 0)`.

### 1.3 Why not just use an MLP for images?
| Problem | Number |
|---|---|
| **Parameter explosion.** A 224×224 RGB image has 224×224×3 = **150,528** inputs. A first hidden layer of 1,024 neurons then has 150,528 × 1,024 + 1,024 = **154,141,696** parameters (about 154 million) in layer 1 alone. | |
| **Ignores spatial structure.** Pixels are treated as independent, so the network does not know that neighbours form edges and shapes. | |
| **Not translation invariant.** A cat in the top-left and a cat in the bottom-right are completely different inputs to an MLP, so it must learn each position separately. | |

These three problems are the reason CNNs exist.

---

## Part 2. From MLP to convolution (lecture 3.2)

**Magnifying-glass idea:** instead of looking at the whole page at once, slide a small magnifying glass across it and look at one small patch at a time. That small window is the **filter (kernel)**.

### 2.1 The three key principles
1. **Local connectivity (sparse interactions).** Each neuron looks only at a small patch (3×3 or 5×5), not the whole image. Edges, corners and textures are local features.
2. **Weight sharing (parameter efficiency).** The **same filter** is used at every position. One 3×3 filter has only 9 weights (plus one bias) however big the image is.
3. **Translation equivariance.** If an object moves in the input, its feature map moves by the same amount. A vertical-edge filter finds a vertical edge wherever it appears.

(Do not confuse **equivariance** of convolution with **invariance**, which is mostly added later by pooling.)

### 2.2 Parameter comparison (verified)
| Layer | Input 28×28 (1 channel) | Input 224×224×3 |
|---|---|---|
| MLP first layer, 512 neurons | 784 × 512 + 512 = **401,920** | 150,528 × 512 + 512 = **77,070,848** (about 77 million) |
| CNN, 32 filters of 3×3 | 32 × (3×3×1 + 1) = **320** | 32 × (3×3×3 + 1) = **896** |

A conv layer has **K × (kernel height × kernel width × C_in + 1)** parameters and this number does **not depend on the image size**.

### 2.3 What convolution computes
Slide the filter over the input. At every position, multiply the filter with the patch it covers (element by element) and **add everything up**, then add the bias.

```
Output(i, j) = Σ_m Σ_n Input(i+m, j+n) × Filter(m, n) + bias
```
Strictly this is **cross-correlation** (the filter is not flipped). Deep learning calls it convolution anyway.

### 2.4 A worked 5×5 example (recomputed)
Input (5×5) and filter (3×3):

```
Input             Filter
1 0 1 0 1         1 0 1
0 1 0 1 0         0 1 0
1 0 1 0 1         1 0 1
0 1 0 1 0
1 0 1 0 1
```
At position (0, 0) the patch is [[1,0,1],[0,1,0],[1,0,1]]. Multiply with the filter and add: 1+0+1+0+1+0+1+0+1 = **5**. The full output (3×3) is:

```
5 0 5
0 5 0
5 0 5
```
(The study page prints 4 3 4 / 2 4 2 / 4 3 4, which is wrong. Always recompute.)

Output size here: (5 − 3 + 0)/1 + 1 = **3**.

---

## Part 3. Filters, feature maps and receptive field (lecture 3.3)

### 3.1 What do filters detect?
Like Instagram filters, each CNN filter highlights one pattern. Filters are **learned by backpropagation**, not designed by hand.

| Depth | What the filters learn | Examples |
|---|---|---|
| Layer 1 | edges, gradients, colours | horizontal / vertical edges, colour blobs |
| Layers 2-3 | textures, corners, patterns | fur, wheel shape, grids |
| Layers 4-5 | object parts | eyes, wheels, windows |
| Deeper | whole objects or scenes | faces, cars, buildings |

Classical hand-made edge detectors (for reference): Sobel horizontal `[[-1,-2,-1],[0,0,0],[1,2,1]]`, Sobel vertical `[[-1,0,1],[-2,0,2],[-1,0,1]]`, Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]`. A CNN learns filters like these on its own.

### 3.2 Feature maps and shapes
The output of one filter is a **feature map** (activation map). A layer with **K filters** gives **K feature maps**.

```
Input (C_in, H, W)  --Conv with K filters-->  Output (K, H_out, W_out)
```

**Multi-channel convolution:** for an RGB image each filter is a 3-D block (C_in × K_h × K_w). It slides over the image, adds across all channels, and produces **one** 2-D map.
- Filter bank shape: **(K, C_in, K_h, K_w)**
- Example: 32 filters of 3×3 on RGB: shape (32, 3, 3, 3), parameters 32 × (3×3×3 + 1) = **896**.
- The number of output channels equals the number of **filters**, not the number of input channels.

### 3.3 Receptive field
The **receptive field** of a neuron is the part of the **original input** that can influence it. It grows with depth.

**Stride 1, kernel 3×3, stacked:** 1 layer → 3×3, 2 layers → 5×5, 3 layers → **7×7** (grows by 2 each layer: RF = 1 + 2n). A past Quiz asked exactly this (three 3×3 conv layers, stride 1, answer **7**).

**Stacking small filters beats one big filter:** two 3×3 layers have the same receptive field (5×5) as one 5×5 layer but fewer parameters (per channel pair: 2×9 = **18** vs **25**; with 64 channels: 73,728 vs 102,400) and **two ReLUs instead of one** (more non-linearity). This is why VGG uses only 3×3 filters.

### 3.4 Receptive field with stride or pooling (the Quiz 1 trap)
When a layer has stride (or a pooling layer with stride), the following layers take bigger steps over the input, so the receptive field grows **faster**.

**Rule, going layer by layer:** keep two numbers, RF (receptive field) and jump J (distance between neighbouring outputs, measured in input pixels). Start with RF = 1, J = 1.
```
RF ← RF + (k − 1) × J
J  ← J × stride
```
| Layers (kernel, stride) | RF after each layer | Final RF |
|---|---|---|
| (3,1), (3,1), (3,1) | 3, 5, 7 | **7** |
| (3,2), (3,1) | 3, then 3 + 2×2 = 7 | **7** (stride 2 first makes the second layer see more) |
| (3,1), pool (2,2), (3,1) | 3, then 3 + 1×1 = 4, J = 2, then 4 + 2×2 = 8 | **8** |
| (3,1), (3,2), (3,1) | 3, 5, J = 2, then 5 + 2×2 = 9 | **9** |

**Remember:** stride 2 does **not** shrink the receptive field. It makes it **larger**. (You lost a mark in Quiz 1 on this.)

---

## Part 4. CNN hyperparameters (lecture 3.4)

### 4.1 The four knobs
**1. Kernel size** (the spatial size of the filter):
| Size | Typical use |
|---|---|
| 1×1 | mix channels, reduce or expand channel count (Network-in-Network) |
| 3×3 | the standard: good balance of context and cost |
| 5×5 | larger context, early layers of some networks |
| 7×7 | very large, usually only the first layer (ResNet) |

**2. Stride:** how far the filter moves each step. Stride 1 keeps the size; **stride 2 halves** the size (a form of downsampling).

**3. Padding:** zeros added around the border.
| Type | Value | Effect |
|---|---|---|
| Valid (no padding) | p = 0 | output shrinks: 28×28 with 3×3 → 26×26 |
| Same | p = (k − 1)/2 (for stride 1) | output size = input size: 28×28, 3×3, p = 1 → 28×28 |
| Full | p = k − 1 | output grows |

**4. Number of filters (channels):** the "width" of the layer = how many patterns it can detect. A common pattern doubles them at every downsampling: 32 → 64 → 128 → 256.

### 4.2 The output size formula (memorize)
```
Output size = floor( (N − F + 2P) / S ) + 1
```
N = input size, F = kernel size, P = padding, S = stride. Apply it separately to height and width.

| N | F | P | S | Output |
|---|---|---|---|---|
| 32 | 5 | 2 | 1 | (32 − 5 + 4)/1 + 1 = **32** (same padding) |
| 28 | 3 | 0 | 1 | (28 − 3)/1 + 1 = **26** |
| 28 | 3 | 1 | 1 | **28** |
| 224 | 7 | 3 | 2 | floor((224 − 7 + 6)/2) + 1 = floor(111.5) + 1 = **112** |
| 32 | 3 | 0 | 2 | floor(29/2) + 1 = 14 + 1 = **15** |
| 28 | 2 (pool) | 0 | 2 | (28 − 2)/2 + 1 = **14** |

**Always use floor** (round down). If the division is not exact, the last positions that do not fit are dropped.

---

## Part 5. CNN network layers (lecture 3.5)

Think of an assembly line: convolution **detects**, ReLU **removes noise**, pooling **summarizes**, batch norm is **quality control**.

| Layer | What it does | Parameters? |
|---|---|---|
| **Convolution** | applies learned filters, one feature map per filter | yes, K × (C_in × k × k + 1) |
| **ReLU** | element-wise max(0, z). Without it, stacked convolutions collapse into one linear operation | no |
| **Max pooling** | takes the maximum of each window. Keeps the strongest activations | no |
| **Average pooling** | takes the average of each window. Smoother | no |
| **Global average pooling (GAP)** | averages each **whole feature map** to one number. Replaces flatten + dense layers in modern networks | no |
| **Batch normalization** | normalizes activations within a mini-batch; stabilizes training, allows a higher learning rate, mild regularization | yes: **2 learnable per channel** (γ and β). The running mean and variance are stored but are **not** trained parameters |
| **Dropout2d** | drops **entire feature maps (channels)**, not single pixels | no |
| **Fully connected (dense)** | after flattening, produces the final class scores | yes |

**Typical order:** Conv → BatchNorm → ReLU → Pooling → (repeat) → Flatten → FC → Output.

**Pooling facts that get asked:**
- Pooling has **no learnable parameters**.
- A 2×2 pool with stride 2 halves height and width, so 4× fewer values.
- It changes the spatial size but **not the number of channels**.

**Train mode vs eval mode (a Quiz 1 mistake):** `Dropout` and `BatchNorm` behave differently in training and evaluation. A model is in **train mode by default**, so dropout is **active even inside `torch.no_grad()`**. Call `model.eval()` to switch it off. `no_grad` only turns off gradient tracking, it does not change dropout.

---

## Part 6. CNN architecture and data augmentation (lecture 3.6)

### 6.1 A typical CNN (shapes after each block)
```
Input (3, 224, 224)
Block 1: Conv(3→32, 3×3)   → BN → ReLU → MaxPool(2×2)  → (32, 112, 112)
Block 2: Conv(32→64, 3×3)  → BN → ReLU → MaxPool(2×2)  → (64, 56, 56)
Block 3: Conv(64→128, 3×3) → BN → ReLU → MaxPool(2×2)  → (128, 28, 28)
Block 4: Conv(128→256,3×3) → BN → ReLU → MaxPool(2×2)  → (256, 14, 14)
Global average pooling                                   → (256, 1, 1)
Flatten                                                  → (256)
FC(256→128) → ReLU → Dropout(0.5)
FC(128→num_classes)
```
(The convolutions use padding 1 so only the pooling changes the size.) **Pattern:** spatial size goes down, channel count goes up.

### 6.2 Data augmentation
Random transformations applied to training images to create variety. It is the most effective regularizer for image models.

| Transform | Effect | Use when |
|---|---|---|
| RandomHorizontalFlip | mirror left-right | most tasks (not digits or text) |
| RandomRotation | rotate by ± degrees | objects can be rotated |
| RandomResizedCrop | crop and resize | scale varies |
| ColorJitter | random brightness, contrast, hue | lighting varies |
| RandomErasing | mask random patches | occlusion robustness |
| GaussianBlur | random blur | focus or quality varies |

**Key rule:** augmentation is applied **only to the training set, never to validation or test data.** It is applied **on the fly**: every time a sample is loaded it gets a different random transformation, so the stored dataset does not grow.

---

## Part 7. Convolution from scratch (lecture 3.7)

The idea is a **stencil**: slide a small cutout over the page, multiply what you see by the stencil values, add them up. A high score means "this patch matches my pattern".

```python
import numpy as np

def conv2d(image, kernel, stride=1, padding=0):
    if padding > 0:
        image = np.pad(image, padding)                 # zeros around the border
    H, W = image.shape
    kh, kw = kernel.shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i*stride : i*stride + kh, j*stride : j*stride + kw]
            out[i, j] = (patch * kernel).sum()         # element-wise multiply, then add
    return out
```
**Edge-detector demo:** an image that is dark on the left and bright on the right, convolved with a vertical-edge kernel `[[-1,0,1],[-1,0,1],[-1,0,1]]`, gives large values exactly along the boundary and zero in flat regions.

**Multi-channel:** do the same for each input channel and **add the results** to get one output map per filter.

**What CNNs actually learn:** these kernels are not designed, they are learned by backpropagation. Early layers converge to edge-like filters, deeper layers to task-specific patterns.

---

## Part 8. Pooling from scratch (lecture 3.8)

Pooling is like summarizing a paragraph in one sentence: **max pooling** keeps the most important word, **average pooling** keeps the gist.

```python
def pool2d(x, size=2, stride=2, mode="max"):
    H, W = x.shape
    out_h = (H - size) // stride + 1
    out_w = (W - size) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = x[i*stride : i*stride + size, j*stride : j*stride + size]
            out[i, j] = window.max() if mode == "max" else window.mean()
    return out
```
**Worked example** (4×4 input, 2×2 pool, stride 2):
```
1 3 2 1
4 2 5 3
1 1 0 2
0 2 4 1
```
Compute window by window:
- Top-left window [[1,3],[4,2]]: max **4**, mean (1+3+4+2)/4 = **2.5**
- Top-right [[2,1],[5,3]]: max **5**, mean **2.75**
- Bottom-left [[1,1],[0,2]]: max **2**, mean **1.0**
- Bottom-right [[0,2],[4,1]]: max **4**, mean **1.75**

So max pooling gives [[4,5],[2,4]] and average pooling gives [[2.5,2.75],[1.0,1.75]].

**Why pool?**
- **Dimensionality reduction:** 2×2 with stride 2 halves each side (4× fewer values).
- **Translation invariance:** small shifts barely change the max or average.
- **Larger receptive field** for later layers.
- **Less overfitting:** fewer positions to memorize.

**Pooling backprop (a favourite):** in max pooling the gradient flows **only to the position that held the maximum** ("max routing"). All other positions in that window get **zero** gradient. In average pooling the gradient is split equally among the window positions.

---

## Part 9. Convolution in PyTorch (lecture 3.9)

```python
import torch, torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
x = torch.randn(8, 3, 32, 32)          # (batch N, channels C, height H, width W)
y = conv(x)                            # y.shape = (8, 16, 32, 32)

conv.weight.shape      # (16, 3, 3, 3)   = (out, in, kh, kw)
conv.bias.shape        # (16,)           one bias per output channel
```
- `Conv2d` expects a **4-D input (N, C, H, W)**. A single image needs `unsqueeze(0)`.
- **Parameters:** 16 × (3×3×3) + 16 = **448**.
- **Stride and padding** change only the output size (formula in Part 4), not the parameter count.
- `padding="same"` keeps the size (stride 1 only).

**1×1 convolution:** kernel size 1. It does not look at neighbours, it **mixes channels** at each pixel. The spatial size stays the same.
- `nn.Conv2d(256, 64, kernel_size=1)` turns (256, H, W) into (64, H, W), with 256 × 64 + 64 = **16,448** parameters.
- Used to cut channels before an expensive 3×3 or 5×5 (a "bottleneck", Week 4).

---

## Part 10. Pooling in PyTorch (lecture 3.10)

```python
nn.MaxPool2d(kernel_size=2)               # stride defaults to the kernel size → halves H and W
nn.AvgPool2d(kernel_size=2)
nn.AdaptiveAvgPool2d(1)                   # global average pooling: any (C, H, W) → (C, 1, 1)
nn.AdaptiveAvgPool2d((7, 7))              # force an exact output size whatever the input
```
- **Default stride = kernel size** (a common trap: `MaxPool2d(2)` already has stride 2).
- **Adaptive pooling** always returns the output size you ask for, so the network works with **any input resolution**. Most modern networks use `AdaptiveAvgPool2d(1)` instead of flattening, which also cuts parameters a lot before the classifier.

---

## Part 11. CNN image classification (lectures 3.11, 3.12, 3.13)

### 11.1 A complete CNN (3.11) for Fashion MNIST
```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # (32, 14, 14)
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (64, 7, 7)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # 64 × 7 × 7 = 3136
            nn.Linear(3136, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes),        # raw logits
        )
    def forward(self, x):
        return self.classifier(self.features(x))
```
**Parameter count (verified):**
- Conv1: 32 × (3×3×1) + 32 = **320**
- Conv2: 64 × (3×3×32) + 64 = **18,496**
- FC1: 3136 × 128 + 128 = **401,536**
- FC2: 128 × 10 + 10 = **1,290**
- **Total = 421,642**

The convolutions hold only about 19K of the parameters; **almost all the parameters sit in the first fully connected layer**. Replacing the flatten with global average pooling would remove most of them. (The portal's exact architecture may differ; use this as the pattern. The lecture quotes about 120K parameters for its own version versus about 567K for the Week 2 MLP.)

**The Flatten size is the usual bug:** after two pools a 28×28 image is 7×7, so 64 channels × 7 × 7 = 3136. If you change padding or add a pool, recompute this number or you get a shape error.

### 11.2 Data and DataLoaders (3.12)
```python
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
```
A DataLoader hands you one **batch** at a time and **reshuffles every epoch**. `pin_memory=True` speeds up CPU-to-GPU copying and `num_workers=2+` loads data in parallel. Both are free speedups.

### 11.3 Training (3.13)
```python
criterion = nn.CrossEntropyLoss()          # raw logits + class indices
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(10):
    model.train()
    for xb, yb in train_loader:
        loss = criterion(model(xb), yb)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        ...                                 # validation loss and accuracy
```
**Expected results on Fashion MNIST (from the lecture page, approximate):**
| Model | Parameters | Test accuracy |
|---|---|---|
| MLP (Week 2) | ~567K | ~87-89% |
| Simple CNN | ~120K | ~91-93% |
| CNN + augmentation | ~120K | ~92-94% |

**Takeaway:** the CNN is more accurate with fewer parameters because it exploits local connectivity, weight sharing and hierarchical features.

---

## Part 12. Common errors in Week 3

| Symptom | Cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied` at the first Linear | wrong flatten size | recompute C × H × W after the last pool |
| `Expected 4D input` | passed one image (C, H, W) | `x.unsqueeze(0)` |
| `expected input to have 3 channels, but got 1` | `in_channels` does not match the data | set `in_channels` to the real channel count |
| Image looks wrong in matplotlib | (C, H, W) shown as (H, W, C) | `img.permute(1, 2, 0)` |
| Output size not what you expected | forgot floor, or stride/padding misread | use the formula, round **down** |
| Test accuracy lower than expected after adding augmentation | augmentation applied to the test set | apply it to train only |
| Predictions noisy at test time | forgot `model.eval()` (dropout or BN still in training mode) | call `model.eval()` |

---

## Part 13. Exam traps (from the Quiz 1 and Quiz 2 PYQ patterns)

1. **Output size:** use ⌊(N − F + 2P)/S⌋ + 1 and write each step. Same padding with stride 1 keeps the size.
2. **Conv parameters:** (F × F × C_in + 1) × K. The bias is **one per filter**. Check whether bias=False.
3. **Receptive field:** stride 1 stacks give 1 + 2n; with stride, use RF += (k − 1) × jump. Stride makes it **larger**.
4. **Pooling:** no parameters; default stride = kernel size; channels unchanged.
5. **`requires_grad` / train mode:** dropout is active in train mode even under `no_grad`.
6. **Which layer holds the parameters?** In a CNN classifier the first FC layer usually does.
7. **Shapes:** write (N, C, H, W) after every layer. Flatten gives (N, C×H×W).
8. **Max pooling gradient:** goes to the max position only.
9. **Why CNN over MLP:** fewer parameters (weight sharing), local patterns, translation equivariance.
10. **Normalization uses (x − mean) / std** with the mean and std of the **training** data.

---

## Part 14. Quick formula sheet

```
Output size            = floor((N − F + 2P)/S) + 1
Conv parameters        = K × (F × F × C_in + 1)
Conv weight shape      = (K, C_in, F, F)         bias shape = (K,)
Same padding (S=1)     : P = (F − 1)/2
Receptive field        : RF ← RF + (k − 1)·J ;  J ← J·S   (start RF=1, J=1);  stride 1 stack: 1 + 2n
Two 3×3 vs one 5×5     : 18 vs 25 parameters per channel pair, 2 ReLUs vs 1
Pooling                : no parameters, stride defaults to kernel size
BatchNorm parameters   : 2 per channel (γ, β)
1×1 conv parameters    : C_in × C_out + C_out
PyTorch image layout   : (N, C, H, W);   matplotlib: (H, W, C) → permute(1, 2, 0)
MLP first layer (224×224×3 → 1024) : 154,141,696      CNN 32 filters 3×3 on RGB : 896
SimpleCNN above        : 320 + 18,496 + 401,536 + 1,290 = 421,642
```

---

