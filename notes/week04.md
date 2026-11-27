# DA2001 Week 4 Notes: Famous CNNs, Transfer Learning and Image Segmentation (U-Net)

**How to use these notes:** read Part 1 (the famous architectures and the one idea each introduced), Part 2 (transfer learning in theory), Parts 3-5 (the transfer-learning project in the order of the lectures), then Parts 6-9 (segmentation and U-Net), then Parts 10-12 (errors, exam traps, formulas). Week 3 gave you the layers. Week 4 shows how real networks are put together and how to reuse them. **Quiz 1 lost marks here** (U-Net input sizes, argmax, Inception parameters), so Part 11 matters.

> **Check against the portal.** The lecture list and wording come from the unofficial degreedost page, not the portal video. All numbers below were recomputed.

---

## Part 1. Famous CNN architectures (lecture 4.1)

### 1.1 The ImageNet timeline
The ImageNet challenge (ILSVRC: 1.2 million images, 1,000 classes) drove CNN progress. Each winner added **one key idea**.

| Year | Network | Top-5 error | Key innovation |
|---|---|---|---|
| 2012 | **AlexNet** | 16.4% | first deep CNN trained on GPUs; **ReLU**; **dropout** |
| 2014 | **VGGNet** (VGG-16/19) | 7.3% | deeper is better; **only 3×3 convolutions** |
| 2014 | **GoogLeNet / Inception** | 6.7% | **Inception module** (parallel filter sizes), **1×1 bottleneck** |
| 2015 | **ResNet** | 3.6% | **residual (skip) connections**, 152 layers |
| 2017 | **DenseNet** | ~3.5% | each layer connected to **all** earlier layers |
| 2019+ | **EfficientNet** | ~2% | **compound scaling** of depth × width × resolution |

### 1.2 AlexNet (2012)
8 layers (5 convolution + 3 fully connected), about 60 million parameters. It started the deep-learning era: **ReLU** instead of sigmoid/tanh (faster training), **dropout** against overfitting, trained on two GPUs.

### 1.3 VGGNet (2014)
Proved that **depth matters**, using only **3×3 convolutions** stacked 16 or 19 deep. Very uniform and simple but heavy: about **138 million parameters** (most of them in the fully connected layers: the first alone has 25,088 × 4,096 + 4,096 = 102,764,544).

VGG-16 layout: Conv64×2 → Pool → Conv128×2 → Pool → Conv256×3 → Pool → Conv512×3 → Pool → Conv512×3 → Pool → FC4096 → FC4096 → FC1000.

### 1.4 GoogLeNet / Inception (2014)
**Inception module:** instead of choosing one filter size, apply **1×1, 3×3 and 5×5 convolutions (and a pooling branch) in parallel** to the same input and **concatenate** the results along the channel dimension. The network picks the useful scales itself. About 5 million parameters, roughly 12 times fewer than AlexNet with better accuracy.

**The 1×1 bottleneck (very testable):** a 1×1 convolution first **reduces the number of channels**, then the expensive 3×3 or 5×5 runs on fewer channels.

Worked example: input has 192 channels, we want 32 output channels from a 5×5 convolution.
- **Direct 5×5:** 192 × 5 × 5 × 32 + 32 = **153,632** parameters.
- **With a 1×1 reduction to 16 channels first:** (192 × 16 + 16) + (16 × 5 × 5 × 32 + 32) = 3,088 + 12,832 = **15,920** parameters.
- That is about **9.7 times fewer** (roughly 10×), with the same output size and the same receptive field.

**Concatenation vs addition (do not mix them up):**
- Inception **concatenates** branch outputs: channels **add up** (for example 64 + 128 + 32 + 32 = 256 channels). The height and width of all branches must match.
- ResNet **adds** element by element: shapes must be **identical** and the channel count stays the same.

### 1.5 ResNet (2015): the most important one
**The degradation problem:** very deep plain networks (50+ layers) did **worse** than shallow ones. Not because of overfitting but because they became hard to optimize (gradients degrade).

**The fix, a residual block with a skip connection:**
```
plain block:      output = F(x)
residual block:   output = F(x) + x          ← the "+ x" is the skip connection
```
The block learns the **residual** F(x) = H(x) − x (what to *add* to the input), which is easier than learning the whole function. If the best thing to do is nothing, the block can simply learn F(x) ≈ 0 and pass x through.

**Why gradients survive:** ∂output/∂x = ∂F/∂x + **1**. The "+1" is a direct highway for gradients, so even if the layers in F squash the gradient, the identity path still carries it back ("gradient highway").

**Shape rule:** F(x) and x must have the **same shape** to be added. When a block changes the number of channels or halves the size, the skip path uses a **1×1 convolution (with stride 2)** to match ("projection shortcut").

Variants: ResNet-18, 34, 50, 101, 152 (the number is the layer count). ResNets are still the backbone of many modern models.

### 1.6 DenseNet and EfficientNet (one line each)
- **DenseNet:** each layer receives the **concatenated** feature maps of all earlier layers (dense connections). Strong feature reuse, fewer parameters.
- **EfficientNet:** scales **depth, width and input resolution together** with one fixed ratio (**compound scaling**), instead of scaling just one.

### 1.7 Quick summary table
| Network | Remember it for |
|---|---|
| AlexNet | ReLU + dropout + GPUs, 8 layers |
| VGG | only 3×3 convs, very deep, 138M parameters |
| GoogLeNet | Inception module, 1×1 bottleneck, few parameters |
| ResNet | skip connection F(x) + x, 152 layers |
| DenseNet | concatenate all earlier layers |
| EfficientNet | compound scaling |

---

## Part 2. Transfer learning (lecture 4.2)

**The core idea:** training a CNN from scratch needs a huge dataset and lots of compute. Instead, take a network already trained on a big dataset (for example ImageNet) and **adapt it to your task**. Early layers learn universal features (edges, textures) that transfer to almost any image problem. Only the later layers need to be task-specific.

*Analogy:* a chef trained in French cooking adapting to Italian cooking. Knife skills and heat control carry over. Only the recipes are new.

### 2.1 Two strategies
**1. Feature extraction (freeze the backbone)**
- Load a pretrained model.
- **Freeze** all pretrained layers (no gradient updates).
- Replace only the **final classification head**.
- Train only the new head.
- Best when your dataset is **small and similar to ImageNet**.

**2. Fine-tuning (unfreeze some or all layers)**
- Load a pretrained model and replace the head.
- **Unfreeze** some or all layers.
- Train with a **low learning rate** so you do not destroy the pretrained features.
- Best when your dataset is **medium or large, or different from ImageNet**.

### 2.2 Which one to use?
| Your data size | Similar to ImageNet? | Strategy |
|---|---|---|
| Small (< 1K images) | Yes | feature extraction (freeze all) |
| Small (< 1K) | No | feature extraction, maybe fine-tune the top layers |
| Medium (1K-100K) | Yes | fine-tune the top layers |
| Medium (1K-100K) | No | fine-tune many/all layers with a low learning rate |
| Large (100K+) | any | fine-tune everything, or train from scratch |

**Power of transfer learning:** a pretrained ResNet-50 fine-tuned on 500 medical images often beats a custom CNN trained from scratch on 50,000.

---

## Part 3. The transfer-learning project: overview, dataset, exploration (lectures 4.3, 4.4, 4.5)

### 3.1 Workflow (4.3)
1. Collect/accumulate a custom dataset.
2. Explore the data distribution.
3. Preprocess (resize, **normalize with ImageNet statistics**).
4. Load a pretrained model and replace the head.
5. Choose feature extraction or fine-tuning.
6. Train and evaluate.

Pretrained models available in `torchvision.models`: ResNet, VGG, EfficientNet, MobileNet, DenseNet, and more.

### 3.2 Organizing the dataset (4.4)
`ImageFolder` expects **one sub-folder per class**:
```
dataset/
  train/  class_1/ img001.jpg ...   class_2/ ...   class_3/ ...
  val/    class_1/ ...              class_2/ ...    class_3/ ...
  test/   class_1/ ...              class_2/ ...    class_3/ ...
```
```python
from torchvision import datasets
train_ds = datasets.ImageFolder("dataset/train", transform=train_tfms)
train_ds.classes        # ['class_1', 'class_2', 'class_3']   (sorted alphabetically)
train_ds.class_to_idx   # {'class_1': 0, 'class_2': 1, 'class_3': 2}
```
The **folder name is the label**. Class indices follow the **alphabetical order** of the folder names.

**Class imbalance** (500 photos of one class, 10 of another): the model just memorizes the popular class. Fixes:
- **class weights** in the loss: `nn.CrossEntropyLoss(weight=w)`, with larger weights for rare classes;
- **oversampling** the rare class (`WeightedRandomSampler`) or augmenting it more;
- judge the result by **per-class precision, recall and F1**, not accuracy alone.

### 3.3 Data exploration (4.5)
Before training, study the data like a detective:
- **Samples per class:** plot a bar chart of the counts (spot imbalance).
- **Visualize a few images per class** (spot wrong labels or junk).
- **Image statistics:** sizes, brightness, per-channel mean and std, aspect ratios, corrupt files.
This prevents surprises and helps you choose the strategy.

---

## Part 4. Preprocessing, using the pretrained model, training (lectures 4.6, 4.7, 4.8)

### 4.1 ImageNet normalization (4.6), a classic trap
Pretrained models were trained on ImageNet images normalized with fixed statistics. You **must use the same ones**:
```
ImageNet mean = [0.485, 0.456, 0.406]      (R, G, B)
ImageNet std  = [0.229, 0.224, 0.225]
```
```python
train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tfms = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```
- Skipping this, or using the wrong values, feeds the network **out-of-distribution inputs** and accuracy collapses even though the model is "pretrained".
- **Augmentation only on training**; validation/test use a fixed resize and centre crop.
- `Normalize` works on tensors, so it comes **after** `ToTensor()`.
- The standard input size is **224×224**.

### 4.2 Replacing the head (4.7)
Where the final layer sits depends on the architecture (always check `print(model)`):

| Architecture | Final layer to replace |
|---|---|
| ResNet | `model.fc` |
| VGG | `model.classifier[6]` |
| EfficientNet | `model.classifier[1]` |
| MobileNet | `model.classifier[1]` |

**Strategy 1: feature extraction**
```python
import torch.nn as nn
from torchvision import models

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False                    # freeze everything
model.fc = nn.Linear(2048, num_classes)        # new head: requires_grad=True by default
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)   # only the head is trained
```
New head size for 10 classes: 2048 × 10 + 10 = **20,490 trainable parameters** (against about 25.6 million in the whole ResNet-50). For 1000 classes the original head has 2,049,000.

**Strategy 2: fine-tuning**
```python
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(2048, num_classes)
optimizer = torch.optim.Adam([
    {"params": model.fc.parameters(), "lr": 1e-3},          # new head: normal learning rate
    {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": 1e-5},  # backbone: tiny
])
```
Fine-tune with a **low learning rate** (1e-4 to 1e-5) for the pretrained layers. A large learning rate wipes out the useful features ("catastrophic forgetting").

**Freezing facts to know:**
- A frozen layer has `requires_grad=False` so it gets no gradient and is not updated.
- Give the optimizer only the parameters you want to train (or it still works but wastes memory).
- Frozen BatchNorm layers still update their running statistics in train mode. To keep the backbone truly fixed, call `.eval()` on the frozen part.

### 4.3 Training and evaluation (4.8)
Same loop as before (`CrossEntropyLoss`, forward, loss, `zero_grad`, `backward`, `step`) with **early stopping**: track the validation loss and stop when it has not improved for `patience` epochs, then reload the best checkpoint.

**Expected performance on about 1K custom images (from the lecture page, approximate):**
| Approach | Accuracy | Training time |
|---|---|---|
| Train from scratch | ~50-65% | hours |
| Feature extraction (frozen ResNet) | ~85-92% | minutes |
| Fine-tuning (unfreeze top layers) | ~90-95% | ~30 min |

*Early stopping analogy:* a student stops studying when fatigue starts making things worse. Stop at the peak and keep the weights from that moment.

---

## Part 5. Image segmentation: the idea and U-Net (lecture 4.9)

### 5.1 What segmentation is
Classification gives one label per image. **Semantic segmentation gives a class label to every pixel.** The output is a **mask** with the same height and width as the input.

```
Input  (3, H, W)  →  segmentation model  →  Output (num_classes, H, W)
Each pixel's class = argmax over the channel dimension
```
**Shapes with a batch:** the model output is **(N, num_classes, H, W)**. The predicted mask is `logits.argmax(dim=1)`, shape **(N, H, W)**. For one image without a batch, the class dimension is `dim=0`.

> **Argmax trap (Quiz 1):** `torch.argmax(x)` **without `dim`** flattens the tensor and returns **one index into the flattened tensor**, not a position (row, column). Always check whether `dim` is given.

### 5.2 The U-Net architecture
Designed for medical image segmentation (Ronneberger et al., 2015). It is **U-shaped**: an **encoder** that shrinks the image, a **bottleneck**, and a **decoder** that grows it back.

```
Input (3, 256, 256)
ENCODER (contracting path, downsamples, extracts features)
  Conv(3→64)+Conv      → Pool → (64, 128, 128)
  Conv(64→128)+Conv    → Pool → (128, 64, 64)
  Conv(128→256)+Conv   → Pool → (256, 32, 32)
  Conv(256→512)+Conv   → Pool → (512, 16, 16)
BOTTLENECK
  Conv(512→1024)+Conv         → (1024, 16, 16)
DECODER (expanding path, upsamples, recovers spatial detail)
  UpConv(1024→512) + CONCAT(skip) + Conv → (512, 32, 32)
  UpConv(512→256)  + CONCAT(skip) + Conv → (256, 64, 64)
  UpConv(256→128)  + CONCAT(skip) + Conv → (128, 128, 128)
  UpConv(128→64)   + CONCAT(skip) + Conv → (64, 256, 256)
Final 1×1 Conv(64→num_classes)    → (num_classes, 256, 256)
```
**Key innovation: skip connections.** The encoder loses fine spatial detail while downsampling; the decoder upsamples but lacks that detail. U-Net **concatenates** the encoder feature map with the matching decoder feature map, so the decoder gets both **"what"** (deep semantic features) and **"where"** (fine spatial detail).

**Facts that get tested:**
- **Four pooling steps halve the size four times: the input height and width must be divisible by 2⁴ = 16.** 256 and 240 and 64 work; 250, 225 and 100 do not (the decoder's up-sampled size would not match the skip connection). (Quiz 1 Q11.)
- Skip connections in U-Net **concatenate** (channels double before the next convolution: for example 512 up-sampled + 512 skipped = 1,024 channels). ResNet skips **add**.
- The decoder uses **up-convolution** (`nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)` doubles height and width).
- The last layer is a **1×1 convolution** that maps the 64 channels to `num_classes`.
- Sizes along the encoder for 256 input: 256 → 128 → 64 → 32 → 16.

**Analogy:** Google Maps. The encoder zooms out to see the city layout (what). The decoder zooms back in to the street level (where). Skip connections are landmarks remembered from the zoomed-out view.

### 5.3 Loss functions for segmentation
| Loss | Description | Good for |
|---|---|---|
| Cross-entropy | per-pixel classification loss | balanced classes |
| **Dice loss** | 1 − 2·\|A∩B\| / (\|A\| + \|B\|) | imbalanced classes (small objects) |
| BCE + Dice | combined | best of both |
| Focal loss | down-weights easy pixels | extreme imbalance |

`nn.CrossEntropyLoss` for segmentation takes logits **(N, C, H, W)** and a mask **(N, H, W)** of **class indices (dtype long)**. Binary segmentation with `BCEWithLogitsLoss` takes logits (N, 1, H, W) and a **float** mask (N, 1, H, W).

---

## Part 6. Segmentation data (lectures 4.10, 4.11)

### 6.1 Dataset structure (4.10)
Segmentation needs **pairs**: an image and a mask of the **same height and width**.
```
segmentation_data/
  images/ img_001.png img_002.png ...
  masks/  img_001.png img_002.png ...      ← each pixel value = class ID
```
A custom `Dataset` returns `(image, mask)`. The mask is a 2-D array of integers (0 = background, 1 = class 1, ...). It must be **long** for cross-entropy and must **not** be normalized or interpolated smoothly (resize it with nearest-neighbour so class IDs do not blend into fake values).

*Analogy:* masks are like coloring books: the image is the line drawing, the mask is the colored version with one color (class) per region.

### 6.2 Paired augmentation (4.10, 4.11)
Spatial transforms (flip, rotate, crop) must be applied **identically to the image and its mask**, otherwise the labels no longer line up with the pixels (like rotating a map but not its legend). Use `torchvision.transforms.v2` or `albumentations`, which transform the pair together.

```python
import albumentations as A
tfm = A.Compose([A.HorizontalFlip(p=0.5), A.RandomCrop(256, 256), A.Normalize()])
out = tfm(image=img, mask=mask)       # same random flip/crop applied to both
```
Colour changes (brightness, contrast) apply to the **image only**.

---

## Part 7. Segmentation training and evaluation (lecture 4.12)

### 7.1 Dice loss
```python
def dice_loss(logits, target, smooth=1.0):
    probs = torch.sigmoid(logits)                    # binary case
    inter = (probs * target).sum()
    return 1 - (2 * inter + smooth) / (probs.sum() + target.sum() + smooth)
```
The `smooth` term avoids division by zero when a mask is empty.

### 7.2 Segmentation metrics
Let A = predicted mask, B = ground-truth mask (sets of pixels), and TP, FP, FN = pixel counts.

```
IoU (Jaccard) = |A ∩ B| / |A ∪ B|  = TP / (TP + FP + FN)
Dice (F1)     = 2|A ∩ B| / (|A| + |B|) = 2TP / (2TP + FP + FN)
Pixel accuracy = correct pixels / all pixels
```
**Worked example:** TP = 30, FP = 10, FN = 20.
- IoU = 30 / (30 + 10 + 20) = **0.5**
- Dice = 60 / (60 + 10 + 20) = **0.667**
- Same example with sets: |A| = 40, |B| = 50, intersection 30 → Dice = 60/90 = 0.667, IoU = 30/(40 + 50 − 30) = 0.5.
- **Relation:** Dice = 2·IoU / (1 + IoU) (check: 2 × 0.5 / 1.5 = 0.667). **Dice is always at least IoU**, and they are equal at 0 and 1.

*Analogy:* IoU is two cookie cutters on dough: overlapping area divided by the total area covered by both. Perfect overlap = 1, no overlap = 0.

**Pixel-accuracy trap:** if 95% of the image is background, predicting "all background" gives **95% pixel accuracy** and finds nothing. Use IoU or Dice.

### 7.3 Training loop and visualizing
Same loop as always (forward → loss → zero_grad → backward → step), with Dice or BCE+Dice or cross-entropy as the loss. Show the image, the true mask and the predicted mask side by side for a few validation samples.

**Looking ahead:** U-Net is the backbone of **diffusion models** (they use a U-Net to predict noise), so this architecture pays off again in Week 6 and later.

---

## Part 8. Common errors in Week 4

| Symptom | Cause | Fix |
|---|---|---|
| Accuracy terrible with a pretrained model | missing or wrong ImageNet normalization | use the mean/std above |
| Size mismatch in U-Net `torch.cat` | input not divisible by 16 | resize/crop to a multiple of 16 |
| `Expected Long` in segmentation loss | mask loaded as float or uint8 | `mask.long()` |
| Mask has strange values after resizing | bilinear interpolation blended class IDs | use nearest-neighbour for masks |
| Flip applied to image but not mask | transforms done separately | paired transforms |
| Frozen model still changes | forgot `requires_grad=False`, or BN in train mode | freeze and call `.eval()` on frozen parts |
| Wrong head replaced | wrong attribute for the architecture | `print(model)`; ResNet `fc`, VGG `classifier[6]` |
| Class order unexpected | `ImageFolder` sorts folders alphabetically | check `class_to_idx` |
| `RuntimeError: shape mismatch` after replacing the head | wrong `in_features` | read it from `model.fc.in_features` |

---

## Part 9. Exam traps (from the Quiz 1 and Quiz 2 PYQ patterns)

1. **U-Net input size:** with 4 pooling stages the input side must be divisible by **16**. (Quiz 1 Q11: a lost mark.)
2. **`torch.argmax` without `dim`** gives one **flattened index**, not (row, col). With `dim=1` on (N, C, H, W) you get (N, H, W). (Quiz 1 Q13.)
3. **Inception / bottleneck parameter counts:** write each convolution as (in × k × k + 1) × out and add them. The 1×1 reduction cuts the count by about 10× in the standard example. (Quiz 1 Q15.)
4. **Concatenate vs add:** Inception and U-Net **concatenate** (channels add up); ResNet **adds** (shapes must match).
5. **ResNet gradient:** ∂out/∂x = F′(x) + 1, which is why gradients do not vanish.
6. **Transfer learning:** small + similar → freeze everything and train the head; large or different → fine-tune with a low learning rate.
7. **Which layer to replace:** ResNet `fc`, VGG `classifier[6]`, EfficientNet/MobileNet `classifier[1]`.
8. **Normalization:** use the **ImageNet** mean and std for pretrained models.
9. **Segmentation output:** (num_classes, H, W); mask = argmax over the class dimension.
10. **IoU vs Dice:** both measure overlap; Dice = 2·IoU/(1 + IoU); neither is fooled by background the way pixel accuracy is.
11. **Paired augmentation:** geometric transforms on image and mask together.
12. **Dropout/BN in train mode** stay active under `no_grad` (Week 3).

---

## Part 10. Quick formula sheet

```
Residual block:      out = F(x) + x ;   ∂out/∂x = F′(x) + 1
Inception bottleneck: direct 5×5 (192→32) = 153,632 ;  1×1 to 16 then 5×5 = 15,920  (≈ 9.7× fewer)
Conv parameters:     (F·F·C_in + 1) · C_out
New ResNet-50 head (10 classes): 2048·10 + 10 = 20,490
ImageNet mean = [0.485, 0.456, 0.406] ; std = [0.229, 0.224, 0.225] ; input 224×224
U-Net (4 pools): input divisible by 16 ; encoder 256→128→64→32→16 ; skip = CONCAT
Seg output: (N, C, H, W) ; mask = argmax(dim=1) → (N, H, W) ; CE target (N, H, W) long
IoU  = TP / (TP + FP + FN)          Dice = 2TP / (2TP + FP + FN) ;  Dice = 2·IoU/(1 + IoU)
Dice loss = 1 − 2|A∩B| / (|A| + |B|)
Fine-tune LR ≈ 1e-4 to 1e-5 (backbone), new head ≈ 1e-3
```

---

