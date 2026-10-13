# Chapter 1 - PyTorch Workflow

---

## Topic 33 - Introduction to the PyTorch Workflow

Building a model in PyTorch follows the same 6 steps every time.

| Step | Workflow step                 | What happens                                            |
|------|-------------------------------|---------------------------------------------------------|
| 1    | Get data ready                | Turn the data into tensors                              |
| 2    | Build a model                 | Create the structure that will learn                    |
| 3    | Fit the model to the data     | Training: the model adjusts its numbers to fit the data |
| 4    | Make predictions and evaluate | Check how well the model works                          |
| 5    | Save and load the model       | Keep what the model learned for later use               |
| 6    | Put it all together           | Run every step from start to finish                     |

### What Chapter 1 builds

A straight-line model based on a single neuron:

```text
output = input x weight + bias
```

We create data from a line with a known weight and bias. The model starts with random numbers and has to discover the weight and bias by itself, from the data alone.

**Remember**

- Training (step 3) is where the model learns
- Saving a model keeps its learned weights and biases, so it doesn't need training again
- Saved models can be reused later, shared, used in apps, or trained further

---

## Topic 34 - Getting Set Up

```python
import os                                    # load Python's operating-system tools
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid the OpenMP crash on Windows (torch + matplotlib)
import torch                                 # load PyTorch
from torch import nn                         # load PyTorch's model-building parts
import matplotlib.pyplot as plt              # load the chart-drawing part of matplotlib
```

### Importing

| Code                   | What it means                  | Use it as                  |
|------------------------|--------------------------------|----------------------------|
| `import torch`         | Bring in the whole library     | `torch.rand(...)`          |
| `import numpy as np`   | Bring it in with a nickname    | `np.array(...)`            |
| `from torch import nn` | Take one part out of a library | `nn` instead of `torch.nn` |

`nn` (neural network) is PyTorch's toolbox of ready-made model parts: the base for every model (`nn.Module`), learnable numbers (`nn.Parameter`), loss functions, and layers (`nn.Linear`).

### matplotlib

| Function                              | What it does                         |
|---------------------------------------|--------------------------------------|
| `plt.scatter(x, y)`                   | Draws separate dots                  |
| `plt.plot(x, y)`                      | Draws a connected line               |
| `plt.xlabel(...)` / `plt.ylabel(...)` | Labels the x-axis / y-axis           |
| `plt.title(...)`                      | Adds a title                         |
| `plt.legend()`                        | Shows the names given with `label=`  |
| `plt.show()`                          | Displays the chart (and finishes it) |

**Watch out**

- `import matplotlib` alone does not load the drawing functions; use `import matplotlib.pyplot as plt`
- After a kernel restart, run the import cell again or you get `NameError`
- On Windows, torch + matplotlib can crash the kernel; the `KMP_DUPLICATE_LIB_OK` line fixes it

---

## Basics - Straight Lines and How a Model Learns

A straight line:

```text
y = weight x X + bias
```

| Part   | Meaning                           | Effect on the line         |
|--------|-----------------------------------|----------------------------|
| X      | The input                         | Position along the x-axis  |
| weight | Number the input is multiplied by | Tilts the line (how steep) |
| bias   | Number added at the end           | Lifts the line up or down  |
| y      | The output                        | Position along the y-axis  |

**Linear regression** = finding the weight and bias of the straight line that best fits the data (linear = straight line, regression = predicting a number).

| Term         | Meaning                                                     |
|--------------|-------------------------------------------------------------|
| X (features) | The inputs                                                  |
| y (labels)   | The correct answers                                         |
| Prediction   | The model's guess                                           |
| Loss         | One number showing how wrong the predictions are            |
| Training     | Repeatedly adjusting the weight and bias to reduce the loss |

### How a model learns

1. Start with a random weight and bias
2. Predict outputs
3. Measure the loss (how wrong the predictions are)
4. Adjust the weight and bias to reduce the loss
5. Repeat until the predictions are close to the labels

**Remember**

- Without a bias, every line must pass through (0, 0)
- Weights hold most of what a model "knows"
- Stop training when the loss stops going down, or when the test loss starts going up

---

## Topic 35 - Creating a Dataset

We create our own data from a known straight line, so we know the right answer and can check later whether the model learned it.

```python
weight = 0.7                                         # the weight we choose
bias = 0.3                                           # the bias we choose

X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)        # 50 inputs from 0 to 0.98, as a column
y = weight * X + bias                                # the correct answer (label) for every input
```

| Step | Code                           | What it does                                      |
|------|--------------------------------|---------------------------------------------------|
| 1    | `weight = 0.7`, `bias = 0.3`   | Choose the rule (the answer key)                  |
| 2    | `X = torch.arange(0, 1, 0.02)` | Make the inputs (questions)                       |
| 3    | `y = weight * X + bias`        | Calculate the correct answers (labels)            |
| 4    | `.unsqueeze(dim=1)`            | Arrange the data as a column: [samples, features] |

First few data points:

| X (input) | 0.7 x X + 0.3   | y (label) |
|-----------|-----------------|-----------|
| 0.0       | 0.7 x 0.0 + 0.3 | 0.30      |
| 0.2       | 0.7 x 0.2 + 0.3 | 0.44      |
| 0.4       | 0.7 x 0.4 + 0.3 | 0.58      |

**Remember**

- X = inputs (features), y = correct answers (labels)
- Number of points = (end - start) / step, e.g. 1 / 0.02 = 50
- Models expect data shaped as [samples, features]; X has shape [50, 1]
- The model will see X and y, but not the weight and bias

**Watch out**

- `arange` does not include the end value
- Without `.unsqueeze(dim=1)`, X is a flat row with shape [50]

---

## Topic 36 - Training and Test Sets

We split the data so we can check whether the model really learned, or just memorised.

| Set          | School version | Purpose                                    | Usual size |
|--------------|----------------|--------------------------------------------|------------|
| Training set | Textbook       | The model learns from it                   | About 80%  |
| Test set     | Final exam     | Checks the model on data it has never seen | About 20%  |

**Generalization** = doing well on new, unseen data (the real goal).

### Splitting in code

```python
train_split = int(0.8 * len(X))                             # 80% of the examples
train_data, train_label = X[:train_split], y[:train_split]  # first 80%: inputs and labels
test_data, test_label = X[train_split:], y[train_split:]    # last 20%: inputs and labels
```

### Seeing the split and the predictions

```python
def plot_predictions(train_data=train_data, train_labels=train_label,
                     test_data=test_data, test_labels=test_label,
                     predictions=None):
    plt.scatter(train_data, train_labels, label="Training data")  # draw the training examples
    plt.scatter(test_data, test_labels, label="Testing data")     # draw the test examples
    if predictions is not None:                                    # only if predictions were given...
        plt.scatter(test_data, predictions, label="Predictions")  # ...draw them too
    plt.legend()                                                   # show which colour is which
    plt.show()                                                     # display the chart

plot_predictions()  # draw the training and test data (no predictions yet)
```

- Test labels and predictions are drawn at the same inputs (`test_data`), so they can be compared
- Prediction dots on top of the test dots = good model; a big gap = large error

**Remember**

- Testing on training data can't show if the model really learned
- Cut X and y at the same position, so each input keeps its own label
- `None` means "nothing"; `if predictions is not None:` draws predictions only when given
- Real projects usually shuffle the data before splitting; a validation set is also common

**Watch out**

- `int(...)` is needed because positions must be whole numbers
- Run the data cells before the function cell, and re-run it if the data changes

---

## Concept - How a Model Learns (Backpropagation Intuition)

The learning loop: predict, measure the loss, find the direction, take a small step, repeat.

Example: `prediction = weight x x`, with one example x = 3 and correct answer y = 6. The model starts with weight = 1 and uses learning rate 0.05.

| Round | Weight | Prediction (weight x 3) | Error | Loss (error squared) |
|-------|--------|-------------------------|-------|----------------------|
| Start | 1.00   | 3.00                    | -3.00 | 9.00                 |
| 1     | 1.90   | 5.70                    | -0.30 | 0.09                 |
| 2     | 1.99   | 5.97                    | -0.03 | 0.0009               |

Update rule:

```text
new weight = old weight - learning rate x gradient
```

| Term             | Meaning                                                                |
|------------------|------------------------------------------------------------------------|
| Loss             | How wrong the prediction is                                            |
| Gradient         | Which way to change a weight, and how strongly the loss reacts         |
| Backpropagation  | Works out the gradient for every weight, going backwards from the loss |
| Learning rate    | How big each step is                                                   |
| Gradient descent | Repeatedly stepping against the gradient so the loss goes down         |

**Remember**

- The gradient points where the loss rises fastest, so we step the opposite way
- Positive gradient: decrease the weight; negative gradient: increase the weight
- Steps get smaller as the model gets closer to the right answer
- In PyTorch, `loss.backward()` does backpropagation for us (Day 3)

**Watch out**

- A learning rate that is too big overshoots the minimum and training can blow up
- A learning rate that is too small makes learning very slow

---

## Basics - Python Classes

A class is a blueprint; an object is one thing made from it.

```python
class Rickshaw:                                    # the blueprint
    def __init__(self, rate, start_charge):        # setup step: runs when an object is created
        self.rate = rate                           # store the price per km in this object
        self.start_charge = start_charge           # store the starting charge in this object

    def fare(self, km):                            # an action the object can do
        return self.rate * km + self.start_charge  # calculate and give back the fare

auto = Rickshaw(15, 25)                            # create one object
auto.fare(2)                                       # 55
```

| Word          | Meaning                                           |
|---------------|---------------------------------------------------|
| `class Name:` | Creates a blueprint                               |
| `__init__`    | Setup step; runs when an object is created        |
| `self`        | This particular object; `self.x` is its own value |
| `return`      | Gives an answer back to the caller                |

---

## Topic 38 - Building Our First PyTorch Model

```python
class LinearRegressionModel(nn.Module):                # our model, built on nn.Module
    def __init__(self):                                # setup step: runs when the model is created
        super().__init__()                             # run nn.Module's own setup first
        self.weight = nn.Parameter(torch.randn(1, dtype=torch.float),
                                   requires_grad=True) # one learnable weight, starting random
        self.bias = nn.Parameter(torch.randn(1, dtype=torch.float),
                                 requires_grad=True)   # one learnable bias, starting random

    def forward(self, x):                              # the calculation, using the input x
        return self.weight * x + self.bias             # straight line: weight x X + bias

torch.manual_seed(42)                                  # make the random starting numbers repeatable
model_0 = LinearRegressionModel()                      # create the model
```

| Code                                      | Meaning                                                  |
|-------------------------------------------|----------------------------------------------------------|
| `class LinearRegressionModel(nn.Module):` | Model blueprint built on nn.Module                       |
| `super().__init__()`                      | Runs nn.Module's own setup first                         |
| `nn.Parameter(...)`                       | Marks a tensor as learnable                              |
| `torch.randn(1, dtype=torch.float)`       | One random float32 number, centred around 0              |
| `requires_grad=True`                      | Tracks gradients so training can update it               |
| `def forward(self, x):`                   | The calculation; runs when the model is used: `model(x)` |

With seed 42, the model starts at weight 0.3367 and bias 0.1288 (the targets are 0.7 and 0.3).

**Remember**

- Every PyTorch model: `__init__` creates the learnable numbers, `forward` does the calculation
- `nn` is the model-building part of PyTorch, not a separate library; import it before the class
- Writing our own `__init__` replaces nn.Module's, so we call `super().__init__()` first
- `randn` runs only once, when the model is created; training then updates those same numbers
- 0.7 and 0.3 are the rule used to create the data, so they are the answer key to check against

**Watch out**

- `super().__init__()` needs brackets after `super`
- Inside `forward`, use `x` (the input), not `self.x` (that would mean something stored in the model)
- Class names must match exactly when creating the model, or you get `NameError`
- A class cell can run without errors even if it has mistakes; they show up when the model is used

---

## Topic 40 - Important Model-Building Parts

| Part           | What it is                                                   |
|----------------|--------------------------------------------------------------|
| `torch.nn`     | Toolbox of building blocks for models                        |
| `nn.Module`    | Base class every model is built on (must define `forward()`) |
| `nn.Parameter` | A learnable number stored in the model                       |
| `forward()`    | The calculation the model does on the input data             |
| `torch.optim`  | Optimizers that update the parameters to reduce the loss     |

**Autograd:** with `requires_grad=True`, PyTorch tracks every calculation with the parameters and works out the gradients automatically.

**Remember**

- `forward` must be named exactly `forward`; `model(x)` runs it automatically
- Data flows forward through the model (forward pass); backprop goes backwards from the loss (backward pass)
- Backprop finds the gradients; the optimizer (gradient descent, e.g. `torch.optim.SGD`) takes the step
- nn.Module gives free features: `parameters()`, `state_dict()`, `train()` / `eval()`, `.to(device)`

**Watch out**

- A model without `forward()` fails with `NotImplementedError` when used

---

## Topic 41 - Looking Inside the Model

```python
list(model_0.parameters())      # every learnable number, in order
model_0.state_dict()            # each number with its name
model_0.state_dict()["bias"]    # look up one value by its name
```

| Code                       | What it gives                    | Used for                      |
|----------------------------|----------------------------------|-------------------------------|
| `list(model.parameters())` | Every learnable number, in order | The optimizer (Topic 44)      |
| `model.state_dict()`       | Each number with its name        | Checking and saving the model |

**Remember**

- `state_dict()` is a dictionary (name -> value); the names come from the class (`self.weight` -> 'weight')
- `model.bias` gives the learnable parameter itself; `state_dict()["bias"]` gives just its value
- `torch.manual_seed(n)` makes the starting numbers repeatable; different seeds give different starts

---

## Topic 42 - Making Predictions

```python
with torch.inference_mode():           # checking only: no gradient tracking
    y_preds = model_0(test_data)       # the model answers the test inputs
plot_predictions(predictions=y_preds)  # draw the answers next to the correct ones
```

| Input (x) | Prediction (0.3367 x X + 0.1288) | Correct (0.7 x X + 0.3) |
|-----------|----------------------------------|-------------------------|
| 0.80      | 0.398                            | 0.860                   |
| 0.90      | 0.432                            | 0.930                   |
| 0.98      | 0.459                            | 0.986                   |

**Remember**

- `model(x)` runs `forward()` on x and returns the predictions
- Wrap predictions in `torch.inference_mode()`; it's faster and the results can be plotted
- `torch.no_grad()` is an older version of the same idea
- An untrained model's predictions are far from the correct answers

**Watch out**

- Without inference mode, predictions show `grad_fn=...` and plotting fails
- Make sure the course data (0.7, 0.3, step 0.02) is loaded: `len(X)` should be 50
- "Run All" runs cells top to bottom, so the last definition of a variable wins

---

## Topic 43 - Training Intuition

Training moves the weight and bias from their random start (0.3367, 0.1288) towards the values that fit the data (0.7, 0.3).

Like learning to throw darts:

1. Throw (predict)
2. See how far the dart landed from the bullseye (loss)
3. A coach says which way to adjust (backprop / gradients)
4. Adjust a little (optimizer)
5. Throw again, many times (the loop)

| Training needs | What it does                                       | Topic  |
|----------------|----------------------------------------------------|--------|
| Loss function  | Measures how wrong the predictions are             | 44     |
| Optimizer      | Changes the weight and bias to reduce the loss     | 44     |
| Training loop  | Repeats predict, loss, backprop, update many times | 45, 48 |
| Testing loop   | Checks the model on the test data                  | 49     |

**Remember**

- Loss function = cost function = criterion (three names for the same thing)
- Training uses only the training data; the test data is kept aside for checking

---

## Topic 44 - Loss Function and Optimizer

### Loss function

Mean absolute error (MAE): the average distance between the predictions and the correct answers.

| Prediction | Correct | Absolute error |
|------------|---------|----------------|
| 2          | 3       | 1              |
| 5          | 5       | 0              |
| 9          | 6       | 3              |

MAE = (1 + 0 + 3) / 3 = 1.33

```python
loss_fn = nn.L1Loss()                 # mean absolute error (MAE)
loss = loss_fn(y_preds, test_label)   # predictions first, correct answers second
```

### Optimizer

```python
optimizer = torch.optim.SGD(params=model_0.parameters(),  # which numbers to update
                            lr=0.01)                      # learning rate: step size
```

SGD (stochastic gradient descent) uses the rule: new = old - lr x gradient.

|                | Who sets it                  | Example                         |
|----------------|------------------------------|---------------------------------|
| Parameter      | The model learns it          | weight, bias                    |
| Hyperparameter | We choose it before training | learning rate, number of epochs |

**Remember**

- Loss function = cost function = criterion; smaller is better
- Absolute values stop positive and negative errors from cancelling out
- `nn.MSELoss()` (mean squared error) is another common loss
- Creating the optimizer changes nothing yet; `optimizer.step()` does the update

**Watch out**

- Loss functions need tensors (not Python lists) holding decimals (float)
- A learning rate that is too big overshoots; too small learns very slowly

---

## Topic 45 - The Training Loop

```python
torch.manual_seed(42)                                              # repeatable starting numbers
model_0 = LinearRegressionModel()                                  # fresh model
loss_fn = nn.L1Loss()                                              # loss function
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)  # optimizer

epochs = 100                                                       # passes through the training data

for epoch in range(epochs):                                        # repeat once per epoch
    model_0.train()                                                # 1. training mode
    y_pred = model_0(train_data)                                   # 2. forward pass
    loss = loss_fn(y_pred, train_label)                            # 3. loss
    optimizer.zero_grad()                                          # 4. clear old gradients
    loss.backward()                                                # 5. backprop
    optimizer.step()                                               # 6. update weight and bias
```

| Step | Code                                  | Meaning                                                |
|------|---------------------------------------|--------------------------------------------------------|
| 1    | `model_0.train()`                     | Switch to training mode                                |
| 2    | `y_pred = model_0(train_data)`        | Forward pass: predict with the current weight and bias |
| 3    | `loss = loss_fn(y_pred, train_label)` | Loss: how wrong the predictions are                    |
| 4    | `optimizer.zero_grad()`               | Clear old gradients (PyTorch adds new ones on top)     |
| 5    | `loss.backward()`                     | Backprop: work out the gradients                       |
| 6    | `optimizer.step()`                    | Update: new = old - lr x gradient                      |

|        | Start  | After 100 epochs | After 200 epochs | Goal |
|--------|--------|------------------|------------------|------|
| weight | 0.3367 | 0.578            | 0.695            | 0.7  |
| bias   | 0.1288 | 0.351            | 0.299            | 0.3  |

**Remember**

- Order: forward, loss, zero_grad, backward, step
- An epoch is one pass through all the training data
- The gradient points where the loss rises fastest, so the optimizer steps the opposite way
- After `loss.backward()`, gradients are stored in `model_0.weight.grad` and `model_0.bias.grad`

**Watch out**

- Recreate a fresh model before rerunning training, or it continues from where it stopped
- Training uses only the training data

---

## Topic 48 - Watching Training Epoch by Epoch

Print a progress report every 10 epochs to watch the model learn.

```python
torch.manual_seed(42)                                              # repeatable starting numbers
model_0 = LinearRegressionModel()                                  # fresh model
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)  # fresh optimizer for the fresh model

epochs = 100                                                       # passes through the training data

for epoch in range(epochs):                                        # repeat once per epoch
    model_0.train()                                                # 1. training mode
    y_pred = model_0(train_data)                                   # 2. forward pass
    loss = loss_fn(y_pred, train_label)                            # 3. loss
    optimizer.zero_grad()                                          # 4. clear old gradients
    loss.backward()                                                # 5. backprop
    optimizer.step()                                               # 6. update weight and bias

    if epoch % 10 == 0:                                            # every 10th epoch (0, 10, 20 ...)
        print(f"Epoch: {epoch} | Loss: {loss:.4f} | weight: {model_0.weight.item():.4f} | bias: {model_0.bias.item():.4f}")
```

| Epoch | Loss   | weight | bias   |
|-------|--------|--------|--------|
| 0     | 0.3129 | 0.3406 | 0.1388 |
| 50    | 0.0417 | 0.4938 | 0.3843 |
| 90    | 0.0279 | 0.5629 | 0.3573 |

**Remember**

- `if epoch % 10 == 0:` runs only on every 10th epoch (`%` gives the remainder)
- `{value:.4f}` in an f-string shows 4 decimal places
- `.item()` turns a one-number tensor into a plain number for printing
- A healthy run: the loss goes down and the parameters move towards the true values

**Watch out**

- A fresh model needs a fresh optimizer (the optimizer is linked to one model's parameters)

---

## Topic 49 - The Testing Loop

After each training step, check the model on the test data (data it never learns from).

```python
torch.manual_seed(42)                                              # repeatable starting numbers
model_0 = LinearRegressionModel()                                  # fresh model
loss_fn = nn.L1Loss()                                              # loss function
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)  # fresh optimizer

epochs = 100                                                       # passes through the training data
epoch_count, train_loss_values, test_loss_values = [], [], []     # empty lists to track progress

for epoch in range(epochs):
    ### Training
    model_0.train()                                                # training mode
    y_pred = model_0(train_data)                                   # forward pass on training data
    loss = loss_fn(y_pred, train_label)                            # training loss
    optimizer.zero_grad()                                          # clear old gradients
    loss.backward()                                                # backprop
    optimizer.step()                                               # update weight and bias

    ### Testing
    model_0.eval()                                                 # evaluation (testing) mode
    with torch.inference_mode():                                   # no gradient tracking
        test_pred = model_0(test_data)                             # forward pass on test data
        test_loss = loss_fn(test_pred, test_label)                 # test loss

    if epoch % 10 == 0:                                            # every 10th epoch
        epoch_count.append(epoch)                                  # save the epoch number
        train_loss_values.append(loss.item())                     # save the training loss as a plain number
        test_loss_values.append(test_loss.item())                 # save the test loss as a plain number
        print(f"Epoch: {epoch} | Train loss: {loss:.4f} | Test loss: {test_loss:.4f}")

plt.plot(epoch_count, train_loss_values, label="Train loss")      # training loss curve
plt.plot(epoch_count, test_loss_values, label="Test loss")        # test loss curve
plt.xlabel("Epochs")                                               # label the x-axis
plt.ylabel("Loss")                                                 # label the y-axis
plt.legend()                                                       # show which line is which
plt.show()                                                         # display the chart
```

| Epoch | Train loss | Test loss |
|-------|------------|-----------|
| 0     | 0.3129     | 0.4811    |
| 50    | 0.0417     | 0.0992    |
| 90    | 0.0279     | 0.0647    |

|                   | Training step              | Testing step                   |
|-------------------|----------------------------|--------------------------------|
| Mode              | `model_0.train()`          | `model_0.eval()`               |
| Data              | `train_data` (40 examples) | `test_data` (10 examples)      |
| Gradient tracking | On                         | Off (`torch.inference_mode()`) |
| Backprop + update | Yes (`backward`, `step`)   | No, only measuring             |

**Remember**

- The test step uses test data because it must check the model on data it has never seen
- If both train and test loss go down, the model is generalizing
- `plt.subplot(rows, columns, position)` draws several charts side by side

**Watch out**

- Never call `loss.backward()` or `optimizer.step()` in the test step
- Train loss falling but test loss rising = overfitting (memorising instead of learning)
- Use `.item()` before saving losses for plotting (a loss with gradient tracking can't be plotted)

---

## Topic 51 - Saving and Loading a Model

Saving keeps the learned weight and bias, so the model doesn't need training again (like a saved game).

### Saving

```python
from pathlib import Path                                  # tool for folder and file paths

MODEL_PATH = Path("models")                               # a folder called "models"
MODEL_PATH.mkdir(parents=True, exist_ok=True)             # create it (no error if it already exists)
MODEL_SAVE_PATH = MODEL_PATH / "01_pytorch_workflow_model_0.pth"  # folder + file name

torch.save(obj=model_0.state_dict(), f=MODEL_SAVE_PATH)   # save the learned numbers to the file
```

### Loading

```python
loaded_model_0 = LinearRegressionModel()                       # a new model: random numbers
loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))  # put the saved numbers into it

loaded_model_0.eval()                                          # testing mode
with torch.inference_mode():                                   # no gradient tracking
    loaded_preds = loaded_model_0(test_data)                   # predictions from the loaded model
```

| Code                         | What it does                                  |
|------------------------------|-----------------------------------------------|
| `torch.save(obj, f)`         | Saves `obj` into the file `f`                 |
| `torch.load(f)`              | Reads the saved state_dict back from the file |
| `model.load_state_dict(...)` | Puts the saved numbers into a model, by name  |

**Remember**

- Save only the `state_dict()` (the learned numbers), not the whole model
- Only the final learned numbers are saved, not the training process or the true values (0.7, 0.3)
- The loaded model gives exactly the same predictions as the original
- `.pth` files are binary (not human-readable); use `torch.load` to read them

**Watch out**

- Save and load with the same class: different parameter names cause "Missing key(s)" errors
- Only load `.pth` files you made yourself or from a trusted source

---

## Topic 54 - Putting It All Together

The full workflow in one run, using `nn.Linear` and device-agnostic code.

### nn.Linear

A ready-made layer: it creates the weight and bias and calculates `x @ weight.T + bias`.

```python
class LinearRegressionModelV2(nn.Module):                         # model built on nn.Module
    def __init__(self):
        super().__init__()                                        # run nn.Module's setup first
        self.linear_layer = nn.Linear(in_features=1, out_features=1)  # 1 number in, 1 number out

    def forward(self, x):
        return self.linear_layer(x)                               # the layer does weight x X + bias
```

| Setting        | Meaning                             |
|----------------|-------------------------------------|
| `in_features`  | Numbers going in for each example   |
| `out_features` | Numbers coming out for each example |

### Device-agnostic training

```python
device = "cuda" if torch.cuda.is_available() else "cpu"  # GPU if available, otherwise CPU
model_1.to(device)                                       # move the model
train_data = train_data.to(device)                       # move the data to the same device
plot_predictions(predictions=y_preds.cpu())              # back to the CPU before plotting
```

**Remember**

- `nn.Linear(1, 1)` = one weight + one bias = the same model as the hand-written version
- Weight shape is [out_features, in_features]; `nn.Linear(3, 2)` has 6 weights and 2 biases
- With 1000 epochs, the model learns weight ~0.7 and bias ~0.3
- The rest of Topic 54 is the same workflow: data, model, train/test loop, predictions, save/load

**Watch out**

- The model and the data must be on the same device
- Use `.cpu()` before plotting or converting to NumPy
- After loading a saved model, move it to the device too

---