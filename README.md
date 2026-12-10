# dnn

Code to demonstrate deep neural network functionality.

This project builds two neural networks **from scratch** in TypeScript. It does not use a machine learning library: every multiplication, activation function, error signal and weight update is written out in plain code that you can read, step through and change.

| Network | Task | Size | Why it is here |
|---|---|---|---|
| **XOR network** | Learn the exclusive-or function | 2 inputs → 2 hidden → 2 outputs (12 parameters) | Small enough to follow every number by hand |
| **Digits network** | Recognise handwritten digits 0–9 from 8×8 images | 64 inputs → 64 hidden → 32 hidden → 10 outputs (6,570 parameters) | A real classification problem, with training, validation and test data |

Both networks are built from the same parts (`HiddenLayer`, `OutputLayer`, `AdamW`, `Loss`), so once you understand the XOR network you can follow the digits network too.

## Contents

1. [Quick start](#1-quick-start)
2. [Running each network](#2-running-each-network)
3. [How a neural network works](#3-how-a-neural-network-works)
4. [The XOR network in detail](#4-the-xor-network-in-detail)
5. [The digits network in detail](#5-the-digits-network-in-detail)
6. [Hyperparameters](#6-hyperparameters)
7. [Debug output](#7-debug-output)
8. [Guide to the code](#8-guide-to-the-code)
9. [Things to try](#9-things-to-try)
10. [Troubleshooting](#10-troubleshooting)
11. [Further reading](#11-further-reading)

---

## 1. Quick start

### What you need

- **Node.js 22** (and npm, which comes with it): <https://nodejs.org/>
- **TypeScript**, installed globally. TypeScript is deliberately *not* listed as a project dependency, so install it once with:

  ```
  npm install -g typescript
  ```

  Check it works with `tsc --version`.

### Get the code and install

```
git clone https://github.com/davidgamez-ai/dnn.git
cd dnn
npm install
```

`npm install` fetches the one runtime library (`pngjs`, which reads the digit images) and the type definitions.

### Build and run

```
npm run build
npm start
```

- `npm run build` compiles the TypeScript in `src/` into JavaScript in `dist/`.
- `npm start` runs `dist/index.js`, which trains and tests **both** networks, the XOR network first. This takes about 20 seconds.
- `npm run watch` recompiles automatically every time you save a `.ts` file. It is useful while you are experimenting: leave it running in one terminal and use `npm start` in another.

> **Remember to rebuild.** `npm start` runs the compiled JavaScript, not your `.ts` files. If a change seems to have no effect, you probably forgot `npm run build`.

---

## 2. Running each network

The program starts in [src/index.ts](src/index.ts):

```ts
const hyperparameters: Hyperparameters = XORTester.defaultHyperparameters();
const xorTester = new XORTester(hyperparameters);
xorTester.run();

const mnistHyperparameters: Hyperparameters = MNISTTester.defaultHyperparameters();
const mnistTester = new MNISTTester(mnistHyperparameters);
mnistTester.run();
```

To run **only one network**, comment out the other network's three lines (put `//` at the start of each), then run `npm run build` and `npm start` again.

### Running the XOR network

`XORTester.run()` does three things:

1. **Before training:** prints the network's answer for all four inputs, and its random starting weights.
2. **Training:** trains for 2,000 epochs and prints the average loss every 200 epochs.
3. **After training:** prints the answers and weights again.

You should see the loss fall steadily, from about 0.05 at epoch 200 to under 0.001 at epoch 2000, ending with:

```
After training:
┌────────────┬────────────────┬─────────┬─────────┬───────────┬────────┐
│ (index)    │ hidden         │ P(0)    │ P(1)    │ predicted │ answer │
├────────────┼────────────────┼─────────┼─────────┼───────────┼────────┤
│ input 0, 0 │ '0.000, 0.000' │ '0.999' │ '0.001' │ 0         │ 0      │
│ input 0, 1 │ '0.000, 2.269' │ '0.001' │ '0.999' │ 1         │ 1      │
│ input 1, 0 │ '2.361, 0.000' │ '0.001' │ '0.999' │ 1         │ 1      │
│ input 1, 1 │ '0.000, 0.000' │ '0.999' │ '0.001' │ 0         │ 0      │
└────────────┴────────────────┴─────────┴─────────┴───────────┴────────┘
Correct: 4/4
```

How to read the columns:

- **hidden:** what the two hidden neurons output for this input.
- **P(0), P(1):** the network's probability that the answer is 0 or 1. They always add up to 1.
- **predicted:** the answer with the higher probability.
- **answer:** the correct answer.

**To watch a single training step in detail**, add `xorTester.demo();` to `index.ts` *before* `xorTester.run();`. With the debug switches on (they are on by default; see [section 7](#7-debug-output)), it prints every activation, error signal and gradient for one forward and backward pass. These are the numbers worked through in [section 4](#4-the-xor-network-in-detail).

### Running the digits network

`MNISTTester.run()`:

1. **Loads the data:** finds the 1,797 images in `data/images/` and splits them into training (1,258), validation (270) and test (269) sets.
2. **Trains:** runs 20 epochs, printing the average training loss and the validation loss after each one.
3. **Tests:** runs every test image through the trained network and prints a **confusion matrix**, the overall **accuracy** (about 97%), and a **contingency table** with **precision** and **recall** for each digit.

The program must be run from the project folder (the one that contains `data/`), because it looks for the images at the relative path `data/images`.

Example output (shortened):

```
Training images: 1258
Validation images: 270
Test images: 269
Epoch 1/20: average loss 2.1379
Epoch 1/20: validation loss 1.8417
...
Epoch 20/20: average loss 0.0712
Epoch 20/20: validation loss 0.1250
Confusion matrix (rows: actual digit, columns: predicted digit)
...
Test accuracy: 260/269 = 96.7%
```

You will get exactly the same numbers every time, because all the randomness comes from a seeded generator (see `randomSeed` in [section 6](#6-hyperparameters)).

---

## 3. How a neural network works

This section explains the ideas the code implements. Each idea names the file where you can see it in code.

### 3.1 The neuron

A neuron takes some inputs, multiplies each one by a **weight**, adds them up, adds a **bias**, and passes the result through an **activation function**:

```
sum    = weight[0] × input[0] + weight[1] × input[1] + ... + bias
output = activation(sum)
```

The weights and biases are the network's **parameters**. Training means finding values for them that make the network give the right answers. Everything else about the network (how many layers, how many neurons, the learning rate) is chosen by you and is called a **hyperparameter**.

### 3.2 Layers

Neurons are arranged in **layers**. In a **fully connected** layer, every neuron receives every output of the layer before it. The output of one layer becomes the input of the next:

```
inputs → hidden layer → hidden layer → ... → output layer → probabilities
```

Layers between the input and the output are called **hidden layers**, because you never see their values directly in the data. A network with more than one hidden layer is called **deep**.

Each layer stores its weights as a matrix with one row per neuron and one column per input, so `weights[n][i]` is the weight neuron `n` gives to input `i`. See [src/HiddenLayer.ts](src/HiddenLayer.ts) and [src/OutputLayer.ts](src/OutputLayer.ts).

### 3.3 Activation functions

Without an activation function, a stack of layers would just compute one big weighted sum, and adding layers would make the network no more powerful. The activation function adds the **non-linearity** that lets a network learn curved and complicated boundaries.

| Function | Formula | Used in | Notes |
|---|---|---|---|
| **ReLU** | `max(0, x)` | Hidden layers (default) | Fast and works well in deep networks. Its slope is 1 for positive inputs and 0 for negative ones. |
| **Sigmoid** | `1 / (1 + e^-x)` | Hidden layers (optional) | Squashes values into 0–1. Its slope is never exactly 0. |
| **Softmax** | `e^logit[n] / sum of e^logit` | Output layer | Turns the output layer's raw values (**logits**) into probabilities that are all positive and add up to 1. |

### 3.4 The forward pass

Feeding an input through the network, layer by layer, to get an output is called the **forward pass** (in this code, `update()`). For classification, the output layer has **one neuron per class** (2 for XOR, 10 for digits), and softmax turns their logits into probabilities. The network's prediction is the class with the highest probability.

### 3.5 Measuring error: the loss function

To learn, the network needs a number that says how wrong it was. This is the **loss**. Both networks use **cross-entropy loss**:

```
loss = -log(probability the network gave to the correct class)
```

- If the network is certain and right (probability 1), the loss is 0.
- If it guesses evenly between *k* classes, the loss is `-log(1/k)`: about 0.69 for XOR (2 classes) and about 2.30 for digits (10 classes). This is a useful check: an untrained network should start near these values.
- As the correct class's probability approaches 0, the loss grows without limit.

The correct answer is written as a **one-hot vector**: 1 for the correct class and 0 for every other class. For example, the digit 3 is `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`. See [src/Loss.ts](src/Loss.ts).

### 3.6 Backpropagation: who is to blame?

Training needs to know, for every weight, *which direction to change it to reduce the loss*. Backpropagation works this out by passing **error signals** backwards from the output layer to the first hidden layer.

**Step 1: output layer errors.** With softmax and cross-entropy together, the error of each output neuron is simply:

```
error[n] = probability[n] - target[n]
```

The correct class gets a negative error (its probability should go up). Every other class gets a positive error (its probability should go down).

**Step 2: pass the errors back.** Each neuron in the previous layer fed every neuron in this layer, through a weight. Its share of the blame is the sum of those neurons' errors, each multiplied by the weight that connects them:

```
errorForPreviousLayer[i] = sum over n of ( weight[n][i] × error[n] )
```

**Step 3: multiply by the activation's slope.** A hidden neuron's error is the error passed back to it, multiplied by the slope of its activation function at the value it had:

```
error[n] = errorFromNextLayer[n] × slope[n]
```

For ReLU the slope is 1 if the neuron was active (output above 0) and 0 if it was not. A neuron that output 0 had no effect on the result, so it gets no blame. For sigmoid the slope is `output × (1 - output)`.

Steps 2 and 3 repeat for each hidden layer, working backwards. This is the **chain rule** from calculus, applied one layer at a time. See `backpropagate()` in [src/XORNetwork.ts](src/XORNetwork.ts) and [src/MNISTNetwork.ts](src/MNISTNetwork.ts).

### 3.7 Gradients

Once every neuron has an error, the **gradient** of each parameter (how much the loss changes when that parameter changes) is:

```
weight gradient[n][i] = error[n] × input[i]
bias gradient[n]      = error[n]
```

So a weight's gradient is large when its neuron's error is large *and* the input it multiplies is large. If that input was 0, the weight had no effect, and its gradient is 0. See `calculateGradients()` in the layer classes.

### 3.8 Updating the weights: the optimizer

Plain **gradient descent** moves every parameter a small step *against* its gradient (downhill on the loss):

```
parameter = parameter - learningRate × gradient
```

This project uses the **AdamW** optimizer, which improves on that in three ways:

1. **Momentum:** it follows a running average of recent gradients, which smooths out noise.
2. **A step size for each parameter:** it divides by a running average of the squared gradients, so each parameter moves by roughly `learningRate`, however large or small its gradients are.
3. **Weight decay:** it shrinks every weight slightly towards 0 on each step, which discourages very large weights and helps against overfitting.

The full formulas are in the comments of [src/AdamW.ts](src/AdamW.ts).

### 3.9 Batches and epochs

- A **batch** is a group of training examples. The gradients are averaged over the batch, and the weights are updated **once per batch**. Averaging gives a less noisy estimate of the direction to move in than a single example would.
- An **epoch** is one complete pass through all the training data.

The digits network uses batches of 32 images (**mini-batch** gradient descent). The XOR network has only four examples, so it uses all four as one batch (**full-batch** gradient descent), and for XOR an epoch and a batch are the same thing.

### 3.10 Training, validation and test data

A network can learn to *memorise* its training data without learning anything that works on new data. This is called **overfitting**. To detect it, the digits are split three ways:

| Set | Share | Used for |
|---|---|---|
| **Training** | 70% | The network learns from these images. |
| **Validation** | 15% | Checked after each epoch to monitor progress. The network never learns from them. |
| **Test** | 15% | Used once, at the very end, to measure final performance on unseen images. |

If the **training loss keeps falling while the validation loss starts to rise**, the network has started to overfit.

### 3.11 Weight initialization

Weights must start with **random** values. If every weight started equal (for example all 0), every neuron in a layer would compute the same thing, receive the same error and learn the same thing, so a layer of many neurons would behave like a single neuron.

The size of the random values matters too. If it is too large or too small, the signal grows or fades as it passes through the layers:

- **He initialization** (ReLU layers): standard deviation `sqrt(2 / inputs)`.
- **Xavier/Glorot initialization** (sigmoid and softmax layers): standard deviation `sqrt(2 / (inputs + neurons))`.

Biases start at 0. See `build()` in the layer classes.

---

## 4. The XOR network in detail

### The problem

XOR (exclusive or) outputs 1 when exactly one of its two inputs is 1:

| Input A | Input B | A XOR B |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

If you plot the four inputs as points on a square, no single straight line separates the 1s from the 0s. A network with no hidden layer can only draw one straight line, so **XOR cannot be learned without a hidden layer**. This is the classic demonstration of why hidden layers matter.

### The network

```
input A ─┬─► hidden 0 (ReLU) ─┬─► output 0 (softmax) = P(answer is 0)
         ╳                    ╳
input B ─┴─► hidden 1 (ReLU) ─┴─► output 1 (softmax) = P(answer is 1)
```

There are 2 inputs, 2 hidden ReLU neurons and 2 softmax outputs. Counting 4 weights and 2 biases per layer, that is 12 parameters in total. The four examples are the complete training set, and the network is judged on the same four examples, since there are no other possible inputs.

The starting weights for `randomSeed` 9:

![XOR network starting weights](diagrams/xor-network-start.svg)

### Worked example: one training step for input [1, 1]

These numbers come from the untrained network with `randomSeed` 9. You can reproduce them with `xorTester.demo()` (see [section 2](#running-the-xor-network)).

**Forward pass.** The starting weights are:

| | from input A | from input B | bias |
|---|---|---|---|
| hidden 0 | 0.395 | 0.241 | 0 |
| hidden 1 | -0.601 | 0.683 | 0 |
| output 0 | -0.252 (from hidden 0) | -0.934 (from hidden 1) | 0 |
| output 1 | 0.534 (from hidden 0) | -0.072 (from hidden 1) | 0 |

```
hidden 0 = ReLU(0.395 × 1 + 0.241 × 1)  = ReLU(0.636)  = 0.636
hidden 1 = ReLU(-0.601 × 1 + 0.683 × 1) = ReLU(0.082)  = 0.082

logit 0  = -0.252 × 0.636 + -0.934 × 0.082 = -0.237
logit 1  =  0.534 × 0.636 + -0.072 × 0.082 =  0.334

softmax  → P(0) = 0.361, P(1) = 0.639
```

The correct answer for [1, 1] is 0, but the network thinks 1 is more likely (0.639). It is wrong.

**Backpropagation.** The target is `[1, 0]` (answer 0).

```
output errors      = probability - target = [0.361 - 1, 0.639 - 0] = [-0.639, 0.639]

passed to hidden 0 = -0.252 × -0.639 + 0.534 × 0.639  = 0.502
passed to hidden 1 = -0.934 × -0.639 + -0.072 × 0.639 = 0.551

hidden errors      = passed-back error × ReLU slope
                   = [0.502 × 1, 0.551 × 1] = [0.502, 0.551]
                     (both hidden neurons were active, so both slopes are 1)
```

![XOR backpropagation of errors for input 1, 1](diagrams/xor-backprop-errors-1-1.svg)

**Gradients.** Each gradient is the error of the receiving neuron × the value it received:

```
output weight gradients:  output 0: [-0.639 × 0.636, -0.639 × 0.082] = [-0.406, -0.052]
                          output 1: [ 0.639 × 0.636,  0.639 × 0.082] = [ 0.406,  0.052]
output bias gradients:    [-0.639, 0.639]

hidden weight gradients:  hidden 0: [0.502 × 1, 0.502 × 1] = [0.502, 0.502]
                          hidden 1: [0.551 × 1, 0.551 × 1] = [0.551, 0.551]
hidden bias gradients:    [0.502, 0.551]
```

![XOR gradient calculation for input 1, 1](diagrams/xor-gradients-1-1.svg)

Gradient descent moves each parameter *against* its gradient. Here that means:

- **Output layer:** output 0's weights go **up** (they have negative gradients), so P(0) rises; output 1's weights go **down**, so P(1) falls.
- **Hidden layer:** all four weights go **down** (positive gradients). This makes both hidden neurons less active for [1, 1], which is what the network will eventually need.

In real training these gradients are first averaged with those from the other three examples, and only then does AdamW update the weights.

### A contrasting example: input [0, 0]

![XOR backpropagation of errors for input 0, 0](diagrams/xor-backprop-errors.svg)

With both inputs 0, both hidden neurons compute ReLU(0) = 0. All the logits are then equal to the biases (0), so the network outputs P(0) = P(1) = 0.5. Before training it "predicts" 0 for [0, 0] only because ties go to 0, which is why the untrained network scores 3/4 by luck.

When the errors are passed back, both hidden neurons have a ReLU slope of 0 (they output 0), so **their errors are 0**. Every hidden weight gradient is 0 too, because the inputs are 0. For this example, only the output biases learn anything.

### What the trained network learns

After training (`randomSeed` 9), the hidden weights are approximately:

```
hidden 0 = ReLU( 2.36 × A - 2.36 × B)   → active only for A=1, B=0   ("A but not B")
hidden 1 = ReLU(-2.27 × A + 2.27 × B)   → active only for A=0, B=1   ("B but not A")
```

The output layer has learned a large bias towards answer 0 (+3.43) that is overturned whenever *either* hidden neuron is active. "A but not B" OR "B but not A" is exactly XOR. The hidden layer has **re-mapped the inputs** into a space where a straight line *can* separate the classes. This is what hidden layers do in every neural network.

### Dead ReLUs: why the random seed matters here

With only two hidden neurons, the starting weights matter a great deal. If a ReLU neuron starts with both weights negative, it outputs 0 for every input. Its slope is then always 0, it never receives any error, and it can never learn. This is called a **dead ReLU**. Many random starts leave one neuron dead, and the network then gets stuck below 4/4.

`randomSeed` 9 is a start that works. To see the problem, try other seeds. To see the cure, change `"relu"` to `"sigmoid"` in the `XORNetwork` constructor ([src/XORNetwork.ts](src/XORNetwork.ts)). A sigmoid's slope is never exactly 0, so neurons cannot die, and most seeds then succeed. Large networks rarely suffer this badly, because they have many neurons to spare.

---

## 5. The digits network in detail

### The data

The `data/` folder holds the **scikit-learn digits dataset**: 1,797 handwritten digits, each an **8×8 grayscale image** (from the UCI optical recognition of handwritten digits dataset). It is often used as a "mini MNIST". The real MNIST dataset has 70,000 images at 28×28. The `MNIST` prefix on the class names refers to this kind of task, but the data here is the smaller 8×8 set.

- `data/images/<digit>/<index>.png`: the images, sorted into folders by digit. The folder name *is* the label.
- `data/labels.csv`: a list of every image with its label.
- `data/digits.csv.gz`: the original source file, from which the PNGs were generated.

Open a few of the PNGs (zoom in a lot: they are only 8 pixels wide) to see what the network is working with.

### Preparing the input

[src/MNISTImageLoader.ts](src/MNISTImageLoader.ts) does two things:

1. **Loads and normalizes** each PNG into an 8×8 grid of numbers from 0 (black) to 1 (white). Scaling inputs to a small range like 0–1 is called **normalization**. It keeps the weighted sums in a sensible range, which the weight initialization assumes.
2. **Flattens** the 8×8 grid into a list of 64 numbers (row 0, then row 1, and so on), because a fully connected layer takes a flat list of inputs.

Flattening throws away the information about which pixels are next to each other. The network has to learn those relationships from the data. (Convolutional neural networks are designed to keep this information; this project does not cover them.)

### The network

```
64 pixels → hidden layer 1 (64 ReLU neurons) → hidden layer 2 (32 ReLU neurons) → output layer (10 softmax neurons) → P(0) ... P(9)
```

| Layer | Weights | Biases | Parameters |
|---|---|---|---|
| Hidden 1 | 64 × 64 | 64 | 4,160 |
| Hidden 2 | 32 × 64 | 32 | 2,080 |
| Output | 10 × 32 | 10 | 330 |
| **Total** | | | **6,570** |

The layer sizes are set in the `MNISTNetwork` constructor ([src/MNISTNetwork.ts](src/MNISTNetwork.ts)). To change the architecture, edit the constructor.

### Training

[src/MNISTTrainer.ts](src/MNISTTrainer.ts) runs this loop:

```
shuffle all images, then split into training / validation / test

for each epoch:
    shuffle the training images
    for each image:
        1. load, flatten and feed forward     → 10 probabilities
        2. cross-entropy loss against the label
        3. backpropagate                       → every neuron's error
        4. calculate gradients, averaged over the batch
        if the batch is full (32 images) or this is the last image:
            5. AdamW updates every weight and bias
    print average training loss
    print validation loss (forward pass only: no learning)
```

Two kinds of shuffling are going on:

- **Before splitting:** the images are stored on disk grouped by digit. Without shuffling, the test set would contain only 8s and 9s.
- **Every epoch:** each batch then contains a different mix of images, so the network does not learn anything from the order.

### Reading the results

**The losses.** The training loss starts near 2.30 (an even guess across 10 digits) and falls to about 0.07. The validation loss falls to about 0.13. Validation loss is usually a little higher than training loss, because the network has never seen those images. Watch for it levelling off or rising while training loss keeps falling: that is overfitting.

**The confusion matrix.** Each row is the *actual* digit, and each column the *predicted* digit. Correct predictions are on the diagonal. Anything off the diagonal shows which digits the network confuses with which (for example, a 3 predicted as an 8).

**The contingency tables.** For each digit, the test images are divided by two questions: "is it this digit?" and "did the network say it was this digit?"

|  | predicted 3 | predicted not 3 |
|---|---|---|
| **actual 3** | true positive | false negative |
| **actual not 3** | false positive | true negative |

From these come:

- **Precision** = TP / (TP + FP): "when the network says 3, how often is it really a 3?"
- **Recall** = TP / (TP + FN): "of all the real 3s, how many did the network find?"

Accuracy alone can hide problems: a network could have high overall accuracy while being poor at one particular digit. Precision and recall for each class show that.

---

## 6. Hyperparameters

All the settings live in one class, [src/Hyperparameters.ts](src/Hyperparameters.ts). Each network's tester supplies its own defaults through `defaultHyperparameters()`:

| Hyperparameter | Meaning | Default | XOR uses | Digits uses |
|---|---|---|---|---|
| `learningRate` | Size of each weight update | 0.001 | **0.01** | 0.001 |
| `epochs` | Number of passes through the training data | 50 | **2000** | **20** |
| `batchSize` | Examples per weight update | 32 | (ignored: always 4) | 32 |
| `dataSplit` | Train / validation / test fractions | 0.7 / 0.15 / 0.15 | (ignored) | 0.7 / 0.15 / 0.15 |
| `randomSeed` | Seed for starting weights and shuffling | 42 | **9** | 42 |
| `beta1` | AdamW momentum | 0.9 | 0.9 | 0.9 |
| `beta2` | AdamW squared-gradient averaging | 0.999 | 0.999 | 0.999 |
| `epsilon` | AdamW guard against division by 0 | 1e-8 | 1e-8 | 1e-8 |
| `weightDecay` | AdamW pull of weights towards 0 | 0.01 | 0.01 | 0.01 |

To change them, edit [src/index.ts](src/index.ts). For example:

```ts
const hyperparameters = XORTester.defaultHyperparameters();
hyperparameters.randomSeed = 3;
hyperparameters.learningRate = 0.05;
```

or create them from scratch:

```ts
const mnistHyperparameters = new Hyperparameters({ epochs: 10, batchSize: 64 });
```

Any value you leave out takes the default. Invalid values (for example a negative learning rate) throw an error that explains what is wrong.

**Why a random seed?** A neural network uses random numbers for its starting weights and for shuffling. `Math.random()` cannot be seeded, so this project uses its own generator ([src/Random.ts](src/Random.ts)). The same seed always gives the same run, which makes experiments repeatable: if you change one hyperparameter and keep the seed, any difference in the results comes from your change, not from luck.

---

## 7. Debug output

[src/Debug.ts](src/Debug.ts) holds switches that print what is happening inside the networks. Set one to `true` or `false`, rebuild, and run.

| Switch | Default | Prints |
|---|---|---|
| `XOR_WEIGHTS` | `true` | The XOR network's starting weights and biases when it is built |
| `XOR_UPDATE` | `true` | Every XOR forward pass: inputs, hidden activations, logits, probabilities |
| `XOR_ERROR_SIGNAL` | `true` | Every XOR backpropagation: target, output errors, errors passed back, hidden errors |
| `XOR_GRADIENTS` | `true` | Every XOR gradient calculation: weight and bias gradients for both layers |
| `IMAGE_LOAD` | `false` | Each digit image's pixel values as a table (a lot of output) |
| `OUTPUT_LOGITS` | `false` | The output layer's logits on every forward pass (a lot of output) |
| `OUTPUT_ERROR_SIGNAL` | `false` | The digits network's output errors for every training image (a lot of output) |
| `BATCH_LOSS` | `false` | The digits network's loss after every batch |

`XORTester.run()` switches off `XOR_UPDATE`, `XOR_ERROR_SIGNAL` and `XOR_GRADIENTS` while it trains, because 2,000 epochs would print tens of thousands of lines. Use `xorTester.demo()` to see them for a single step.

---

## 8. Guide to the code

All source code is in [src/](src/). Files used only by one network have an `XOR` or `MNIST` prefix; the rest are shared.

| File | What it does |
|---|---|
| [index.ts](src/index.ts) | Program entry point: chooses which networks to run, with which hyperparameters |
| **Shared building blocks** | |
| [HiddenLayer.ts](src/HiddenLayer.ts) | A fully connected layer with ReLU or sigmoid activation: forward pass, errors, gradients, weight updates |
| [OutputLayer.ts](src/OutputLayer.ts) | The final, fully connected layer with softmax activation |
| [Loss.ts](src/Loss.ts) | Cross-entropy loss and one-hot vectors |
| [AdamW.ts](src/AdamW.ts) | The AdamW optimizer |
| [Hyperparameters.ts](src/Hyperparameters.ts) | All the settings, with checks on their values |
| [Random.ts](src/Random.ts) | Seedable random numbers (uniform and normal) |
| [Debug.ts](src/Debug.ts) | Debug output switches |
| **XOR network** | |
| [XORNetwork.ts](src/XORNetwork.ts) | The 2-2-2 network: forward pass, backpropagation, gradients, printing results |
| [XORTrainer.ts](src/XORTrainer.ts) | The full-batch training loop |
| [XORTester.ts](src/XORTester.ts) | Runs before/after training; `demo()` shows one step |
| **Digits network** | |
| [MNISTNetwork.ts](src/MNISTNetwork.ts) | The 64-64-32-10 network |
| [MNISTImageLoader.ts](src/MNISTImageLoader.ts) | Loads PNGs as normalized pixels and flattens them |
| [MNISTTrainer.ts](src/MNISTTrainer.ts) | Loads and splits the data; mini-batch training loop with validation |
| [MNISTTester.ts](src/MNISTTester.ts) | Tests the trained network; confusion matrix, precision and recall |

**A suggested reading order:**

1. `XORNetwork.ts`, to see the overall shape: `update()`, `backpropagate()`, `calculateGradients()`, `updateWeights()`.
2. `HiddenLayer.ts` and `OutputLayer.ts`, to see how each of those steps is done inside a layer.
3. `XORTrainer.ts`, to see how the steps are put together into a training loop.
4. `Loss.ts` and `AdamW.ts`.
5. `MNISTNetwork.ts` and `MNISTTrainer.ts`, the same ideas at a larger scale, with batches and validation.
6. `MNISTTester.ts`, for evaluation.

Every class and method has a comment explaining what it does and why. The comments are a large part of the teaching material, so read them along with the code.

**A note on TypeScript:** the project uses strict settings, including `noUncheckedIndexedAccess`. Under this setting, reading `array[i]` gives a value that might be `undefined`. Where the code knows the index is valid, it writes `array[i]!` (the `!` tells TypeScript "this is definitely not undefined"). You will see this a lot in the matrix code.

---

## 9. Things to try

Each experiment needs only a small change. Rebuild and run after each one, and before you run it, **predict what will happen**.

**XOR network**

1. **Change the random seed** (try 1 to 10). How many seeds reach 4/4? For the ones that fail, look at the hidden activations after training. Can you spot a dead neuron (one that outputs 0 for every input)?
2. **Switch the hidden layer to sigmoid** (`"relu"` → `"sigmoid"` in the `XORNetwork` constructor). Repeat experiment 1. What changes, and why?
3. **Change the learning rate.** Try 0.001 (the default) and 0.1. What happens to the loss with each?
4. **Remove the hidden layer's usefulness:** set `HIDDEN_SIZE` to 1. Can the network still learn XOR? Why not?
5. **Work through a step by hand.** Use `demo()` with a different input or seed, and check every number on paper using the formulas in [section 3](#3-how-a-neural-network-works).

**Digits network**

6. **Change the number of epochs.** Try 5 and 50. How does test accuracy change? With 50, does the validation loss ever start to rise (overfitting)?
7. **Change the batch size.** Try 1, 8, 128. How does it affect the speed of training and the smoothness of the loss? (Switch on `BATCH_LOSS` to see each batch.)
8. **Change the architecture** in the `MNISTNetwork` constructor. Try one hidden layer of 16 neurons, or three hidden layers. How does the number of parameters relate to accuracy? (You will need to update `backpropagate()`, `calculateGradients()` and `updateWeights()` if you add or remove layers.)
9. **Turn off weight decay** (`weightDecay: 0`). Does the gap between training and validation loss change?
10. **Study the confusion matrix.** Which digits are confused most often? Open some of those images in `data/images/` and see whether you would confuse them too.
11. **Shrink the training set** with a `dataSplit` like `{ train: 0.1, validation: 0.45, test: 0.45 }`. How does accuracy depend on the amount of training data?

**Going further**

12. Add a third activation function (for example `tanh`, whose slope is `1 - output²`) to `HiddenLayer`.
13. Replace AdamW with plain gradient descent (`parameter -= learningRate × gradient`) and compare how fast each one learns.
14. Add **early stopping**: stop training when the validation loss has not improved for a few epochs.

---

## 10. Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `'tsc' is not recognized` | TypeScript is not installed globally. Run `npm install -g typescript`. |
| `Cannot find module 'pngjs'` | Run `npm install` in the project folder. |
| `Cannot find module '.../dist/index.js'` | You have not built yet. Run `npm run build`. |
| My change has no effect | Run `npm run build` again: `npm start` runs the compiled `dist/` files. |
| `ENOENT: no such file or directory, scandir 'data/images'` | Run the program from the project folder, the one that contains `data/`. |
| A new import fails at runtime | Relative imports must end in `.js`, even in `.ts` files, e.g. `import { AdamW } from "./AdamW.js";` (this project uses ES modules). |
| XOR only reaches 2/4 or 3/4 | A dead ReLU; see [section 4](#dead-relus-why-the-random-seed-matters-here). Try another seed, or switch to sigmoid. |
| Loss becomes `NaN` or jumps around | The learning rate is too high. Make it smaller. |
| Training is very slow | Each image is loaded from disk on every epoch, which keeps the code simple at the cost of speed. Reduce `epochs` while experimenting. |

---

## 11. Further reading

- Michael Nielsen, *Neural Networks and Deep Learning*: a free online book that builds a digit classifier from scratch, very close in spirit to this project. <http://neuralnetworksanddeeplearning.com/>
- 3Blue1Brown, *Neural networks* video series: visual explanations of the forward pass, gradient descent and backpropagation. <https://www.3blue1brown.com/topics/neural-networks>
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press): the standard textbook, free online. <https://www.deeplearningbook.org/>
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (2019): the paper that introduced AdamW. <https://arxiv.org/abs/1711.05101>

---

## Licence

MIT; see [LICENSE](LICENSE).
