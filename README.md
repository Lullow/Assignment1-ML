# Neural Networks: From Scratch to GPU

Builds up an understanding of artificial neural networks step by step: from a single neuron in pure Python, via layers in NumPy, to training MLPs and transfer learning in PyTorch.

## Structure and the thinking behind it

The parts are deliberately ordered to show a progression. In part 1 the implementation is kept simple and unoptimised — the point is to build fundamental understanding. Part 2 introduces techniques that improve the network (augmentation, dropout, weight decay and more), and part 3 applies that knowledge in a more realistic experiment with transfer learning and a fuller analysis of the results.

Earlier parts have deliberately not been corrected in hindsight, precisely so that the progression stays visible.

## Contents

### Part 1 – Neurons and layers (`del1_neuroner_och_lager/`)

| Notebook | Description |
|----------|-------------|
| A1 – Manual Neuron Python | Implements a neuron in pure Python with `math` |
| A2 – Neuron NumPy Dot Product | The same neuron, but with NumPy's dot product |
| B – ANN Layer NumPy | Builds a full layer of neurons in NumPy |
| C – ANN MLP PyTorch MNIST | Trains an MLP on MNIST with PyTorch |
| D – ANN MLP PyTorch CUDA MNIST | The same MLP, but with CUDA acceleration |

No optimisation methods are used in this part — the focus is on understanding the fundamentals.

### Part 2 – Power-ups (`del2_power_ups/`)

Explores techniques that improve training: data augmentation, dropout, weight decay and deeper CNN architectures. All experiments are compared in a results table.

### Part 3 – Transfer learning (`del3_transfer_learning/`)

Uses a pre-trained ResNet-50 for image classification (Oxford-IIIT Pet) with fine-tuning, TensorBoard logging and a full analysis of the results including a confusion matrix and classification report.

## Reflections

- **Part 2:** In hindsight, the model, the data augmentation and the regularisation were all changed at the same time between experiments, which makes it hard to isolate the effect of each individual change. A better approach would be hyperparameter tuning where only one variable changes at a time (learning rate, then dropout, then batch size).
- **Part 3:** The emphasis here is on running a more realistic experiment with a clearer analysis of the results and a comparison between a from-scratch CNN and transfer learning with ResNet-50.

## Getting started

### Requirements

- Python 3.10+
- A CUDA-capable GPU (optional, required for notebook D)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

Then start Jupyter:

```bash
jupyter notebook
```

---

*Built as assignment 1 in the Applied AI course at Teknikhögskolan Stockholm, May 2026. The notebook directories keep their original Swedish names so the notebooks' internal links stay intact.*
