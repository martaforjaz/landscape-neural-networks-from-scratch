# Landscape Recognition from First Principles

Implementing small classifiers directly makes it possible to inspect the learning rule and isolate what changes when regularization, architecture, or the optimizer changes.

## Project

Implemented perceptron, logistic regression, and multilayer perceptron classifiers in NumPy, including manual backpropagation. Compared training choices on the six-class landscape dataset used in the course. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw1-q1.py mlp -epochs 2 -hidden_size 40 -data_path intel_landscapes.npz
```

The NumPy implementation includes stable cross-entropy, vectorized minibatch backpropagation, and explicit L2 regularization. Use `-batch_size 1` for online updates. The two-epoch verification on the original split reached **46.57% test accuracy**. The original PyTorch comparison is in `hw1-q2.py`.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B reports the short verification run on the original split. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
