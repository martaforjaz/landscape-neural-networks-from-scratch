# Landscape Recognition from First Principles

I built this project with João Leitão for Deep Learning at Instituto Superior Técnico. Our goal was to understand how models learn by implementing classifiers and backpropagation directly in NumPy. With local color and gradient features, my best-validation NumPy MLP reached **77.33%** test accuracy on the original six-class landscape split.

## Project

We implemented perceptron, logistic regression, and multilayer perceptron classifiers in NumPy, including manual backpropagation. We compared training choices on the six-class landscape dataset used in the course.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw1-q1.py mlp -epochs 38 -hidden_size 192 -learning_rate 0.008 -momentum 0.85 -l2_penalty 0.0004 -spatial_features -data_path intel_landscapes.npz
```

I use stable cross-entropy, vectorized minibatch backpropagation, momentum, and explicit L2 regularization. Use `-batch_size 1` for online updates. I added a NumPy descriptor combining pooled RGB with local gradient orientation histograms, then standardized each feature using only the training split. I selected the checkpoint by validation accuracy (**77.14%**) before evaluating on the course test split (**77.33%**). My previous raw-pixel experiment reached **56.80%** with a different training setup. The original PyTorch comparison is in `hw1-q2.py`.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B compares the earlier raw-pixel MLP with my spatial-feature MLP on the original test split. [Measurements](figures/tuned-metrics.json). [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
