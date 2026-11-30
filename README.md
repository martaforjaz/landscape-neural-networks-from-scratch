# Landscape Recognition from First Principles

I built this project with João Leitão for Deep Learning at Instituto Superior Técnico. Our goal was to understand how models learn by implementing classifiers and backpropagation directly in NumPy. My best-validation checkpoint reached **56.80%** test accuracy on the original six-class landscape split.

## Project

We implemented perceptron, logistic regression, and multilayer perceptron classifiers in NumPy, including manual backpropagation. We compared training choices on the six-class landscape dataset used in the course.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw1-q1.py mlp -epochs 16 -hidden_size 128 -learning_rate 0.02 -data_path intel_landscapes.npz
```

I use stable cross-entropy, vectorized minibatch backpropagation, and explicit L2 regularization. Use `-batch_size 1` for online updates. I select the checkpoint by validation accuracy and evaluate it on the test split. The updated 16-epoch run reached **56.80% test accuracy**. The earlier two-epoch run reached **46.57%**. The original PyTorch comparison is in `hw1-q2.py`.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B reports the short verification run on the original split. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
