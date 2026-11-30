# Landscape Recognition from First Principles

I built this project with João Leitão for Deep Learning at Instituto Superior Técnico. Our goal was to understand how models learn by implementing classifiers and backpropagation directly in NumPy. With local color and gradient features, my best-validation NumPy MLP reached **82.20%** test accuracy on the original six-class landscape split.

## Project

We implemented perceptron, logistic regression, and multilayer perceptron classifiers in NumPy, including manual backpropagation. We compared training choices on the six-class landscape dataset used in the course.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw1-q1.py mlp -epochs 30 -hidden_size 192 -learning_rate 0.008 -momentum 0.85 -l2_penalty 0.0004 -spatial_features -augment_flips -texture_features -average_flips -data_path intel_landscapes.npz
```

I use stable cross-entropy, vectorized minibatch backpropagation, momentum, and explicit L2 regularization. Use `-batch_size 1` for online updates. I added a NumPy descriptor combining pooled RGB with local gradient orientation histograms, then standardized each feature using only the training split. I added horizontally flipped copies to the training split. With this augmentation, the best validation accuracy rose from **77.14% to 79.13%**, and test accuracy rose from **77.33% to 77.93%**. I added local color variation, edge strength, and coarser gradient-orientation features. I compared direct inference with averaging the logits of the original and horizontally flipped images. I selected flip averaging by validation accuracy (**81.91%**). The selected configuration reached **82.20%** on the course test split. My previous raw-pixel experiment reached **56.80%** with a different training setup. The original PyTorch comparison is in `hw1-q2.py`.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B compares the raw-pixel MLP, the previous flip-augmented MLP, and the selected multiscale-feature MLP on the original test split. [Measurements](figures/tuned-metrics.json). [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
