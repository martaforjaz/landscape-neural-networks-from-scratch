#!/usr/bin/env python

# Deep Learning Homework 1

import argparse
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

import time


class LinearModel(object):
    def __init__(self, n_classes, n_features, **kwargs):
        self.W = np.zeros((n_classes, n_features))

    def update_weight(self, x_i, y_i, **kwargs):
        raise NotImplementedError

    def train_epoch(self, X, y, **kwargs):
        for x_i, y_i in zip(X, y):
            self.update_weight(x_i, y_i, **kwargs)

    def predict(self, X):
        """X (n_examples x n_features)"""
        scores = np.dot(self.W, X.T)  # (n_classes x n_examples)
        predicted_labels = scores.argmax(axis=0)  # (n_examples)
        return predicted_labels

    def evaluate(self, X, y):
        """
        X (n_examples x n_features)
        y (n_examples): gold labels
        """
        y_hat = self.predict(X)
        n_correct = (y == y_hat).sum()
        n_possible = y.shape[0]
        return n_correct / n_possible


class Perceptron(LinearModel):
    def update_weight(self, x_i, y_i, **kwargs):
        predicted = self.predict(x_i.reshape(1, -1))[0]  # Previsão
        if predicted != y_i:  # Atualiza apenas se a previsão estiver errada
            self.W[y_i] += x_i
            self.W[predicted] -= x_i



class LogisticRegression(LinearModel):
    def softmax(self, x):
        """Calcula a função softmax para o vetor x."""
        exp_x = np.exp(x - np.max(x))  # Subtrai o máximo para evitar overflow
        return exp_x / np.sum(exp_x)

    def update_weight(self, x_i, y_i, learning_rate=0.001, l2_penalty=0.0, **kwargs):
        # Calcula os scores (predições) para a entrada x_i
        scores = np.dot(self.W, x_i)  # Cálculo dos scores
        probs = self.softmax(scores)  # Aplica softmax para obter as probabilidades

        # Gradiente da função de perda cross-entropy
        gradient = probs
        gradient[y_i] -= 1  # Ajusta para a classe correta

        # Gradiente da regularização L2
        regularization = l2_penalty * self.W

        # Atualiza os pesos com regularização L2
        self.W -= learning_rate * (np.outer(gradient, x_i) + regularization)


class MLP(LinearModel):
    """One hidden ReLU layer with explicit cross-entropy backpropagation."""

    def __init__(self, n_classes, n_features, hidden_size, momentum=0.0):
        self.input_weights = np.random.normal(
            0, np.sqrt(2 / n_features), (hidden_size, n_features))
        self.output_weights = np.random.normal(
            0, np.sqrt(2 / hidden_size), (n_classes, hidden_size))
        self.momentum = momentum
        self.input_velocity = np.zeros_like(self.input_weights)
        self.output_velocity = np.zeros_like(self.output_weights)

    def logits(self, X):
        hidden = np.maximum(X @ self.input_weights.T, 0)
        return hidden @ self.output_weights.T

    def predict(self, X):
        return self.logits(X).argmax(axis=1)

    def train_epoch(self, X, y, learning_rate=0.001, l2_penalty=0.0, batch_size=32):
        loss = 0.0
        for start in range(0, len(y), batch_size):
            features = X[start:start + batch_size]
            labels = y[start:start + batch_size]
            activation = features @ self.input_weights.T
            hidden = np.maximum(activation, 0)
            logits = hidden @ self.output_weights.T
            shifted = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            denominators = probabilities.sum(axis=1, keepdims=True)
            row = np.arange(labels.size)
            loss += (np.log(denominators[:, 0]) - shifted[row, labels]).sum()
            error = probabilities / denominators
            error[row, labels] -= 1
            error /= labels.size
            hidden_error = (error @ self.output_weights) * (activation > 0)
            self.output_velocity *= self.momentum
            self.output_velocity += error.T @ hidden + l2_penalty * self.output_weights
            self.input_velocity *= self.momentum
            self.input_velocity += hidden_error.T @ features + l2_penalty * self.input_weights
            self.output_weights -= learning_rate * self.output_velocity
            self.input_weights -= learning_rate * self.input_velocity
        return loss / len(y)

    def update_weight(self, x_i, y_i, learning_rate=0.001, l2_penalty=0.0, **kwargs):
        activation = self.input_weights @ x_i
        hidden = np.maximum(activation, 0)
        logits = self.output_weights @ hidden
        shifted = logits - logits.max()
        probabilities = np.exp(shifted)
        loss = np.log(probabilities.sum()) - shifted[y_i]
        error = probabilities / probabilities.sum()
        error[y_i] -= 1
        hidden_error = (self.output_weights.T @ error) * (activation > 0)
        self.output_weights -= learning_rate * (
            np.outer(error, hidden) + l2_penalty * self.output_weights)
        self.input_weights -= learning_rate * (
            np.outer(hidden_error, x_i) + l2_penalty * self.input_weights)
        return loss
        

def plot(epochs, train_accs, val_accs, filename=None):
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.plot(epochs, train_accs, label='train')
    plt.plot(epochs, val_accs, label='validation')
    plt.legend()
    if filename:
        plt.savefig(filename, bbox_inches='tight')
    plt.show()

def plot_loss(epochs, loss, filename=None):
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.plot(epochs, loss, label='train')
    plt.legend()
    if filename:
        plt.savefig(filename, bbox_inches='tight')
    plt.show()


def plot_w_norm(epochs, w_norms, filename=None):
    plt.xlabel('Epoch')
    plt.ylabel('W Norm')
    plt.plot(epochs, w_norms, label='train')
    plt.legend()
    if filename:
        plt.savefig(filename, bbox_inches='tight')
    plt.show()


def spatial_features(flat_images, texture=False):
    """Combine local RGB means with cell-normalized gradient histograms."""
    images = flat_images.reshape(-1, 48, 48, 3).astype(np.float32)
    color = images.reshape(-1, 12, 4, 12, 4, 3).mean(axis=(2, 4)).reshape(len(images), -1)
    gray = images @ np.array([.299, .587, .114], dtype=np.float32)
    dy, dx = np.gradient(gray, axis=(1, 2))
    angle = (np.arctan2(dy, dx) % np.pi) * (9 / np.pi)
    lower = angle.astype(np.int32) % 9
    fraction = angle - np.floor(angle)
    magnitude = np.hypot(dx, dy)
    cells = np.zeros((len(images), 6, 6, 9), dtype=np.float32)
    for k in range(9):
        contribution = magnitude * ((lower == k) * (1 - fraction) + ((lower + 1) % 9 == k) * fraction)
        cells[..., k] = contribution.reshape(-1, 6, 8, 6, 8).sum(axis=(2, 4))
    cells /= np.sqrt((cells * cells).sum(axis=-1, keepdims=True) + 1e-6)
    features = [color, cells.reshape(len(images), -1)]
    if texture:
        blocks = images.reshape(-1, 6, 8, 6, 8, 3)
        color_variation = blocks.std(axis=(2, 4))
        edge_strength = magnitude.reshape(-1, 6, 8, 6, 8).mean(axis=(2, 4))
        coarse_orientation = cells.reshape(-1, 3, 2, 3, 2, 9).mean(axis=(2, 4))
        features.extend(feature.reshape(len(images), -1)
                        for feature in (color_variation, edge_strength, coarse_orientation))
    return np.column_stack(features)


def flip_images(images):
    return images.reshape(-1, 48, 48, 3)[:, :, ::-1, :].reshape(images.shape)


def feature_batches(images, texture):
    return np.concatenate([spatial_features(batch, texture=texture)
                           for batch in np.array_split(images, min(len(images), 16))])


def main():
    import utils
    parser = argparse.ArgumentParser()
    parser.add_argument('model',
                        choices=['perceptron', 'logistic_regression', 'mlp'],
                        help="Which model should the script run?")
    parser.add_argument('-epochs', default=20, type=int,
                        help="""Number of epochs to train for. You should not
                        need to change this value for your plots.""")
    parser.add_argument('-hidden_size', type=int, default=100,
                        help="""Number of units in hidden layers (needed only
                        for MLP, not perceptron or logistic regression)""")
    parser.add_argument('-learning_rate', type=float, default=0.001,
                        help="""Learning rate for parameter updates (needed for
                        logistic regression and MLP, but not perceptron)""")
    parser.add_argument('-l2_penalty', type=float, default=0.0,)
    parser.add_argument('-batch_size', type=int, default=32, help="NumPy MLP batch size; use 1 for online updates.")
    parser.add_argument('-momentum', type=float, default=0.0)
    parser.add_argument('-standardize_rgb', action='store_true',
                        help="Standardize RGB channels using training images only.")
    parser.add_argument('-spatial_features', action='store_true',
                        help="Use NumPy RGB means and local gradient histograms.")
    parser.add_argument('-data_path', type=str, default='intel_landscapes.npz',)
    parser.add_argument('-augment_flips', action='store_true',
                        help="Add horizontally flipped training images to the spatial-feature MLP.")
    parser.add_argument('-texture_features', action='store_true',
                        help="Add local color variation, edge strength and coarse orientation.")
    parser.add_argument('-average_flips', action='store_true',
                        help="Average original and flipped logits for validation and test.")
    opt = parser.parse_args()
    if opt.average_flips and not opt.spatial_features:
        parser.error("flip averaging requires spatial features")
    if opt.texture_features and not opt.spatial_features:
        parser.error("texture features require spatial features")
    if opt.augment_flips and not opt.spatial_features:
        parser.error("flip augmentation requires spatial features")
    if opt.batch_size < 1 or opt.epochs < 1 or opt.hidden_size < 1:
        parser.error("batch size, epochs, and hidden size must be positive")
    if not 0 <= opt.momentum < 1:
        parser.error("momentum must be between zero and one")
    if (opt.standardize_rgb or opt.spatial_features) and opt.model != 'mlp':
        parser.error("feature preprocessing is available for the MLP")
    if opt.spatial_features and opt.standardize_rgb:
        parser.error("spatial features are standardized separately")

    utils.configure_seed(seed=42)

    add_bias = opt.model != "mlp"
    data = utils.load_dataset(data_path=opt.data_path, bias=add_bias)
    train_X, train_y = data["train"]
    dev_X, dev_y = data["dev"]
    test_X, test_y = data["test"]
    if opt.spatial_features:
        if opt.augment_flips:
            flipped = flip_images(train_X)
            train_X = np.concatenate((train_X, flipped))
            train_y = np.tile(train_y, 2)
        if opt.average_flips:
            dev_flipped = feature_batches(flip_images(dev_X), opt.texture_features)
            test_flipped = feature_batches(flip_images(test_X), opt.texture_features)
        train_X, dev_X, test_X = (feature_batches(images, opt.texture_features)
                                  for images in (train_X, dev_X, test_X))
        mean = train_X.mean(axis=0)
        scale = np.maximum(train_X.std(axis=0), 1e-6)
        train_X, dev_X, test_X = ((images - mean) / scale for images in (train_X, dev_X, test_X))
        if opt.average_flips:
            dev_flipped = (dev_flipped - mean) / scale
            test_flipped = (test_flipped - mean) / scale
    elif opt.standardize_rgb:
        rgb = train_X.reshape(-1, 3)
        mean = rgb.mean(axis=0)
        scale = np.maximum(rgb.std(axis=0), 1e-6)
        train_X, dev_X, test_X = (
            ((images.reshape(-1, 3) - mean) / scale).reshape(images.shape)
            for images in (train_X, dev_X, test_X)
        )
    n_classes = np.unique(train_y).size
    n_feats = train_X.shape[1]

    # initialize the model
    if opt.model == 'perceptron':
        model = Perceptron(n_classes, n_feats)
    elif opt.model == 'logistic_regression':
        model = LogisticRegression(n_classes, n_feats)
    else:
        model = MLP(n_classes, n_feats, opt.hidden_size, momentum=opt.momentum)
    def evaluate_inference(model, images, labels, flipped=None):
        if flipped is None:
            return model.evaluate(images, labels)
        predictions = (model.logits(images) + model.logits(flipped)).argmax(axis=1)
        return np.mean(predictions == labels)

    if not opt.average_flips:
        dev_flipped = test_flipped = None
    epochs = np.arange(1, opt.epochs + 1)
    train_loss = []
    weight_norms = []
    valid_accs = []
    train_accs = []
    best_validation = -1.0
    best_model = None

    start = time.time()

    print('initial train acc: {:.4f} | initial val acc: {:.4f}'.format(
        model.evaluate(train_X, train_y), evaluate_inference(model, dev_X, dev_y, dev_flipped)
    ))
    
    for i in epochs:
        print('Training epoch {}'.format(i))
        train_order = np.random.permutation(train_X.shape[0])
        train_X = train_X[train_order]
        train_y = train_y[train_order]
        if opt.model == 'mlp':
            loss = model.train_epoch(
                train_X,
                train_y,
                learning_rate=opt.learning_rate,
                l2_penalty=opt.l2_penalty,
                batch_size=opt.batch_size,
            )
        else:
            model.train_epoch(
                train_X,
                train_y,
                learning_rate=opt.learning_rate,
                l2_penalty=opt.l2_penalty,
            )
        
        train_accs.append(model.evaluate(train_X, train_y))
        valid_accs.append(evaluate_inference(model, dev_X, dev_y, dev_flipped))
        if valid_accs[-1] > best_validation:
            best_validation = valid_accs[-1]
            best_model = deepcopy(model)
        if opt.model == 'mlp':
            print('loss: {:.4f} | train acc: {:.4f} | val acc: {:.4f}'.format(
                loss, train_accs[-1], valid_accs[-1],
            ))
            train_loss.append(loss)
        elif opt.model == "logistic_regression":
            weight_norm = np.linalg.norm(model.W)
            print('train acc: {:.4f} | val acc: {:.4f} | W norm: {:.4f}'.format(
                 train_accs[-1], valid_accs[-1], weight_norm,
            ))
            weight_norms.append(weight_norm)
        else:
            print('train acc: {:.4f} | val acc: {:.4f}'.format(
                 train_accs[-1], valid_accs[-1],
            ))
    model = best_model
    elapsed_time = time.time() - start
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    print('Training took {} minutes and {} seconds'.format(minutes, seconds))
    print('Final test acc: {:.4f}'.format(
        evaluate_inference(model, test_X, test_y, test_flipped)
        ))

    # plot
    plot(epochs, train_accs, valid_accs, filename=f"Q1-{opt.model}-accs.pdf")
    if opt.model == 'mlp':
        plot_loss(epochs, train_loss, filename=f"Q1-{opt.model}-loss.pdf")
    elif opt.model == 'logistic_regression':
        plot_w_norm(epochs, weight_norms, filename=f"Q1-{opt.model}-w_norms.pdf")
    with open(f"Q1-{opt.model}-results.txt", "w") as f:
        f.write(f"Final test acc: {evaluate_inference(model, test_X, test_y, test_flipped)}\n")
        f.write(f"Training time: {minutes} minutes and {seconds} seconds\n")


if __name__ == '__main__':
    main()
