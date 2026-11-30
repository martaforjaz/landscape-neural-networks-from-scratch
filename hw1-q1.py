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

    def __init__(self, n_classes, n_features, hidden_size):
        self.input_weights = np.random.normal(
            0, np.sqrt(2 / n_features), (hidden_size, n_features))
        self.output_weights = np.random.normal(
            0, np.sqrt(2 / hidden_size), (n_classes, hidden_size))

    def predict(self, X):
        hidden = np.maximum(X @ self.input_weights.T, 0)
        return (hidden @ self.output_weights.T).argmax(axis=1)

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
            self.output_weights -= learning_rate * (error.T @ hidden + l2_penalty * self.output_weights)
            self.input_weights -= learning_rate * (hidden_error.T @ features + l2_penalty * self.input_weights)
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
    parser.add_argument('-data_path', type=str, default='intel_landscapes.npz',)
    opt = parser.parse_args()
    if opt.batch_size < 1 or opt.epochs < 1 or opt.hidden_size < 1:
        parser.error("batch size, epochs, and hidden size must be positive")

    utils.configure_seed(seed=42)

    add_bias = opt.model != "mlp"
    data = utils.load_dataset(data_path=opt.data_path, bias=add_bias)
    train_X, train_y = data["train"]
    dev_X, dev_y = data["dev"]
    test_X, test_y = data["test"]
    n_classes = np.unique(train_y).size
    n_feats = train_X.shape[1]

    # initialize the model
    if opt.model == 'perceptron':
        model = Perceptron(n_classes, n_feats)
    elif opt.model == 'logistic_regression':
        model = LogisticRegression(n_classes, n_feats)
    else:
        model = MLP(n_classes, n_feats, opt.hidden_size)
    epochs = np.arange(1, opt.epochs + 1)
    train_loss = []
    weight_norms = []
    valid_accs = []
    train_accs = []
    best_validation = -1.0
    best_model = None

    start = time.time()

    print('initial train acc: {:.4f} | initial val acc: {:.4f}'.format(
        model.evaluate(train_X, train_y), model.evaluate(dev_X, dev_y)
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
        valid_accs.append(model.evaluate(dev_X, dev_y))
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
        model.evaluate(test_X, test_y)
        ))

    # plot
    plot(epochs, train_accs, valid_accs, filename=f"Q1-{opt.model}-accs.pdf")
    if opt.model == 'mlp':
        plot_loss(epochs, train_loss, filename=f"Q1-{opt.model}-loss.pdf")
    elif opt.model == 'logistic_regression':
        plot_w_norm(epochs, weight_norms, filename=f"Q1-{opt.model}-w_norms.pdf")
    with open(f"Q1-{opt.model}-results.txt", "w") as f:
        f.write(f"Final test acc: {model.evaluate(test_X, test_y)}\n")
        f.write(f"Training time: {minutes} minutes and {seconds} seconds\n")


if __name__ == '__main__':
    main()
