import matplotlib.pyplot as plt


def plot_history(history):
    def _plot(metric_key, val_metric_key, title):
        plt.plot(history.history[metric_key])
        plt.plot(history.history[val_metric_key])
        plt.title(title)
        plt.legend(["train", "val"])
        plt.show()

    _plot("accuracy", "val_accuracy", "Accuracy")
    _plot("loss", "val_loss", "Loss")
