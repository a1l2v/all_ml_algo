import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time

class LinearRegressionGD:
    def __init__(self, learning_rate=0.001, epochs=1000, method="batch", batch_size=32):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.method = method.lower()  # "batch", "sgd", "mini-batch"
        self.batch_size = batch_size
        self.m = 0
        self.b = 0
        self.errors = []
        self.training_time = None  # store runtime

    def loss_function(self, points):
        total_error = 0
        for i in range(len(points)):
            x = points.iloc[i].x
            y = points.iloc[i].y
            total_error += (y - (self.m * x + self.b)) ** 2
        return total_error / float(len(points))

    def update_gradients(self, batch):
        b_gradient = 0
        m_gradient = 0
        N = float(len(batch))
        for i in range(len(batch)):
            x = batch.iloc[i].x
            y = batch.iloc[i].y
            b_gradient += -(2/N) * (y - (self.m * x + self.b))
            m_gradient += -(2/N) * x * (y - (self.m * x + self.b))
        self.m -= self.learning_rate * m_gradient
        self.b -= self.learning_rate * b_gradient

    def fit(self, points, verbose=True):
        start_time = time.time()  # start timer

        for epoch in range(self.epochs):
            if self.method == "batch":
                self.update_gradients(points)

            elif self.method == "sgd":
                points = points.sample(frac=1).reset_index(drop=True)
                for i in range(len(points)):
                    self.update_gradients(points.iloc[[i]])

            elif self.method == "mini-batch":
                points = points.sample(frac=1).reset_index(drop=True)
                for i in range(0, len(points), self.batch_size):
                    batch = points.iloc[i:i+self.batch_size]
                    self.update_gradients(batch)

            loss = self.loss_function(points)
            self.errors.append(loss)

            if verbose and epoch % 100 == 0:
                print(f"epoch {epoch}: error={loss:.4f}, m={self.m:.4f}, b={self.b:.4f}")

        end_time = time.time()  # end timer
        self.training_time = end_time - start_time
        return self

    def predict(self, x):
        return self.m * x + self.b

    def plot_fit(self, points):
        plt.scatter(points.x, points.y, color="blue", alpha=0.5, label="Data points")
        plt.plot(points.x, self.predict(points.x), color="red", label="Fitted line")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Linear Regression Fit ({self.method})")
        plt.legend()
        plt.show()

    def plot_error(self, start_epoch=0):
        plt.plot(range(start_epoch, self.epochs), self.errors[start_epoch:], color="green")
        plt.xlabel("Epoch")
        plt.ylabel("Error (MSE)")
        plt.title(f"Error vs Epoch ({self.method})")
        plt.show()


# -------------------------
# Example usage
# -------------------------
np.random.seed(42)
x = np.random.rand(500) * 10
true_slope = 2.5
true_intercept = 5
noise = np.random.randn(500) * 2
y = true_slope * x + true_intercept + noise
points = pd.DataFrame({"x": x, "y": y})

# Try all three methods with timing
for method in ["batch", "sgd", "mini-batch"]:
    print(f"\nTraining with {method} gradient descent:")
    model = LinearRegressionGD(learning_rate=0.001, epochs=500, method=method, batch_size=32)
    model.fit(points)
    print(f"Final params: m={model.m:.4f}, b={model.b:.4f}")
    print(f"Training time ({method}): {model.training_time:.4f} seconds\n")
    model.plot_error(start_epoch=40)