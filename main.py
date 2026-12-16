import numpy as np


def normalize_columns(matrix: np.ndarray):
    mins = matrix.min(axis=0)
    maxs = matrix.max(axis=0)
    diffs = np.where((maxs - mins) == 0, 1.0, maxs - mins)
    norm_matrix = (matrix - mins) / diffs
    return norm_matrix, mins, maxs


def denormalize_values(norm_vals: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    return norm_vals * (maxs - mins) + mins


def sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class NeuralNetwork:
    def __init__(self, input_count: int, hidden_count: int = 8, lr: float = 0.25, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.w1 = rng.uniform(-1.0, 1.0, size=(input_count, hidden_count))
        self.b1 = rng.uniform(-1.0, 1.0, size=(1, hidden_count))
        self.w2 = rng.uniform(-1.0, 1.0, size=(hidden_count, 1))
        self.b2 = rng.uniform(-1.0, 1.0, size=(1, 1))

    def forward(self, x: np.ndarray):
        x_2d = np.atleast_2d(x)
        h_sum = x_2d @ self.w1 + self.b1
        h_out = sigmoid(h_sum)
        o_sum = h_out @ self.w2 + self.b2
        y_out = sigmoid(o_sum)
        return h_out, y_out

    def train(self, x_train: np.ndarray, y_train: np.ndarray, epochs: int = 3000, error_limit_pct: float = 10.0):
        for epoch in range(1, epochs + 1):
            for x_row, target in zip(x_train, y_train):
                x_vec = np.asarray(x_row, dtype=float).reshape(1, -1)
                d_vec = np.asarray([[float(np.asarray(target).item())]], dtype=float)

                h_out, y_out = self.forward(x_vec)
                h_out = h_out.reshape(1, -1)
                y_out = y_out.reshape(1, 1)

                delta_out = (d_vec - y_out) * y_out * (1.0 - y_out)
                delta_hid = h_out * (1.0 - h_out) * (delta_out @ self.w2.T)

                grad_w2 = (h_out.T @ delta_out).reshape(self.w2.shape)
                grad_b2 = delta_out.reshape(self.b2.shape)
                grad_w1 = (x_vec.T @ delta_hid).reshape(self.w1.shape)
                grad_b1 = delta_hid.reshape(self.b1.shape)

                self.w2 += self.lr * grad_w2
                self.b2 += self.lr * grad_b2
                self.w1 += self.lr * grad_w1
                self.b1 += self.lr * grad_b1

            _, train_pred = self.forward(x_train)
            train_pred = train_pred.reshape(-1, 1)
            mean_error_pct = float(np.mean(np.abs(y_train.reshape(-1, 1) - train_pred)) * 100.0)

            if epoch == 1 or epoch % 250 == 0 or mean_error_pct < error_limit_pct:
                print(f"Епоха {epoch:4d} | Середня похибка: {mean_error_pct:.2f}%")

            if mean_error_pct < error_limit_pct and epoch >= 50:
                break

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, y_out = self.forward(x)
        return y_out.flatten()


def main():
    rng = np.random.default_rng(100)
    rows_count = 200
    x_data = rng.uniform(5.0, 50.0, size=(rows_count, 4))
    y_data = (
        1.5 * x_data[:, 0]
        - 0.8 * x_data[:, 1]
        + 1.2 * x_data[:, 2]
        + 0.5 * x_data[:, 3]
        + 10.0
    ).reshape(-1, 1)

    x_norm, x_min, x_max = normalize_columns(x_data)
    y_norm, y_min, y_max = normalize_columns(y_data)

    test_count = max(1, int(round(0.05 * rows_count)))
    x_train, x_test = x_norm[:-test_count], x_norm[-test_count:]
    y_train, y_test = y_norm[:-test_count], y_norm[-test_count:]

    net = NeuralNetwork(input_count=x_train.shape[1], hidden_count=8, lr=0.25)
    net.train(x_train, y_train, epochs=3000, error_limit_pct=10.0)

    test_pred_norm = net.predict(x_test)
    test_pred_real = denormalize_values(test_pred_norm, y_min[0], y_max[0])
    test_actual_real = denormalize_values(y_test.flatten(), y_min[0], y_max[0])

    print("\nПеревірка на тестових даних (~5%):")
    for i, (pred_v, actual_v) in enumerate(zip(test_pred_real, test_actual_real), start=1):
        print(f"Зразок {i}: прогноз = {pred_v:.4f}, еталон = {actual_v:.4f}")

    user_input = input(
        f"\nВведіть {x_data.shape[1]} значень через пробіл для перевірки мережі (або Enter для пропуску): "
    ).strip()
    if user_input:
        user_vals = np.array([float(val) for val in user_input.split()], dtype=float).reshape(1, -1)
        diffs_x = np.where((x_max - x_min) == 0, 1.0, x_max - x_min)
        user_norm = (user_vals - x_min) / diffs_x
        user_pred_norm = net.predict(user_norm)[0]
        user_pred_real = float(denormalize_values(np.array([user_pred_norm]), y_min[0], y_max[0])[0])
        print(f"Результат для введених даних: {user_pred_real:.4f}")


if __name__ == "__main__":
    main()