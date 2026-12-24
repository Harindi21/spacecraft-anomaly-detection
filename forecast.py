import numpy as np
from tensorflow import keras
from windows import make_windows

model = keras.models.load_model("p1_model.keras")

test = np.load("data/test/P-1.npy")
X, y = make_windows(test, 250)
y = y[:, 0]

pred = model.predict(X)[:, 0]
naive = X[:, -1, 0]

print("naive MSE:", ((y - naive) ** 2).mean())
print("LSTM  MSE:", ((y - pred) ** 2).mean())