import numpy as np
from tensorflow import keras
from windows import make_windows_steps

model = keras.models.load_model("p1_model10.keras")

test = np.load("data/test/P-1.npy")
X, y = make_windows_steps(test, 250, 10)

pred = model.predict(X)
error = abs(y - pred).mean(axis=1)
print(y.shape, error.shape)

np.save("p1_error10.npy", error)