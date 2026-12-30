from tensorflow import keras
from windows import make_windows_steps, train

X, y = make_windows_steps(train, 250, 10) #250 readings in, 10 readings out
print(X.shape, y.shape)

model = keras.Sequential([
    keras.Input(shape=(250, 25)),
    keras.layers.LSTM(80, return_sequences=True),
    keras.layers.Dropout(0.3),
    keras.layers.LSTM(80),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10), # 10 neurons = 10 predictions
])

model.compile(optimizer="adam", loss="mse")
model.fit(X, y, epochs=10, batch_size=64)
model.save("p1_model10.keras") #a new file name, so our old model is safe