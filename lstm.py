from windows import make_windows, train #runs windows.py and takes its P-1 windows and answers. Its prints will show too, which is fine.

X, y = make_windows(train, 250)
y = y[:, 0] # c

from tensorflow import keras #brings in Keras, the easy part of TensorFlow

#model = keras.Sequential([...]) = one network whose layers run in order, top to bottom
model = keras.Sequential([ 
    keras.Input(shape=(250, 25)), #each input is 250 steps, with 1 number per step (all 25 columns)
    keras.layers.LSTM(80, return_sequences=True), #Make an LSTM layer with a memory of 80 no.s, & after reading each of the 250 readings, pass its memory on to the next layer. 2 also gets 250 steps to read
    keras.layers.Dropout(0.3), #Each time the model trains on a window, dropout picks 24 of those 80 numbers at random
    keras.layers.LSTM(80), #LSTM layer 2, 80 units. With no return_sequences, it passes on only its final 80 numbers
    keras.layers.Dropout(0.3), #dropout again
    keras.layers.Dense(1), #the output layer: 1 neuron gives ŷ
])

model.summary() #prints a table of the layers

model.compile(optimizer="adam", loss="mse") #optimizer="adam" = the method that updates the weights. It's gradient descent that adjusts its own step sizes.
#how wrong the model is: the average of (actual − prediction)². Squaring punishes big mistakes more.
model.fit(X, y, epochs=10, batch_size=64) #epoches=10 = go through all the windows 10 times. batch_size=64 = update the weights after every 64 windows

pred = model.predict(X)[:, 0]
naive = X[:, -1, 0]

print("naive MAE:", abs(y - naive).mean()) #the trained model predicts ŷ for all 2,622 windows
print("LSTM  MAE:", abs(y - pred).mean())
print("naive MSE:", ((y - naive) ** 2).mean())
print("LSTM  MSE:", ((y - pred) ** 2).mean())

model.save("p1_model.keras") #Save the model, so you don't retrain every time.