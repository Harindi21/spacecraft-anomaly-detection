from tensorflow import keras #brings in Keras, the easy part of TensorFlow

#model = keras.Sequential([...]) = one network whose layers run in order, top to bottom
model = keras.Sequential([ 
    keras.Input(shape=(250, 1)), #each input is 250 steps, with 1 number per step (column 0 only)
    keras.layers.LSTM(80, return_sequences=True), #Make an LSTM layer with a memory of 80 no.s, & after reading each of the 250 readings, pass its memory on to the next layer. 2 also gets 250 steps to read
    keras.layers.Dropout(0.3), #Each time the model trains on a window, dropout picks 24 of those 80 numbers at random
    keras.layers.LSTM(80), #LSTM layer 2, 80 units. With no return_sequences, it passes on only its final 80 numbers
    keras.layers.Dropout(0.3), #dropout again
    keras.layers.Dense(1), #the output layer: 1 neuron gives ŷ
])

model.summary() #prints a table of the layers