import os #for working with folders and files :mkdir, path.exists, listdir etc
import numpy as np
import pandas as pd
from tensorflow import keras
from windows import make_windows_steps

labels = pd.read_csv("data/labeled_anomalies.csv") #Opens the CSV answer key as a pandas table (DataFrame) called labels. It has 82 rows, one per fault group.
channels = labels["chan_id"].unique() #labels["chan_id"] = the column of channel names: P-1, S-1, E-1, … , UNIQUE ONES ONLY
print("channels:", len(channels))
os.makedirs("all_errors", exist_ok=True) #Makes a new folder called all_errors in your project folder, where each channel's errors will be saved. exist_ok=True = if the folder already exists, don't give an error, just continue.

#everything below runs once per channel
for channel in channels:
    path = f"all_errors/{channel}.npy" #Builds the file name for this channel's errors
    if os.path.exists(path): #os.path.exists(path) = does this file already exist? True or False. If True, this channel was already trained on an earlier run, so continue skips the rest of the loop and goes to the next channel.
        continue
    print("training:", channel)

    train = np.load(f"data/train/{channel}.npy") #Loads this channel's train file - normal data
    test = np.load(f"data/test/{channel}.npy")
    X, y = make_windows_steps(train, 250, 10) #Cuts the train file into windows, using your function. each X window = 250 time steps × all 25 columns. each y answer = the next 10 readings of column 0
    X_test, y_test = make_windows_steps(test, 250, 10)

    model = keras.Sequential([
        keras.Input(shape=(250, train.shape[1])),
        keras.layers.LSTM(80, return_sequences=True),
        keras.layers.Dropout(0.3),
        keras.layers.LSTM(80),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=10, batch_size=64, verbose=2)

    pred = model.predict(X_test, verbose=0)
    error = abs(y_test - pred).mean(axis=1)
    np.save(path, error) #Saves this channel's errors
    keras.backend.clear_session() #Removes the old model from the computer's memory. Without this, memory fills up a little more with every channel and the program gets slower.

print("finished:", len(os.listdir("all_errors")), "channels")