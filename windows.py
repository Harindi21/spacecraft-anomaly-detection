import numpy as np

# Creates a function. series is the readings; window is how many readings go in each window.
def make_windows(series, window):
    X = [] # list that holds the inputs (windows)
    y = [] # list that holds the answers (the next reading after each window)
    for i in range(len(series) - window): #repeats once per window: the number of windows: 2872 − 250 − 10 + 1 = 2,613
        X.append(series[i : i + window]) #appends x list with the values taken by slicing series. i to i+window
        y.append(series[i + window]) #appends y list with the value taken by indexing series. It takes (i+window)th value
    return np.array(X), np.array(y) #Turns both lists into numpy arrays, the format ML libraries need

def make_windows_steps(series, window, steps): #steps = how many readings to predict (10)
    X = []
    y = []
    for i in range(len(series) - window - steps + 1):
        X.append(series[i : i + window]) #saves 250 readings, same as before
        y.append(series[i + window : i + window + steps, 0]) #saves the next 10 readings. 0 = only the sensor column
    return np.array(X), np.array(y)

readings = np.array([5, 7, 6, 8, 7, 9])
X, y = make_windows(readings, 3)
print(X)
print(y)

# opens P-1's train file
train = np.load("data/train/P-1.npy")
X, y = make_windows(train[:, 0], 250) #train[:, 0] means all rows in column 0. Sensor readings without commands.
print(X.shape, y.shape) 

# baseline: guess = the last reading in each window
guess = X[:, -1] # for every window takes the last reading. The naive guess
error = np.abs(y - guess)
print("baseline MAE:", error.mean())

#to see the answers run python windows.py