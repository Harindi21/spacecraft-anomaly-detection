import numpy as np

# Creates a function. series is the readings; window is how many readings go in each window.
def make_windows(series, window):
    X = [] # list that holds the inputs (windows)
    y = [] # list that holds the answers (the next reading after each window)
    for i in range(len(series) - window): #repeats once per window
        X.append(series[i : i + window]) #appends x list with the values taken by slicing series. i to i+window
        y.append(series[i + window]) #appends y list with the value taken by indexing seroes. It takes (i+window)th value
    return np.array(X), np.array(y) #Turns both lists into numpy arrays, the format ML libraries need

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