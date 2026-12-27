import numpy as np #import numpy for arrays and .npy files
from tensorflow import keras #import keras to load the model
from windows import make_windows #reuses make_windows function

model = keras.models.load_model("p1_model.keras") #opems the saved trained model

test = np.load("data/test/P-1.npy") #loads p-1's test data 
X, y = make_windows(test, 250) #cuts test data into windows of 250 (X0 & their next readings (y). It uses all columns
y = y[:, 0] #from the answers it keeps only column 0

pred = model.predict(X)[:, 0] #model predicts the next reading for every window (X). [:,0] turns the result into a plain list
naive = X[:, -1, 0] #the naive guess. for every window (:) tae the last step (-1) & column 0

print("naive MSE:", ((y - naive) ** 2).mean())
print("LSTM  MSE:", ((y - pred) ** 2).mean())

error = abs(y - pred) #y is the real next reading. pred is the model's prediction. abs removes the (-) sign, so a guess that's too high & one that's too low count the same
np.save("p1_error.npy", error) #saves those errors to a file called p1_error.npy, so the next step can open them without running the model again