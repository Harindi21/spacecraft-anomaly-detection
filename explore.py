import numpy as np # numpy: works with lists of numbers
import pandas as pd # pandas: reads tables (our CSV)
import matplotlib.pyplot as plt #matplotlib draws charts
import ast #turns text like "[[1, 2]]" into a real list

channel = "P-1" # which sensor to look at

#load the readings for this channel
train = np.load(f"data/train/{channel}.npy") #Open P-1's training file and keep it in a box called train.
test =np.load(f"data/test/{channel}.npy")

# shape = (rows,columns) =(time steps, columns). shows how many rows and columns in it
print("train shape:", train.shape)
print("test shape:", test.shape)

#show the first 5 rows and first 5 columns
print(train[:5,:5])

#find this P-1 
# channel's row in the csv of real faults
#T turns the row sideways so it's easier to read
labels = pd.read_csv("data/labeled_anomalies.csv")
print(labels[labels["chan_id"] == channel].T) #chan_id isnt a variable, it's a column in the csv.

#upto now this code we just check the data. we do not reimplement NASA's method here.

#Draw P-1 as a chart

row = labels[labels["chan_id"] == channel] # get P-1's fault ranges as a real list
faults = ast.literal_eval(row["anomaly_sequences"].iloc[0])

#draw the sensor reading (col 0) of the test file
plt.figure(figsize=(14,4))
plt.plot(test[:,0], linewidth=0.8)

#shade each fault in red
for start, end in faults:
    plt.axvspan(start, end, color="red", alpha=0.3)

plt.title(f"{channel} test data (red = real faults)")
plt.xlabel("time step")
plt.ylabel("sensor reading")
plt.show()

#to see the results run python explore.py
