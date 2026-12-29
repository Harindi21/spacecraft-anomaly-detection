#What the model knows: it learned only from the train file, which is normal P-1 readings. 
# It never saw the CSV, so it doesn't know where the faults are.
# What we know: we have the CSV. It says P-1's faults are at 2149–2349, 3539–3779 and 4536–4844.
# in errors.py, we take those numbers from the CSV and shade them red. The model doesn't do this. 
#We do it with our own code, just for the chart.

import numpy as np
import matplotlib.pyplot as plt # for drawing charts
import pandas as pd

error = np.load("p1_error.npy") # opens the errors we saved in forecast.py
time = np.arange(250, 250 + len(error)) # make the x axis numbers 250, 251 & so on, one for each error. It starts at 250 as the first prediction is for reading 250

plt.figure(figsize=(14, 4)) # makes a wide short chart (14 x 4)
#dlt line : plt.plot(time, error, linewidth=0.8) #draws the errors as a thin line: time on x & errors on y
smooth = pd.Series(error).ewm(span=105).mean() #puts the errors in a pandas list, bcs ewm is a pandas function. sets the 2% & 98%: 2 ÷ (105 + 1) ≈ 0.02
plt.plot(time, smooth, linewidth=0.8)

#goes through P-1's real 3 faults copied from the csv
for start, end in [[2149, 2349], [3539, 3779], [4536, 4844]]:
    plt.axvspan(start, end, color="red", alpha=0.3)

plt.title("P-1 prediction error (red = real faults)") #chart's title
plt.xlabel("time step") #label under x axis
plt.ylabel("error")
plt.show() #open the chart window