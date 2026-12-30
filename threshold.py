import numpy as np
import pandas as pd #e use it for smoothing
import matplotlib.pyplot as plt

# find_groups function takes the fault readings and joins the close ones into faults.
def find_groups(fault_times): #fault_times is the list of fault readings we give it
    groups = []
    start = end = fault_times[0] #the first fault starts and ends at the first fault reading
    for t in fault_times[1:]:
        if t - end <= 200: #is the new dot close to the fault we are building?
            end = t #yes it is the same fault so the fault now ends at t
        else: #no it is far away
            groups.append([start - 100, end + 100]) #make each falut 100 steps longer at the start and 100 steps longer at the end
            start = end = t #starts a new falut at t
    groups.append([start - 100, end + 100]) #saves the last faluts the loop ended before saving it
    return groups

#prepare the numbers
error = np.load("p1_error10.npy") #opens the 8,255 errors saved by forecast10.py
time = np.arange(250, 250 + len(error))
smooth = pd.Series(error).ewm(span=105).mean() #smooths the errors (2% new error, 98% previous value)
smooth[:250] = smooth[:500].mean() #replaces the first 250 values with a normal average

mean = smooth.mean()
std = smooth.std()
high = mean + 3 * std
# low = mean - 3 * std
best_score = 0 #we have no score yet, so we start from 0 
for z in np.arange(2.5, 12, 0.5): #tries z = 2.5, 3, 3.5, ... one by one
    limit = mean - z * std
    found = smooth < limit #True for each reading below the limit, False for the others
    if found.sum() == 0: #is nothing below the limit?
        break
    normal = smooth[~found] #keeps only the readings that are not below the limit
    drop = abs(mean - normal.mean()) / mean + (std - normal.std()) / std
    groups = find_groups(time[found])
    readings = sum(end - start for start, end in groups)
    score = drop / (len(groups) ** 2 + readings)
    print("z:", z, "faults:", len(groups), "score:", round(score, 5))
    if score > best_score:
        best_score = score
        best_z = z

low = mean - best_z * std
print("best z:", best_z)

print("high limit:", high)
print("low limit:", low)

is_fault = (smooth > high) | (smooth < low) #True if a reading is above the high limit or below the low limit
print("fault readings found:", is_fault.sum()) #is_fault.sum() = counts the True values: 206

groups = find_groups(time[is_fault]) #joins the 206 readings into 1 fault
for start, end in groups:
    print("fault from", start, "to", end)

np.save("p1_faults.npy", groups) #save faults

plt.figure(figsize=(14, 4)) #makes a wide, short chart
plt.plot(time, smooth, linewidth=0.8) #draws the smoothed errors (blue line)
plt.axhline(high, color="green") #draws the 2 limits (green lines)
plt.axhline(low, color="green")
plt.scatter(time[is_fault], smooth[is_fault], color="black", s=8) #draws a black dot on each fault reading

for start, end in [[2149, 2349], [3539, 3779], [4536, 4844]]:
    plt.axvspan(start, end, color="red", alpha=0.3) #colors the 3 real faults from the CSV

for start, end in groups:
    plt.axvspan(start, end, color="blue", alpha=0.2) #colors the faults our code found

plt.title("P-1 threshold (black = faults the code found)")
plt.show()