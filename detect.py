import numpy as np
import pandas as pd


def find_groups(fault_times):
    groups = []
    if len(fault_times) == 0:
        return groups
    start = end = fault_times[0]
    for t in fault_times[1:]:
        if t - end <= 200:
            end = t
        else:
            groups.append([start - 100, end + 100])
            start = end = t
    groups.append([start - 100, end + 100])
    return groups


def find_faults(error):
    time = np.arange(250, 250 + len(error))
    smooth = pd.Series(error).ewm(span=105).mean()
    smooth[:250] = smooth[:500].mean()
    mean = smooth.mean()
    std = smooth.std()

    best_score = 0
    best_z = 12
    for z in np.arange(2.5, 12, 0.5):
        found = smooth < mean - z * std
        if found.sum() == 0:
            break
        normal = smooth[~found]
        drop = abs(mean - normal.mean()) / mean + (std - normal.std()) / std
        groups = find_groups(time[found])
        readings = sum(end - start for start, end in groups)
        score = drop / (len(groups) ** 2 + readings)
        if score > best_score:
            best_score = score
            best_z = z

    high = mean + 3 * std
    low = mean - best_z * std
    is_fault = (smooth > high) | (smooth < low)
    return find_groups(time[is_fault])


def is_hit(fault, others):
    for other in others:
        if fault[0] <= other[1] and fault[1] >= other[0]:
            return True
    return False