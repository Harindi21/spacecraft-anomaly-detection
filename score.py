import numpy as np

real = [[2149, 2349], [3539, 3779], [4536, 4844]] #the 3 real faults in the test file (from the CSV)
found = np.load("p1_faults.npy") #the faults the model found (saved by threshold.py)


def is_hit(fault, others): #makes a function. fault = one [start, end], others = a list of [start, end]. to answer does this one fault overlap any fault in others?
    for other in others:
        if fault[0] <= other[1] and fault[1] >= other[0]: #overlap test: fault starts before other ends, and fault ends after other starts
            return True #they overlap → it's a hit
    return False #not a hit


tp = 0
fn = 0
for fault in real:
    if is_hit(fault, found):
        tp = tp + 1 #the model found it → TP
    else:
        fn = fn + 1

fp = 0
for fault in found:
    if not is_hit(fault, real): #it overlaps no real fault → false alarm → FP
        fp = fp + 1

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print("TP:", tp, "FP:", fp, "FN:", fn)
print("precision:", round(precision, 2))
print("recall:", round(recall, 2))
print("F1:", round(f1, 2))