import ast
import numpy as np
import pandas as pd
from detect import find_faults, is_hit

labels = pd.read_csv("data/labeled_anomalies.csv").drop_duplicates("chan_id")

tp = 0
fp = 0
fn = 0
for channel, text in zip(labels["chan_id"], labels["anomaly_sequences"]):
    real = ast.literal_eval(text)
    error = np.load(f"all_errors/{channel}.npy")
    found = find_faults(error)

    hits = 0
    for fault in real:
        if is_hit(fault, found):
            hits = hits + 1
    false_alarms = 0
    for fault in found:
        if not is_hit(fault, real):
            false_alarms = false_alarms + 1

    tp = tp + hits
    fn = fn + len(real) - hits
    fp = fp + false_alarms
    print(channel, "real:", len(real), "found:", hits, "false alarms:", false_alarms)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print("TP:", tp, "FP:", fp, "FN:", fn)
print("precision:", round(precision, 2))
print("recall:", round(recall, 2))
print("F1:", round(f1, 2))