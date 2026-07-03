import pandas as pd

# load dataset
df = pd.read_csv("SMSSpamCollection", sep="\t", names=["label", "message"])

# convert to CSV
df.to_csv("spam.csv", index=False)

print("CSV created successfully!")