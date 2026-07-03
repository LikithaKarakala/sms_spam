import pandas as pd

df = pd.read_csv(
    r"C:\Users\KARAKALA LIKITHA\OneDrive\เอกสาร\Downloads\sms+spam+collection (1)\SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print(df.shape)
print(df.head())