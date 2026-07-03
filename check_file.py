import os

print("Current folder:", os.getcwd())

with open("SMSSpamCollection", "r", encoding="utf-8", errors="ignore") as f:
    for i in range(5):
        print(repr(f.readline()))