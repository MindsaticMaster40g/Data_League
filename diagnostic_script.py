import sys
import joblib
import pandas as pd

print(f"Executable: {sys.executable}")
print(f"Python Version: {sys.version}")
print(f"Path: {sys.path}")
print(f"Joblib Version: {joblib.__version__}")
print(f"Pandas Version: {pd.__version__}")
