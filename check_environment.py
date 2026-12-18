import sys
import sklearn
import numpy
import pandas
import joblib

print("=" * 60)
print("Python Environment Information")
print("=" * 60)

print("Python:", sys.version)
print("Executable:", sys.executable)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Joblib:", joblib.__version__)

print("=" * 60)
print("Environment check completed successfully.")