import joblib
import pandas as pd

model = joblib.load("model.pkl")

nwe_data=pd.DataFrame({
    "hours" :[9]
})

result = model.predict(nwe_data)

print("Predicted Marks:",result[0])