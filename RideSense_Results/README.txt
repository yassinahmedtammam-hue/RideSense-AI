RideSense AI | Python 3.12.16
Extract the ZIP into one directory and open a terminal there.
Use a fresh environment with the same Python major and minor version.
Install the libraries with python -m pip install -r requirements.txt
Run python predict.py to test a Sunday electric trip.
Edit the example in predict.py to try another completed trip.
Inputs are duration in minutes, hour from 0 to 23, English weekday, and Classic or Electric.
The selected model is Forest (tuned). Use schema.json for feature order.
The deep network consumes scaled features from neural_scaler.joblib.
Trust only model files from known sources.
Data source https://divvybikes.com/system-data
License https://divvybikes.com/data-license-agreement
