# RideSense AI

**Intelligent Bike Sharing Analytics & Rider Prediction**

A local Streamlit application for exploring Chicago Divvy trips and estimating rider type after a ride ends. It reads the original experiment export without training or changing the models.

## Quick start

```powershell
git clone https://github.com/yassinahmedtammam-hue/RideSense-AI.git
cd RideSense-AI
.\run_windows.bat
```

The repository includes the trained models, notebook, evaluation tables and saved analytics. Without the large CSV, Overview uses full-summer aggregates, Data Analytics shows the original development plots and Dataset Explorer displays saved quality reports. Predictions, neural activations, explanations and evaluation work locally. For interactive filters, maps and row exports, place the original 1,500,000-row sample named **Divvy_1500000.csv** alongside **app.py** and refresh. The monthly Divvy archives are larger than the notebook sample.

## Models

The experiment compares logistic regression, a decision tree, a random forest and shallow and deep neural networks. The shallow network has one 32-unit hidden layer. The deep network maps eight standardized inputs through 64, 32 and 16 ReLU units to a single sigmoid output. Its 3,201 trainable parameters were optimized using Adam and binary cross-entropy with batches of up to 1,024 trips.

## Start on Windows

Double-click **run_windows.bat** in this folder. Open the local URL printed in the terminal. Leave that terminal running for the demonstration. Press Ctrl+C to stop it.

The launcher reuses the local environment, checks pinned versions and installs missing or mismatched packages. A fresh setup needs 64-bit Python 3.12 and internet access to PyPI. TensorFlow is a large download. GPU setup is unnecessary.

### PowerShell with this project's prepared environment

```powershell
Set-Location "$HOME\Desktop\RideSense-AI"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To choose a specific free port, append `--server.port 8517`. If an instance is already running on that port, open its URL or choose another port.

### PowerShell on a new machine

Run from the project root with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run both pip and Streamlit with `.\.venv\Scripts\python.exe` directly. Keep the local environment on the machine where it was created.

## Files and configuration

| Location | Purpose |
| --- | --- |
| `app.py` | Navigation, presentation sequence and local resource status |
| `components/`, `assets/` | Reusable controls, Plotly helpers, styling, bicycle art and network schematic |
| `views/` | Ten pages, loaded on demand |
| `services/` | Data preparation, feature validation, fitted model inference and sensitivity |
| `config/team.json` | Optional university and course strings and a list of member names |
| `Divvy_1500000.csv` | Local trip sample for charts and the dataset explorer |
| `RideSense_Results/` | Unmodified export containing the model files, schema, metrics and figures |
| `RideSense_Complete.ipynb` | Original experiment methodology |
| `tests/` | Pytest integrity checks and Streamlit AppTest interactions |

Keep the entire original results directory alongside the app. If using the ZIP on a new machine, extract its contents directly into `RideSense_Results`. Check that `RideSense_Results/schema.json` exists. Only use trusted model exports. Joblib deserialization can execute code.

## Presentation guide

Enable **Presentation Mode** in the sidebar and use **Next** and **Previous**.

1. **Overview** shows cleaned trip counts, rider mix, peak demand and a map. The raw count is labeled separately.
2. **Data Analytics** starts with development trips. Explore weekday patterns or compare the duration distributions. Use full summer only for retrospective description.
3. **Model Comparison** ranks candidates by mean macro F1 across three forward folds. Review variation, tuning and measured runtime.
4. **Deep Learning** lets you select a layer, run a trip and inspect its actual activations. The moving signals are illustrative.
5. **AI Prediction** offers four example trips. Compare both models, save the result to session history and download CSV or HTML. **Explore Demo** from the overview jumps to a real Sunday electric ride inference using the forest.
6. **Explainable AI** rebuilds all dependent features after changing one field. Permutation importance measures global reliance. Local sensitivity describes score changes without establishing causation.
7. **Model Evaluation** compares the frozen forest against always predicting Member, with August errors, reliability and the original ROC figure.

Outside the guide, **Geographic Intelligence** shows station counts, trip density and destination cells. **Dataset Explorer** searches a chosen column, sorts all matches, paginates and exports selected fields. **About Project** explains the workflow and displays any configured team details.

## Data and experiment boundaries

The [Divvy system data](https://divvybikes.com/system-data) sample contains 500,000 rides per month for June, July and August 2024. See the [Divvy Data License Agreement](https://divvybikes.com/data-license-agreement). Equal sampling changes the apparent monthly traffic mix. An individual may contribute many trips. No rider identifiers are available.

- The source has 1,500,000 trips. Cleaning excludes 2,269 trips longer than 24 hours. Missing optional stations and coordinates do not disqualify a trip.
- Development includes 998,424 rides ending before August 1. The holdout has 499,188 rides starting on or after that date. The 119 cutoff crossings remain in the descriptive totals.
- Candidate selection used a fixed 60,000-trip development sample. The tuned Random Forest scored 0.5978 mean validation macro F1. The deep network scored 0.5909. Only these two have saved inference artifacts.
- Only the forest received final holdout metrics. Its August accuracy was 64.40%, macro F1 was 0.6056 and ROC-AUC was 0.6753. Missed casual trips limit its use for estimating group sizes. Evaluate other seasons before generalizing.
- The four inputs are duration in (0, 1440] minutes, integer starting hour 0–23, English weekday and Classic or Electric bike. The model receives eight float32 features in schema order. The forest pipeline includes scaling. Deep inference applies the exported neural scaler once. Member is positive at scores of 0.50 or higher. Outputs are uncalibrated.
- Training history comes from the 12-epoch deep refit. The validation loss figure uses the final fold’s internal stopping set. The export supplies no validation history for the full refit.

## Testing and troubleshooting

```powershell
.\run_windows.bat --check
.\.venv\Scripts\python.exe -m pytest -q
```

The full suite requires the supplied files. It loads TensorFlow, checks the export against the original prediction functions, exercises pages and controls and scores the complete August holdout. Tests do not retrain models.

- **Slow first load** — Parsing the 306 MB dataset and importing TensorFlow can each take several seconds. Open the overview and run both models once before presenting. Resources are cached in memory. The sidebar distinguishes files on disk from loaded resources.
- **Missing CSV** — Restore the original filename next to the app. Prediction and evaluation remain available from the export.
- **Missing model or incompatible version** — Restore the matching original export. Check `run_windows.bat --check`. If the base Python moved, rename the old environment folder and rerun the launcher with Python 3.12 available.
- **Blank map** — CARTO tiles need a network connection and the interactive map needs WebGL. Select Offline for a local longitude and latitude plot. Tile requests use the map viewport. The app does not upload trip rows or prediction inputs.
- **Large download** — Prepare CSV explicitly. Writing is batched, but Streamlit keeps the completed download in memory. Narrow filters or reduce exported columns if needed.
- **Resource changes** — Restart after replacing the export. A browser refresh starts a new session and clears its history. The custom design uses a fixed dark palette.

## Deployment boundary

The default server binds to loopback. The raw CSV, ZIPs and virtual environment are ignored by Git. Deploy with Python 3.12 and app.py as the entry point. Override the server address and port as required by the host. Allow enough memory for TensorFlow. Keep the raw CSV private and review dataset redistribution terms before enabling downloads. No external backend or paid API key is required.
