# School Attendance AI/ML Project

The project predicts whether a district/student group may need attendance support. It also includes a simple Streamlit dashboard so the model can be tested through an easy-to-read web interface.





## What the Project Does

`main.py` runs the machine learning lifecycle:

1. Loads the school attendance dataset.
2. Cleans missing and inconsistent values.
3. Creates the target column `attendance_support_risk`.
4. Normalizes numeric fields.
5. Uses KMeans clustering to categorize attendance patterns.
6. Trains a Logistic Regression model.
7. Evaluates the model.
8. Saves the model and output reports.

`streamlit_app.py` is the easy-to-read deployment interface. It lets a user:

1. Enter attendance information.
2. Click a button to get a prediction.
3. View risk probability and support recommendation.
4. Review model performance.
5. Review cluster summaries.
6. Download the risk report.

## How to Run in VSCode

### 1. Open the folder in VSCode

Open `school_attendance_streamlit_project`.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Mac/Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install packages

```bash
pip install -r requirements.txt
```

### 5. Train or retrain the model

```bash
python main.py
```

This creates or refreshes:

```text
models/attendance_model.joblib
reports/metrics.json
reports/cluster_summary.csv
reports/risk_predictions.csv
```

### 6. Open the visual app

```bash
streamlit run streamlit_app.py
```

Streamlit should automatically open in your browser. If it does not, open:

```text
http://localhost:8501
```

---

### Data Cleaning

The data was cleaned using the following steps:

1. Column names were standardized to lowercase with underscores.
2. Missing category values were replaced with `All Students`.
3. Missing student group and district values were replaced with `Unknown`.
4. Numeric columns were converted to numeric data types.
5. Missing numeric values were filled with the median value of each column.
6. A binary target variable was created called `attendance_support_risk`.

The target variable was defined as:

```text
attendance_support_risk = 1 if 2021-2022 attendance rate is below 90%
or if attendance declined by 5 or more percentage points from 2019-2020 to 2021-2022.
```

Otherwise, the value is:

```text
attendance_support_risk = 0
```

### Data Normalization

Numeric values were normalized using `StandardScaler`. This places numeric fields on a common scale so that larger fields, such as student count, do not dominate smaller fields, such as attendance rate.

The normalized fields included:

```text
student_count_2020
attendance_rate_2020
student_count_2019
attendance_rate_2019
```

### Data Categorization and Clustering

K-Means clustering was used to categorize attendance patterns. The clustering model used three attendance-rate fields:

```text
attendance_rate_2019
attendance_rate_2020
attendance_rate_2021
```

The project uses three clusters. These clusters represent attendance pattern groups, such as stronger attendance, moderate attendance, and weaker attendance. The cluster results are saved in:

```text
reports/cluster_summary.csv
```

---