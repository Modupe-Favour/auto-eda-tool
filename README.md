# 🗃️ Automated Data Analysis & Reporting Tool

A Streamlit web app that instantly generates a full EDA report
from any uploaded CSV file — no coding required.

## 🔗 Live Demo
[Click here to view the live app](https://auto-eda-tool-jh2rtugiahqth3pa9j4qct.streamlit.app/)

## 📌 Project Overview
During my freelance work, I often spent the first 2–3 hours of
every project doing the same EDA tasks. I built this tool to
automate that process entirely. It now handles all standard EDA
in seconds, letting me focus on insights rather than setup.

## ✨ Features
- **Dataset Overview** — rows, columns, memory, duplicates
- **Missing Value Analysis** — counts, percentages, heatmap
- **Summary Statistics** — mean, std, min, max, quartiles
- **Distribution Plots** — histograms with KDE for every numeric column
- **Correlation Heatmap** — interactive Plotly heatmap
- **Outlier Detection** — IQR-based analysis with boxplots
- **Categorical Analysis** — value counts for all text columns
- **Downloadable Reports** — HTML report, summary stats CSV

## 🛠️ Tools & Technologies
| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Data Analysis | Pandas, NumPy |
| Visualisation | Plotly, Seaborn |
| Web App | Streamlit |
| IDE | VS Code |

## 🚀 How to Run Locally
```bash
git clone https://github.com/YOUR_USERNAME/auto-eda-tool.git
cd auto-eda-tool
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project Structure
```
auto-eda-tool/
├── Sample_Data/        # Sample datasets for testing
├── Notebook/           # EDA development notebook
├── app.py              # Streamlit web app
├── eda_engine.py       # EDA analysis functions
├── requirements.txt
└── README.md
```

## 💼 Use Case
Built to speed up the exploratory phase of freelance data science
projects. Upload any dataset — sales data, customer records,
survey results — and get an instant professional report ready
to share with clients.
