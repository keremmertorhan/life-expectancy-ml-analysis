# Life Expectancy Analysis & Linear Regression

This project explores the factors affecting life expectancy across different countries using Python. It includes data cleaning, exploratory data analysis (EDA), data visualization, and a Linear Regression model to predict life expectancy based on socio-economic and health-related factors.

---

## 📊 Project Overview

| Item | Detail |
|---|---|
| **Goal** | Predict life expectancy using socio-economic factors |
| **Algorithm** | Linear Regression (scikit-learn) |
| **Dataset** | WHO Life Expectancy dataset (data.csv) |
| **Language** | Python 100% |

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| **Python** | Core programming language |
| **Pandas** | Data loading, cleaning, and manipulation |
| **NumPy** | Mathematical operations and array handling |
| **Matplotlib** | Data visualization (histograms, scatter plots) |
| **Scikit-learn** | Linear Regression modeling, train/test split, evaluation metrics |

---

## ✨ Key Features

- **Data Cleaning** — Handles missing values by dropping empty target rows and filling numeric nulls with column means
- **Exploratory Data Analysis (EDA)** — Distribution histogram, top/bottom countries by life expectancy, correlation analysis
- **Feature Selection** — Automatically selects the most correlated features with the target variable
- **Model Training** — Linear Regression with StandardScaler normalization
- **Model Evaluation** — R² Score, MAE, MSE, RMSE metrics
- **Visualizations** — EDA chart and Actual vs Predicted scatter plot, both saved as PNG files

---

## 📈 Output

After running `main.py`, two charts are generated:

- `eda_output.png` — Life expectancy distribution + top correlated features
- `prediction_output.png` — Actual vs Predicted values scatter plot

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/keremmertorhan/life-expectancy-ml-analysis.git
cd life-expectancy-ml-analysis

# Install dependencies
pip install -r requirements.txt

# Run the analysis
python main.py
```

---

## 📁 Project Structure

```
life-expectancy-ml-analysis/
│
├── main.py              # Main analysis and model training script
├── data.csv             # WHO Life Expectancy dataset
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

