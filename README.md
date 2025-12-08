# Emergency Vehicle Classification - Can Emergency Vehicles Be Accurately Classified Using Image Learning?
#### By Huyen Huynh
#### A Case Study For DS 4002 Fall 2025

This project explores how public sentiment on X (formerly Twitter) can be used to predict stock price movements. By combining **natural language processing (NLP)** and **financial market data**, the project seeks to quantify the relationship between investor opinions and next-day stock performance.

**Goal Statement:** Build a supervised machine learning model that predicts end-of-day stock trends based on tweets from the prior day, targeting an accuracy of **at least 85%**.

**Research Question:** Can NLP of tweets containing stock ticker symbols (e.g., `$AAPL`) be used to forecast next-day market performance?

## Software and Platform Information
**Programming Language:** Python 3.10+  
**Primary Platform:** Windows and macOS (reproducible on Linux)  

### Core Libraries and Packages
- `pandas` — data manipulation and cleaning  
- `numpy` — numerical operations  
- `matplotlib`, `seaborn` — data visualization  
- `vaderSentiment` — sentiment analysis tool  
- `yfinance` — financial data collection  
- `requests`, `json` — API calls and response parsing  
- `scikit-learn` — supervised learning and model evaluation  


### Installation
All dependencies can be installed by running:

```bash
pip install -r requirements.txt
```

## Repository Structure
```
ds-4002-cs
|
├── DATA/
│   ├── APPL/
│   │   ├── APPL_market_clean.csv
│   │   ├── APPL_market_raw.csv
│   │   ├── APPL_sentiment.csv
│   │   ├── APPL_tweets_clean.csv
│   │   └── APPL_tweets_raw.csv
│   └── AMZN/
│       ├── AMZN_market_clean.csv
│       ├── AMZN_market_raw.csv
│       ├── AMZN_sentiment.csv
│       ├── AMZN_tweets_clean.csv
│       └── AMZN_tweets_raw.csv
|
├── OUTPUT/
│   ├── APPL/
│   │   ├── APPL_best_model.joblib
│   │   ├── APPL_confusion_matrix.png
│   │   ├── APPL_model_metadata.json
│   │   ├── APPL_pred_vs_actual.png
|   |   ├── APPL_predictions.csv
│   │   └── APPL_scaler.joblib
│   └── AMZN/
│       ├── AMZN_best_model.joblib
│       ├── AMZN_confusion_matrix.png
│       ├── AMZN_model_metadata.json
│       ├── AMZN_pred_vs_actual.png
|       ├── AMZN_predictions.csv
│       └── AMZN_scaler.joblib
|
├── REFERENCE MATERIALS/
│   ├── nlp.pdf
│   └── twitter_sentiment.pdf
|
├── SCRIPTS/
│   ├── cleaning_eda.ipynb
│   ├── sentiment_analysis.ipynb
│   ├── stock_data_retrieval.ipynb
│   ├── stock_prediction.ipynb
│   └── twitter_data_retrieval.ipynb
|
├── DS 4002 CS Hook.pdf
├── DS 4002 CS Rubrics.pdf
├── README.md
└── requirements.txt
```

### Additional Documents

The hook (`DS 4002 CS Hook.pdf`) provides an overview of the case study, background information, and the motivation behind the case study. The rubric (`DS 4002 CS Rubric.pdf`) outlines the formatting, submission requirements, and final deliverables for this assignment. Both documents should be referenced throughout the completion of the case study to help achieve success.

## Steps To Reproduce

### Step 1: Clone the Repository
```bash
git clone https://github.com/huyenvhuynh/ds-4002-cs/tree/main
cd ds-4002-cs
```

### Step 2: Install Dependencies
Ensure Python 3.10+ is installed, then run:
```bash
pip install -r requirements.txt
```

### Step 3: Collect Data

**NOTE**: We recommend you to use the provided data in the `data` folder.`twitterapi.io` requires you to use an API key, and this process will cost you both money and time (it took us over three hours to get the raw twitter data for each stock).

If you still wish to proceed, create a `.env` file inside `scripts` and set `TWITTERAPI_API_KEY` to your API key. Run the data retrieval notebooks that pulls stock price data and tweet data via APIs:
- `stock_data_retrieval.ipynb` uses `yfinance` to fetch daily stock prices.
- `twitter_data_retrieval.ipynb` uses `twitterapi.io` to retrieve tweets containing ticker symbols (e.g., `$AAPL`).

In the configuration file, you can set which stocks you want to retrieve data from. Adjust as desired.

### Step 4: Clean and Prepare Data
Run all cells in `scripts/cleaning_eda.ipynb` for each stock (update `ticker` variable for each iteration).

This prepares data for sentiment analysis, removing irrelevant columns and non-English tweets.

### Step 5: Conduct Sentiment Analysis
Run all cells in `scripts/sentiment_analysis.ipynb` for each stock (update `ticker` variable for each iteration).

Uses the VADER package to compute positive, negative, and neutral sentiment scores for each tweet, then aggregates them into a daily sentiment score per stock. Also saves the closing, next opening, and difference of the stock price during this period.

### Step 6: Train and Evaluate Models
Run all cells in `scripts/stock_prediction.ipynb` for each stock (update `stock` variable for each iteration).
- Builds supervised learning models (Logistic Regression, Random Forest, Gradient Boosting, etc.)
- Evaluates models using accuracy, precision, recall, and F1 score
- Saves the best-performing model, final dataset, and relevant plots in the `output/` folder (see folder hierarchy above).