# COVID-19 Tweets Sentiment Analysis

Sentiment analysis (Negative / Neutral / Positive) on COVID-19 tweets using three models:

- Simple RNN (baseline)
- BiLSTM
- DistilBERT (fine-tuned with Hugging Face)

The trained models are deployed in a small Streamlit app.

## Dataset

COVID-19 NLP Text Classification (`Corona_NLP_train.csv`, `Corona_NLP_test.csv`).
Load it with `encoding="ISO-8859-1"`. The 5 original classes are merged into 3
(Extremely Negative + Negative -> Negative, Extremely Positive + Positive -> Positive).

## Project structure

```
.
├── sentiment_analysis.ipynb   # data exploration, preprocessing, training, evaluation, saving
├── app.py                     # Streamlit app
├── requirements.txt
├── README.md
├── Corona_NLP_train.csv       # put the dataset files here
├── Corona_NLP_test.csv
└── saved_models/              # created by the notebook
    ├── rnn_model.keras
    ├── lstm_model.keras
    ├── keras_tokenizer.pkl
    ├── label_encoder.pkl
    ├── sequence_config.json
    └── bert_sentiment_model/
```

## How to run

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

2. Open `sentiment_analysis.ipynb` and run all cells. A GPU is recommended
   (Google Colab / Kaggle) because DistilBERT is slow on CPU.
   At the end, the notebook creates the `saved_models/` folder.

3. Put `saved_models/` in the same folder as `app.py` and run:

   ```
   streamlit run app.py
   ```

## How the app works

| Model | Pipeline |
|---|---|
| LSTM / RNN | text -> cleaning -> Keras tokenizer -> padding -> model |
| DistilBERT | text -> light cleaning -> DistilBERT tokenizer -> model |

TF-IDF is not used for RNN, LSTM or BERT.

The app shows the predicted sentiment, the confidence, and the probability of each class.

## Results

Evaluated on the 20% stratified validation split (weighted averages).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Simple RNN | 0.7591 | 0.7583 | 0.7591 | 0.7576 |
| BiLSTM | 0.8440 | 0.8439 | 0.8440 | 0.8435 |
| DistilBERT | 0.9105 | 0.9114 | 0.9105 | 0.9097 |

DistilBERT performed best, followed by BiLSTM, and the Simple RNN was the weakest.

## Screenshot

https://github.com/MoElsool/NLP_corona/blob/main/screenshot/Screenshot%202026-12-03%20234758.png