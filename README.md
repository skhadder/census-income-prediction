# Census Income Prediction

Predicts whether a person earns more than $50,000 a year from 1994 U.S. Census data, and compares a tuned logistic regression with a neural network.

This was my capstone for the Machine Learning Foundations certificate (Cornell Tech, Break Through Tech AI Program).

## Results

Scores on a held-out test set of 8,135 people:

| Model | Accuracy | F1 score |
|---|---|---|
| Logistic regression, baseline | 85.3% | 0.668 |
| **Logistic regression, tuned** | 80.6% | **0.681** |
| Neural network (Keras) | **85.7%** | 0.660 |

About 76% of people in the data earn $50K or less, so a model can look accurate while missing many of the higher earners. That's why I tuned for F1 and recommended the logistic regression. It also trains faster and is easier to explain.

## What I did

- Explored 32,561 records and handled missing values, duplicates and class imbalance
- Removed race, sex and native country so the model wouldn't use them directly
- Tuned logistic regression with a 5-fold grid search
- Built a neural network with three hidden layers and checked its training curves for overfitting
- Compared both models on performance, training time and how easy they are to explain

## Limits

Other features, like occupation and marital status, can still stand in for the ones I removed. I haven't measured error rates across demographic groups yet, and that's the first thing I'd do next. This is a learning project and shouldn't be used to make real decisions about people.

## Run it

```
pip install pandas scikit-learn tensorflow matplotlib seaborn jupyter
jupyter notebook census_income_prediction.ipynb
```

The notebook reads `data_capstone/censusData.csv`. Neural network results will vary slightly between runs.

## Built with

Python, pandas, scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn
