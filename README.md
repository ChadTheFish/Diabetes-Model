# Diabetes, explained

A small website about diabetes, with a model that estimates the chance that someone has been diagnosed with it.

This is a student project. It isn't a medical tool, so if you're worried, ask a doctor for a blood test.

## The website

- `index.html`: how diabetes works, and the different types
- `risks.html`: who is more likely to get it, signs, and blood tests
- `help.html`: how to help someone who has it
- `model.html`: try the model

Open `index.html` in a browser to see it. The model runs in the browser, and nothing you type is sent anywhere.

## The model

It's a logistic regression written in plain Python, with no extra libraries. The measurements are scaled first, because glucose is in the hundreds and other values are much smaller.

There is one model for women, one for men and one for both. Each was trained on 80% of the people and tested on the other 20%:

| Model | People tested | Accuracy | Diagnosed people it caught | AUC |
|---|---|---|---|---|
| Women | 657 | 86.1% | 68 of 83 | 0.914 |
| Men | 717 | 83.5% | 61 of 88 | 0.877 |
| Both | 1,374 | 86.1% | 127 of 171 | 0.894 |

Accuracy alone is misleading here. Always answering "no diabetes" would score about 87 to 88%, but it would miss everyone who has it. The model uses a low cutoff (18%) so that it misses fewer people, which also means more false alarms.

It estimates who already has a diagnosis. It can't say who will get diabetes later.

## Run the code

You need Python 3.

```
python nhanes_model.py             # pick women, men or both and see the scores
python nhanes_model.py --predict   # type in one person's values
python export_web.py               # retrain and update model.html
```

`diabetes_model.py` is an earlier version that uses the Pima data. The newer model reuses its code.

## Data

- `data/nhanes.csv`: 6,869 adults aged 21 and over from the CDC's [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) survey, 2005 to 2010. Pregnant women were left out. `nhanes_data.py` made this table from the original CDC files, which aren't included because they're large.
- `data/diabetes.csv`: the Pima Indians Diabetes dataset, 768 women aged 21 and over.

The sources for the health information are linked on each page.
