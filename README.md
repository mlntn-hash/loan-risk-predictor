# Loan Default Risk Predictor

This project predicts the probability that a borrower will default on a 
mortgage loan, based on their financial profile — helping to identify which 
applicants are low-risk and which should be reviewed more carefully.

## Why this task (Motivation)

Predicting default risk is important for business because it helps protect 
the company from future financial losses — identifying in advance which 
borrowers have a high probability of failing to repay the loan.

## Data

1000 synthetic loan applications were generated, each described by 8 
features: credit_score, annual_income, loan_amount, dti, ltv, 
employment_years, has_bankruptcy, num_late_payments_2y. The default rate 
in the dataset is 12-13%.

Synthetic data was used because real financial data of clients (privacy, 
NDA) is not available for a sample project.

The probability of default was generated through a deliberately constructed 
logistic formula, where the influence of each factor (credit_score, dti, 
ltv, bankruptcy, late_payments) on risk was defined in advance. This made 
it possible to check whether a model trained on this data would discover 
those same relationships on its own. It did — the model's coefficients 
align logically with the underlying formula (lower credit_score, higher 
DTI/LTV, bankruptcy, and late payments all increase the predicted risk).

**Limitation:** annual_income and loan_amount showed weak/illogical 
coefficients due to multicollinearity — loan_amount was calculated as 
annual_income multiplied by a factor, so these two features are strongly 
correlated. This doesn't affect the overall model quality (AUC), but makes 
interpreting these two coefficients individually unreliable.

## Approach / Pipeline

1. Dataset generation
2. Stratified train/test split (due to class imbalance — 13%/87%)
3. Feature scaling (StandardScaler)
4. Training Logistic Regression with class_weight="balanced"
5. Evaluation through metrics and a confusion matrix
6. Visualization (confusion matrix, ROC curve)

Because of the class imbalance and a baseline accuracy of 86.8% (achieved 
simply by always predicting "no default"), plain accuracy is a misleading 
metric here. Instead, the focus is on ROC-AUC (how well the model separates 
the classes overall) and recall specifically for the default class (how 
well the model catches genuinely risky clients).

## Results

Accuracy: 0.825 | ROC-AUC: 0.918

Recall for default: 0.72 — the model identifies 72% of genuinely risky 
clients.
Precision for default: 0.39 — only 39% of the model's "alerts" are 
confirmed (61% false alarms).

The model deliberately trades accuracy for better risk detection: it more 
often falsely flags reliable clients, but in return misses fewer genuinely 
risky ones. For a business, this is usually the more favorable trade-off — 
the company reviews more clients (including some reliable ones that ended 
up flagged by chance), but is far less likely to approve a loan for 
someone who won't repay it.

![Confusion Matrix](output/confusion_matrix.png)

![ROC Curve](output/roc_curve.png)

## How to run

```bash
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
```

## Future improvements

- Collect real (anonymized) data instead of synthetic
- Address multicollinearity between annual_income and loan_amount 
  (e.g. use only one of them, or rely on LTV instead of both)
- Try other models (Random Forest, Gradient Boosting) and compare results
- Tune the classification threshold based on a specific business metric 
  (cost of a missed risk vs. cost of a false alarm)

# Loan Default Risk Predictor

Проєкт передбачає ймовірність того, що позичальник не виплатить mortgage-кредит, 
на основі його фінансових показників — допомагає визначити, кому можна видавати 
кредит з низьким ризиком, а кого варто перевірити додатково.

## Чому ця задача (Motivation)

Прогноз ризику дефолту важливий для бізнесу, бо допомагає застерегти компанію 
від майбутніх фінансових втрат — заздалегідь визначити позичальників з високою 
ймовірністю не виплатити кредит.

## Дані

Згенеровано 1000 синтетичних заявок на кредит, кожна описана 8 фічами: 
credit_score, annual_income, loan_amount, dti, ltv, employment_years, 
has_bankruptcy, num_late_payments_2y. Частка дефолтів у датасеті — 12-13%.

Синтетичні дані використано через неможливість отримати реальні фінансові дані 
клієнтів (приватність, NDA) для проєкту-прикладу.

Ймовірність дефолту згенерована через свідомо побудовану логістичну формулу, 
де наперед визначено, як кожен фактор (credit_score, dti, ltv, bankruptcy, 
late_payments) впливає на ризик. Це дозволило перевірити: чи модель, навчена 
на цих даних, сама "знаходить" ті самі залежності. Вона дійсно їх знайшла — 
коефіцієнти моделі логічно узгоджуються із закладеною формулою (нижчий 
credit_score, вищий DTI/LTV, банкрутство і пізні платежі — все підвищує 
прогнозований ризик).

**Обмеження:** annual_income і loan_amount показали нелогічні/слабкі 
коефіцієнти через мультиколінеарність — loan_amount розраховувався як 
annual_income, помножений на коефіцієнт, тому ці дві фічі сильно корелюють. 
Це не впливає на загальну якість моделі (AUC), але робить інтерпретацію 
саме цих двох коефіцієнтів окремо ненадійною.

## Підхід / Pipeline

1. Генерація датасету
2. Stratified train/test split (через дисбаланс класів — 13%/87%)
3. Масштабування фіч (StandardScaler)
4. Навчання Logistic Regression з class_weight="balanced"
5. Оцінка через метрики та confusion matrix
6. Візуалізація (confusion matrix, ROC curve)

Через дисбаланс класів і baseline accuracy 86.8% (просто завжди передбачаючи 
"немає дефолту") — звичайна accuracy тут оманлива метрика. Тому орієнтуємось 
на ROC-AUC (наскільки модель розрізняє класи загалом) і recall саме для класу 
default (наскільки добре модель знаходить реальних ризикованих клієнтів).

## Результати

Accuracy: 0.825 | ROC-AUC: 0.918

Recall для default: 0.72 — модель знаходить 72% реальних ризикованих клієнтів.
Precision для default: 0.39 — лише 39% "тривог" моделі справді підтверджуються 
(61% хибних тривог).

Модель свідомо жертвує точністю заради кращого виявлення ризику: вона частіше 
помилково підозрює надійних клієнтів, але натомість пропускає менше реальних 
ризикованих. Для бізнесу це зазвичай вигідніший компроміс — компанія додатково 
перевіряє більше клієнтів (включно з частиною благонадійних, що випадково 
потрапили в список), але натомість значно рідше видає кредит тому, хто його 
не виплатить.

![Confusion Matrix](output/confusion_matrix.png)

![ROC Curve](output/roc_curve.png)

## Як запустити

```bash
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
```

## Що можна покращити далі

- Зібрати реальні (анонімізовані) дані замість синтетичних
- Прибрати мультиколінеарність між annual_income і loan_amount 
  (наприклад використати лише один з них, або LTV замість обох)
- Спробувати інші моделі (Random Forest, Gradient Boosting) і порівняти
- Підібрати оптимальний поріг класифікації під конкретну бізнес-метрику 
  (вартість пропущеного ризику vs вартість хибної тривоги)