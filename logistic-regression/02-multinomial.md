# Multinomial Logistic Regression

## 1. What is Multinomial Logistic Regression?

Multinomial Logistic Regression is a supervised classification algorithm used when the target variable contains **more than two mutually exclusive classes**.

Examples:
- Fruit classification: Apple, Banana, Orange
- Customer classification: Low, Medium, High
- Image classification: Cat, Dog, Horse

It predicts the probability of an observation belonging to each class.

## 2. How Does It Work?

For K classes, the model calculates one linear score for each class.

For example, consider:
- 3 classes: Apple, Banana, Orange
- 2 features: Weight (x1), Sweetness (x2)

The model creates three linear equations:

**Apple:**

z1 = b10 + b11*x1 + b12*x2

**Banana:**

z2 = b20 + b21*x1 + b22*x2

**Orange:**

z3 = b30 + b31*x1 + b32*x2

Here:
- z1, z2, z3 = Linear scores for each class
- b values = Learnable model coefficients
- x1, x2 = Input features

For K classes and n features, the full parameterization contains K linear score equations, each having n + 1 parameters (including the intercept).

Total parameters = K * (n + 1)

Note: An equivalent reference-class parameterization can use K - 1 independent equations.

## 3. Why Do We Need Softmax?

The linear equations generate scores, not probabilities.

For example:

z = [3, 2, 1]

These scores:
- Can be negative or positive.
- Do not lie between 0 and 1.
- Do not necessarily sum to 1.

We need to convert these scores into probabilities.

This is done using the **Softmax function**.

### Softmax Formula

P(Y = k | X) = exp(zk) / sum(exp(zj)) for j = 1 to K

Where:
- zk = Score of the selected class
- exp(zk) = Exponential of that score
- K = Total number of classes

Softmax converts all class scores into probabilities between 0 and 1, with their sum equal to 1.

## 4. Numerical Example of Softmax

Suppose the model generates these scores:

z = [3, 2, 1]

**Step 1: Apply exponential**

exp(3) = 20.086

exp(2) = 7.389

exp(1) = 2.718

**Step 2: Calculate the denominator**

Denominator = 20.086 + 7.389 + 2.718

Denominator = 30.193

**Step 3: Calculate probabilities**

P(Apple) = 20.086 / 30.193 = 0.665

P(Banana) = 7.389 / 30.193 = 0.245

P(Orange) = 2.718 / 30.193 = 0.090

**Final probabilities:**

- Apple = 66.5%
- Banana = 24.5%
- Orange = 9%

The predicted class is Apple because it has the highest probability.

## 5. Why Does Softmax Use Exponential?

Exponential is used because:

1. It converts every real-valued score into a positive value.
2. It preserves the ordering of scores.
3. It makes higher scores contribute more strongly.
4. Dividing by the sum normalizes the values into probabilities.

An important property is that adding the same constant to every score does not change the Softmax probabilities.

## 6. Sigmoid vs Softmax

| Sigmoid | Softmax |
|---|---|
| Commonly used for binary classification | Used for mutually exclusive multiclass classification |
| Converts one score into a probability | Converts multiple scores into probabilities |
| Does not jointly normalize multiple class probabilities | Class probabilities sum to 1 |
| P(Y=1) = 1 / (1 + exp(-z)) | P(Y=k) = exp(zk) / sum(exp(zj)) |

**Important:** Applying independent sigmoid functions to multiple classes does not guarantee that their probabilities sum to 1.

Softmax jointly calculates probabilities across all classes.

## 7. Cost Function: Categorical Cross-Entropy

Multinomial Logistic Regression generally uses Categorical Cross-Entropy as its loss function.

Formula:

Loss = -sum(yk * log(pk)) for k = 1 to K

Where:
- yk = Actual class label (one-hot encoded)
- pk = Predicted probability for class k
- K = Number of classes

### Numerical Example

Suppose:

Actual class = Apple

One-hot encoded target:

y = [1, 0, 0]

Predicted probabilities:

p = [0.665, 0.245, 0.090]

Loss:

L = -[1*log(0.665) + 0*log(0.245) + 0*log(0.090)]

L = -log(0.665)

L ≈ 0.408

Only the probability assigned to the actual class contributes to the loss.

**Interpretation:**
- Higher probability for the correct class = Lower loss.
- Lower probability for the correct class = Higher loss.

During training, the model learns its coefficients by minimizing this loss.

## 8. Maximum Likelihood Estimation (MLE)

Multinomial Logistic Regression estimates its parameters using Maximum Likelihood Estimation.

The objective is to find coefficients that maximize the probability of observing the actual training labels.

Minimizing categorical cross-entropy is equivalent to maximizing the log-likelihood.

Optimization algorithms such as Gradient Descent are used to find the coefficients.

## 9. Multinomial Logistic Regression vs One-vs-Rest (OvR)

Both approaches can handle multiclass classification, but their training strategies differ.

### Multinomial Logistic Regression

- Trains one joint multiclass model.
- Uses K class scores.
- Uses Softmax to calculate class probabilities.
- Uses Categorical Cross-Entropy as the loss function.

### One-vs-Rest (OvR)

For K classes, OvR trains K separate binary classifiers.

Example: Apple, Banana, Orange.

1. Classifier 1: Apple vs Not Apple.
2. Classifier 2: Banana vs Not Banana.
3. Classifier 3: Orange vs Not Orange.

During prediction:
- Each classifier generates a score or probability.
- The class with the highest score is selected.

Unlike Softmax, independent OvR probabilities are not necessarily normalized to sum to 1.
