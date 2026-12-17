# Logistic Regression – Complete Notes

## 1. Introduction

Logistic Regression is a supervised machine learning algorithm used for classification problems. It estimates the probability of an observation belonging to a particular class.

Examples:
- Spam / Not Spam
- Fraud / Non-Fraud
- Customer Churn / No Churn
- Disease / No Disease

For binary classification, the target variable is:

Y ∈ {0, 1}

- 0 = Negative class
- 1 = Positive class

Unlike Linear Regression, Logistic Regression predicts probabilities between 0 and 1 and converts them into class labels using a decision threshold.

---

## 2. Why Not Linear Regression for Classification?

Linear Regression uses:

y_hat = b0 + b1*x

However, it is not suitable as a standard binary classification probability model.

### 2.1 Unbounded Predictions

Linear Regression can produce predictions below 0 or above 1.

Example:
- Prediction = -0.3
- Prediction = 1.4

But valid probabilities must satisfy:

0 ≤ P(Y=1|X) ≤ 1

### 2.2 Non-Constant Error Variance

Classical Linear Regression assumes constant error variance (Homoscedasticity).

Var(ε|X) = σ²

For a binary target following a Bernoulli distribution:

Var(Y|X) = p(1-p)

Where p = P(Y=1|X).

Since p changes with X, the conditional variance also changes.

This violates the constant variance assumption.

Consequences:
- Conventional OLS standard errors may become unreliable.
- Confidence intervals may be inaccurate.
- Hypothesis testing and p-values may become unreliable.

### 2.3 Non-Normal Errors

For a binary target, residuals are not generally normally distributed.

### 2.4 Inappropriate Objective Function

Ordinary Least Squares minimizes squared errors. It is not the natural likelihood-based objective for binary outcomes.

### Conclusion

Linear Regression is designed for continuous numerical predictions. Logistic Regression provides a suitable probabilistic framework for binary classification using the Bernoulli distribution.

---

## 3. How Logistic Regression Works

Logistic Regression applies the Sigmoid Function to a linear combination of input features.

Step 1: Calculate the linear score.

z = b0 + b1*x1 + b2*x2 + ... + bn*xn

Step 2: Apply the Sigmoid Function.

p = 1 / (1 + e^(-z))

Step 3: Obtain the probability.

P(Y=1|X) = p

P(Y=0|X) = 1-p

Step 4: Apply a classification threshold.

If p >= threshold: Predict Class 1.

If p < threshold: Predict Class 0.

---

## 4. Sigmoid Function

Formula:

σ(z) = 1 / (1 + e^(-z))

Properties:
- Output lies between 0 and 1.
- σ(0) = 0.5.
- For positive z, output is greater than 0.5.
- For negative z, output is less than 0.5.
- It is an S-shaped, monotonically increasing function.

Purpose: Converts an unrestricted linear score into a valid probability.

---

## 5. Probability, Odds and Log-Odds

### 5.1 Probability

Probability represents the likelihood of an event occurring.

p = P(Y=1|X)

P(Y=0|X) = 1-p

### 5.2 Odds

Odds represent the ratio of the probability of an event occurring to the probability of it not occurring.

Odds = p / (1-p)

Example:

If p = 0.8:

Odds = 0.8 / 0.2 = 4

Odds = 4:1

### 5.3 Log-Odds

Log-Odds are the natural logarithm of odds.

Log-Odds = ln(p / (1-p))

Range: (-∞, +∞)

Unlike probability, log-odds can take any real value.

---

## 6. Why Does Logistic Regression Model Log-Odds Linearly?

Probability is restricted between 0 and 1, so it cannot be directly modeled as an unrestricted linear function.

Log-Odds have an unrestricted range from negative infinity to positive infinity.

Therefore, Logistic Regression assumes a linear relationship between input features and the log-odds of the positive class.

For a single feature:

ln(p / (1-p)) = b0 + b1*x

For multiple features:

ln(p / (1-p)) = b0 + b1*x1 + b2*x2 + ... + bn*xn

This is called the Logit Model.

Important:
- Probability is not assumed to be linearly related to the features.
- Log-Odds are assumed to be linearly related to the features.
- This is a model assumption, not a universal mathematical rule.

---

## 7. Relationship Between Logit and Sigmoid

Logit and Sigmoid are inverse mathematical functions.

### 7.1 Logit Function

Logit(p) = ln(p / (1-p))

Converts probability into log-odds.

### 7.2 Sigmoid Function

σ(z) = 1 / (1 + e^(-z))

Converts a linear score into probability.

### 7.3 Derivation of Sigmoid from Logit

Starting with:

ln(p / (1-p)) = z

Taking exponential on both sides:

p / (1-p) = e^z

Cross multiplication:

p = e^z(1-p)

p = e^z - pe^z

p + pe^z = e^z

p(1+e^z) = e^z

Therefore:

p = e^z / (1+e^z)

Dividing numerator and denominator by e^z:

p = 1 / (1+e^(-z))

This is the Sigmoid Function.

---

## 8. Decision Threshold and Decision Boundary

### 8.1 Decision Threshold

The default classification threshold is generally 0.5.

Decision rule:

If p >= 0.5: Class 1

If p < 0.5: Class 0

The threshold can be changed based on business requirements.

Examples:
- Fraud detection: A lower threshold may increase recall.
- Spam detection: Threshold selection depends on the cost of false positives and false negatives.

Threshold selection is generally performed using validation data.

### 8.2 Decision Boundary

The decision boundary separates regions of the feature space where different classes are predicted.

For threshold = 0.5:

p = 0.5

Logit(0.5) = 0

Therefore:

b0 + b1*x1 + ... + bn*xn = 0

This represents a linear decision boundary.

For a different threshold t:

b0 + b1*x1 + ... + bn*xn = ln(t / (1-t))

---

## 9. Interpretation of Coefficients

Logistic Regression coefficients represent the change in log-odds associated with a one-unit increase in a feature, keeping other features constant.

Model:

ln(p / (1-p)) = b0 + b1*x

If b1 is positive:
- Log-odds increase.
- Odds increase.
- Predicted probability increases.

If b1 is negative:
- Log-odds decrease.
- Odds decrease.
- Predicted probability decreases.

### Odds Ratio

Odds Ratio = e^(b1)

Example:

If b1 = 2:

Odds Ratio = e² = 7.389

A one-unit increase in the feature multiplies the odds of the positive outcome by approximately 7.389, keeping other features constant.

---

## 10. Assumptions of Logistic Regression

### 10.1 Linearity Between Features and Log-Odds

Continuous input features should have a linear relationship with the log-odds of the outcome.

It does not require a linear relationship between features and probability.

Nonlinear relationships can be handled using:
- Polynomial features
- Feature transformations
- Splines
- Interaction terms

### 10.2 Independence of Observations

Observations should be independent of one another.

Repeated observations from the same entity may violate this assumption.

### 10.3 Low Multicollinearity

Highly correlated features can make coefficient estimates unstable and difficult to interpret.

### 10.4 No Complete or Quasi-Complete Separation

Features should not perfectly or nearly perfectly separate the classes.

Separation can cause maximum likelihood coefficient estimates to become extremely large or fail to converge.

### 10.5 Adequate Sample Size

Sufficient observations and examples from each class are required for reliable estimation.

### 10.6 Correct Model Specification

The model should adequately represent the relationship between input features and the outcome.

Important nonlinearities and interactions should not be ignored.

Note: Logistic Regression does not require normally distributed input features or normally distributed residuals.

---

## 11. Maximum Likelihood Estimation (MLE)

Logistic Regression uses Maximum Likelihood Estimation to estimate its model parameters.

MLE finds parameter values that maximize the likelihood of observing the actual target values.

Parameters:

θ = (b0, b1, ..., bn)

Objective:

Maximize L(θ)

### 11.1 Bernoulli Distribution

For binary classification:

Y ∈ {0,1}

The target follows a Bernoulli distribution.

Probability mass function:

P(Y=y) = p^y * (1-p)^(1-y)

Where:
- y = Actual target (0 or 1)
- p = Predicted probability of Class 1

For y = 1:

P(Y=1) = p

For y = 0:

P(Y=0) = 1-p

### 11.2 Likelihood Function

For each observation:

P(Yi=yi|Xi) = pi^yi * (1-pi)^(1-yi)

Assuming independent observations, the joint likelihood is the product of individual probabilities.

L(θ) = ∏ [pi^yi * (1-pi)^(1-yi)]

Where i ranges from 1 to m.

Objective:

Maximize L(θ)

The goal is to find coefficients that assign high probabilities to the actual observed labels.

### 11.3 Log-Likelihood

Multiplying many probabilities can produce extremely small numerical values.

Taking the natural logarithm converts multiplication into addition.

Since:

ln(ab) = ln(a) + ln(b)

Therefore:

ℓ(θ) = ln L(θ)

ℓ(θ) = Σ [yi*ln(pi) + (1-yi)*ln(1-pi)]

Log-Likelihood is maximized to estimate the model parameters.

Taking logarithms does not change the maximizing parameter values because logarithm is monotonically increasing.

### 11.4 Negative Log-Likelihood

Machine Learning optimization is commonly formulated as minimization.

Therefore, we multiply the log-likelihood by -1.

J(θ) = -ℓ(θ)

J(θ) = -Σ [yi*ln(pi) + (1-yi)*ln(1-pi)]

For average loss, divide by the number of observations:

J(θ) = -(1/m) * Σ [yi*ln(pi) + (1-yi)*ln(1-pi)]

This is the Binary Cross-Entropy (BCE) Loss, also known as Log Loss.

Therefore:

MLE Maximization of Likelihood = Minimization of Negative Log-Likelihood.

---

## 12. Binary Cross-Entropy (Log Loss)

Binary Cross-Entropy measures the difference between actual binary labels and predicted probabilities.

For a single observation:

Loss = -[y*ln(p) + (1-y)*ln(1-p)]

### Case 1: Actual Label = 1

Loss = -ln(p)

If p = 0.9:

Loss = -ln(0.9) = 0.105

If p = 0.1:

Loss = -ln(0.1) = 2.303

### Case 2: Actual Label = 0

Loss = -ln(1-p)

If p = 0.1:

Loss = -ln(0.9) = 0.105

If p = 0.9:

Loss = -ln(0.1) = 2.303

Key points:
- Correct confident predictions have low loss.
- Incorrect confident predictions have high loss.
- Log Loss penalizes confident incorrect predictions heavily.

The objective of Logistic Regression is to minimize the average Binary Cross-Entropy Loss.

---

## 13. Why Not Mean Squared Error?

Mean Squared Error is generally not used as the standard objective for Logistic Regression.

Reasons:
1. Binary outcomes are naturally modeled using a Bernoulli distribution.
2. Negative Log-Likelihood provides a statistically appropriate objective.
3. Sigmoid combined with Binary Cross-Entropy gives a convenient optimization problem.
4. MSE is not the natural likelihood-based loss for binary classification.

---

## 14. How Does Logistic Regression Learn Coefficients?

After deriving the cost function, we need an optimization algorithm to find the best coefficients.

A common optimization method is Gradient Descent.

Objective:

Minimize J(θ)

Parameter update:

θj = θj - α * (∂J(θ)/∂θj)

Where:
- θj = Model parameter
- α = Learning rate
- ∂J/∂θj = Partial derivative of cost function

For Logistic Regression:

∂J/∂bj = (1/m) * Σ [(pi-yi)*xij]

For the intercept:

∂J/∂b0 = (1/m) * Σ (pi-yi)

The optimizer iteratively updates the coefficients until convergence or a stopping condition is reached.

Note: Scikit-Learn LogisticRegression uses optimization solvers such as LBFGS or LIBLINEAR depending on configuration. It does not necessarily use basic batch Gradient Descent.

---

## 15. Advantages of Logistic Regression

1. Simple and interpretable.
2. Provides probability estimates.
3. Computationally efficient.
4. Works well as a baseline classification model.
5. Supports binary and multiclass classification.
6. Supports regularization.
7. Provides statistical interpretation of coefficients.
8. Relatively easy to implement and maintain.

---

## 16. Disadvantages of Logistic Regression

1. Standard Logistic Regression creates a linear decision boundary in the original feature space.
2. Complex nonlinear relationships require feature engineering.
3. Multicollinearity can make coefficient estimates unstable.
4. Extreme observations can influence coefficient estimates.
5. Class imbalance can affect classification performance.
6. It may underperform more flexible models on complex datasets.

---

## 17. When to Use Logistic Regression?

Use Logistic Regression when:
- The target variable is categorical.
- Probability estimates are important.
- The relationship between features and log-odds is reasonably linear.
- Interpretability is important.
- A computationally efficient baseline is required.

Common applications:
- Credit Risk Assessment
- Fraud Detection
- Medical Diagnosis
- Customer Churn Prediction
- Marketing Response Prediction

---

## 18. Complete Working Flow

1. Input Features:

   X = (x1, x2, ..., xn)

2. Linear Combination:

   z = b0 + b1*x1 + ... + bn*xn

3. Sigmoid Transformation:

   p = 1 / (1 + e^(-z))

4. Probability Estimation:

   P(Y=1|X) = p

5. Likelihood Calculation:

   L(θ) = ∏ [pi^yi * (1-pi)^(1-yi)]

6. Log-Likelihood:

   ℓ(θ) = Σ [yi*ln(pi) + (1-yi)*ln(1-pi)]

7. Cost Function:

   J(θ) = -(1/m) * ℓ(θ)

8. Optimization:

   Minimize the cost function to learn model coefficients.

9. Classification:

   Apply a selected decision threshold to predicted probabilities.

