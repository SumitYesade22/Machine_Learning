# Gradient Boosting for Classification

## 1. What is Gradient Boosting for Classification?

Gradient Boosting is an ensemble learning technique that combines multiple weak learners, usually Decision Trees, to create a strong classification model.

It builds trees sequentially. Each new tree tries to correct the mistakes of the existing ensemble by learning the negative gradient of the classification loss function.

**Core idea:**

1. Build an initial model.
2. Calculate predicted probabilities.
3. Calculate pseudo-residuals using the negative gradient of the loss.
4. Train a weak learner to approximate these pseudo-residuals.
5. Add the new learner to the existing model.
6. Repeat the process to minimize classification loss.

Unlike regression, where the model predicts a continuous numerical value, classification models learn scores that are converted into class probabilities.

## 2. Binary Classification Example

Consider a customer churn prediction problem.

Target variable:

- 0 = Customer will not churn.
- 1 = Customer will churn.

Suppose we have features such as:

- Customer age
- Monthly charges
- Tenure

Our objective is to predict the probability that a customer will churn.

Gradient Boosting builds an ensemble of trees to improve these predictions.

## 3. Additive Model in Classification

Gradient Boosting follows an additive modelling approach.

F(x) = F0(x) + h1(x) + h2(x) + ... + hM(x)

More generally:

Fm(x) = Fm-1(x) + gamma_m * hm(x)

Where:

- F0(x) = Initial model.
- Fm-1(x) = Existing model.
- hm(x) = New weak learner.
- gamma_m = Multiplier controlling the contribution of the new learner.
- M = Total number of boosting iterations.

**Important difference from regression:**

In binary classification, F(x) represents a raw prediction score (logit), not the final probability.

We convert this score into a probability using the Sigmoid function.

## 4. Sigmoid Function: Converting Scores into Probabilities

The model generates a raw score:

F(x)

We apply the Sigmoid function:

P(Y = 1 | X) = 1 / (1 + exp(-F(x)))

For the negative class:

P(Y = 0 | X) = 1 - P(Y = 1 | X)

Example:

Suppose:

F(x) = 2

Then:

P(Y = 1 | X) = 1 / (1 + exp(-2))

P(Y = 1 | X) ≈ 0.881

Therefore:

- Probability of class 1 = 88.1%
- Probability of class 0 = 11.9%

Using a threshold of 0.5, the predicted class is 1.

**Important:** Gradient Boosting optimizes the raw score function F(x). Sigmoid converts that score into a probability for classification.

## 5. Initial Model (F0)

Before training any trees, Gradient Boosting initializes the model with a constant prediction.

For binary classification with Log Loss, the optimal initial constant is:

F0 = log(p / (1 - p))

Where:

p = Proportion of positive class observations in the training dataset.

This is the log-odds of the positive class.

### Numerical Example

Suppose our training dataset contains:

- 60 positive observations.
- 40 negative observations.

Therefore:

p = 60 / 100 = 0.6

Initial prediction in log-odds:

F0 = log(0.6 / 0.4)

F0 = log(1.5)

F0 ≈ 0.4055

Now convert it into a probability using Sigmoid:

P(Y = 1) = 1 / (1 + exp(-0.4055))

P(Y = 1) = 0.6

Therefore, before adding any trees, the model predicts a positive-class probability of 60% for every observation.

**Why log-odds?**

Because the model learns raw scores, and applying Sigmoid converts those scores into probabilities.

Note: If both classes are present, the initial constant is finite. The general initial-model rule is to choose the constant that minimizes the total training loss.

## 6. Log Loss: The Objective Function

For binary classification, Gradient Boosting commonly uses Binary Cross-Entropy (Log Loss).

Formula:

L(y, p) = -[y * log(p) + (1-y) * log(1-p)]

Where:

- y = Actual class (0 or 1).
- p = Predicted probability of class 1.

### Numerical Example

Suppose:

Actual class = 1

Predicted probability = 0.8

Loss:

L = -[1 * log(0.8) + 0 * log(0.2)]

L = -log(0.8)

L ≈ 0.223

Now suppose the model predicts 0.2 for the same positive observation:

L = -log(0.2)

L ≈ 1.609

**Interpretation:**

- High probability for the correct class produces low loss.
- Low probability for the correct class produces high loss.
- Confident but incorrect predictions receive a large penalty.

The objective of Gradient Boosting is to minimize the total Log Loss across training observations.

## 7. Residuals vs Pseudo-Residuals

In regression with squared error loss, the residual is:

Residual = Actual - Predicted

But in classification, we use Log Loss rather than squared error.

Therefore, we calculate the negative gradient of the loss with respect to the current raw prediction.

This is called a **Pseudo-Residual**.

General formula:

rim = -[dL(yi, F(xi)) / dF(xi)] evaluated at F = Fm-1

For binary classification with Log Loss:

L(yi, F(xi)) = -[yi * log(pi) + (1-yi) * log(1-pi)]

Where:

pi = Sigmoid(F(xi))

Differentiating with respect to F(xi):

dL/dF(xi) = pi - yi

Taking the negative gradient:

rim = yi - pi

Therefore:

**Pseudo-Residual = Actual Class - Predicted Probability**

This is the most important formula for understanding binary Gradient Boosting classification.

### Numerical Example

Suppose:

| Observation | Actual class | Predicted probability |
|---|---:|---:|
| 1 | 1 | 0.8 |
| 2 | 0 | 0.3 |
| 3 | 1 | 0.4 |
| 4 | 0 | 0.9 |

Pseudo-residuals:

Observation 1: 1 - 0.8 = 0.2

Observation 2: 0 - 0.3 = -0.3

Observation 3: 1 - 0.4 = 0.6

Observation 4: 0 - 0.9 = -0.9

Interpretation:

- Positive pseudo-residual: The predicted probability needs to increase.
- Negative pseudo-residual: The predicted probability needs to decrease.
- Larger absolute value: A larger correction is indicated by the negative gradient.

Notice that these are not ordinary classification errors (0 or 1). They are continuous correction values.

## 8. Training the Next Weak Learner

After calculating pseudo-residuals, we train a weak learner, usually a shallow Decision Tree Regressor.

Training data:

- Input features = X
- Target values = Pseudo-residuals

Why a Decision Tree Regressor?

Because pseudo-residuals are continuous numerical values, even though the original problem is classification.

The tree learns patterns in these correction values.

For example, it may learn:

- Customers with short tenure need their positive-class scores increased.
- Customers with high tenure need their positive-class scores decreased.

The tree predicts correction values for observations based on their features.

Important: We use a regression tree as the weak learner because it is approximating the continuous negative gradients, not directly predicting the original class labels.

## 9. Calculate the Multiplier (Gamma)

After fitting the weak learner, we need to decide how much of its correction should be added to the existing model.

We calculate gamma by minimizing the loss:

gamma_m = argmin over gamma of:

sum from i=1 to n of L(yi, Fm-1(xi) + gamma * hm(xi))

Meaning:

Find the value of gamma that minimizes the total Log Loss after adding the new tree's predictions.

Why do we need gamma?

The tree may produce correction values that are too large or too small.

Gamma controls the magnitude of the update.

This is a one-dimensional optimization problem because only gamma is being optimized at this stage.

## 10. Update the Model

After calculating gamma, update the existing model:

Fm(x) = Fm-1(x) + gamma_m * hm(x)

If a learning rate is used:

Fm(x) = Fm-1(x) + learning_rate * gamma_m * hm(x)

The updated function produces new raw scores.

We then apply Sigmoid to obtain updated probabilities.

After that, calculate new pseudo-residuals using these updated probabilities.

The next tree is trained on these new pseudo-residuals, not the original ones.

This process continues for multiple iterations.

## 11. Numerical Understanding of the Boosting Process

Suppose we have four training observations:

| Observation | Actual class |
|---|---:|
| 1 | 1 |
| 2 | 0 |
| 3 | 1 |
| 4 | 0 |

### Initial Model

Suppose the initial positive-class probability is 0.5.

Initial raw score:

F0 = log(0.5 / 0.5) = 0

Initial probabilities:

[0.5, 0.5, 0.5, 0.5]

### Calculate Pseudo-Residuals

Pseudo-residual = Actual - Predicted Probability

[1 - 0.5, 0 - 0.5, 1 - 0.5, 0 - 0.5]

Pseudo-residuals:

[0.5, -0.5, 0.5, -0.5]

### First Weak Learner

Suppose the tree learns these correction values:

h1(X) = [0.4, -0.4, 0.3, -0.3]

Suppose the optimized multiplier is:

gamma1 = 1

For simplicity, assume learning_rate = 0.5.

The scaled contribution becomes:

0.5 * 1 * h1(X)

Contribution:

[0.2, -0.2, 0.15, -0.15]

### Update Raw Scores

F1(X) = F0(X) + contribution

New raw scores:

[0.2, -0.2, 0.15, -0.15]

### Convert Scores into Probabilities

Apply Sigmoid:

P(Y=1) ≈ [0.550, 0.450, 0.537, 0.463]

### Calculate New Pseudo-Residuals

Actual = [1, 0, 1, 0]

New probabilities = [0.550, 0.450, 0.537, 0.463]

New pseudo-residuals:

[0.450, -0.450, 0.463, -0.463]

The next tree will learn from these updated pseudo-residuals.

The process repeats, and the model gradually improves its predictions.

Note: This is an illustrative numerical example. Actual tree outputs and gamma values are learned from the complete training dataset.

## 12. Functional Gradient Descent in Classification

This is the theoretical foundation of Gradient Boosting.

### 12.1 Ordinary Gradient Descent

In ordinary Gradient Descent, we optimize parameters of a model.

For example:

y_hat = w1*x1 + w2*x2 + b

We update the parameters in the negative gradient direction to minimize the loss.

w_new = w_old - learning_rate * gradient

Here, we directly optimize numerical parameters such as weights and bias.

### 12.2 Functional Gradient Descent

In Gradient Boosting, we optimize the prediction function itself.

For binary classification:

F(x) = Raw classification score

We want to find a function F that minimizes total Log Loss:

Objective = sum(L(yi, F(xi)))

Instead of directly updating the weights of one fixed model, we add weak learners to the existing prediction function.

Fm(x) = Fm-1(x) + gamma_m * hm(x)

Each new tree approximates the negative gradient of the loss.

Therefore, the model moves toward a better prediction function in the negative gradient direction.

This process is called Functional Gradient Descent.

## 13. What Does Functional Space Mean?

Suppose our training dataset contains n observations:

X = [x1, x2, ..., xn]

A prediction function F produces n raw scores:

F(X) = [F(x1), F(x2), ..., F(xn)]

For example:

F(X) = [0.2, -0.5, 1.1, 0.8]

This is a vector containing n predictions.

For a fixed training dataset, this prediction vector can be represented as a point in an n-dimensional prediction space.

Another model may produce:

F(X) = [0.5, -0.2, 0.8, 0.4]

This is another point in the same prediction space.

Gradient Boosting moves the prediction vector toward values that reduce the total loss.

**Important distinctions:**

- The prediction vector for n observations has n components.
- The model function F maps input features to a raw score.
- The complete function space is generally not limited to n dimensions.
- The n-dimensional representation is useful for understanding predictions on a fixed training dataset.

For classification, these n components are raw scores (logits), not probabilities.

## 14. Complete Functional Gradient Boosting Algorithm for Binary Classification

### Input

The algorithm receives:

1. Training dataset: {(xi, yi)}
2. Differentiable loss function: L(yi, F(xi))
3. Number of boosting iterations: M

### Step 1: Initialize the Model

F0(x) = argmin over gamma of:

sum from i=1 to n of L(yi, gamma)

For binary classification with Log Loss:

F0 = log(p / (1-p))

Where p is the proportion of positive observations.

### Step 2: Repeat for m = 1 to M

Perform the following operations.

#### Step 2.1: Calculate Pseudo-Residuals

rim = -[dL(yi, F(xi)) / dF(xi)] evaluated at F = Fm-1

For binary Log Loss:

rim = yi - pi

Where:

pi = Sigmoid(Fm-1(xi))

#### Step 2.2: Fit a Weak Learner

Train a regression tree hm(x) using:

- Input = X
- Target = Pseudo-residuals

The tree approximates the negative gradient using the input features.

#### Step 2.3: Calculate Gamma

gamma_m = argmin over gamma of:

sum from i=1 to n of L(yi, Fm-1(xi) + gamma * hm(xi))

Find the multiplier that minimizes the updated Log Loss.

#### Step 2.4: Update the Model

Fm(x) = Fm-1(x) + gamma_m * hm(x)

With learning rate:

Fm(x) = Fm-1(x) + learning_rate * gamma_m * hm(x)

### Step 3: Output the Final Model

FM(x) = F0(x) + sum from m=1 to M of learning_rate * gamma_m * hm(x)

The final raw score is converted into a probability using Sigmoid.

P(Y=1 | X) = 1 / (1 + exp(-FM(x)))

Finally, apply a decision threshold to obtain the predicted class.

## 15. Multiclass Classification with Gradient Boosting

Gradient Boosting can also handle more than two classes.

Suppose we have three classes:

- Apple
- Banana
- Orange

Instead of learning one raw score function, the model learns one score function for each class.

F1(x) = Apple score

F2(x) = Banana score

F3(x) = Orange score

### Step 1: Calculate Class Scores

The model produces:

[F1(x), F2(x), F3(x)]

### Step 2: Apply Softmax

P(Y=k | X) = exp(Fk(x)) / sum(exp(Fj(x))) for j = 1 to K

This converts the class scores into probabilities.

### Step 3: Calculate Categorical Cross-Entropy

Loss = -sum(yk * log(pk)) for k = 1 to K

Where:

- yk = Actual one-hot encoded class.
- pk = Predicted probability of class k.

### Step 4: Calculate Pseudo-Residuals

For each class k:

rimk = yik - pik

Where:

- yik = Actual one-hot encoded value for class k.
- pik = Predicted probability for class k.

### Step 5: Train Weak Learners

In a common multiclass gradient boosting formulation, one regression tree is fitted per class per boosting iteration.

Each tree learns the negative gradient for its corresponding class.

### Step 6: Update Class Scores

Each class score function gets updated using its corresponding tree.

The updated class scores are passed through Softmax to calculate new probabilities.

This process repeats over multiple boosting iterations.

**Important:** Multiclass Gradient Boosting implementations can differ in how they parameterize and optimize the class scores. The description above is the standard class-wise functional gradient formulation.

## 16. Important Hyperparameters

| Hyperparameter | Purpose |
|---|---|
| n_estimators | Number of boosting iterations |
| learning_rate | Controls each tree's contribution |
| max_depth | Maximum depth of individual trees |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required in a leaf |
| subsample | Fraction of training observations used per tree in stochastic boosting |
| loss | Classification loss function |
| max_features | Number of features considered for a split |

Exact loss options and supported parameters depend on the library and implementation.

## 17. Advantages of Gradient Boosting for Classification

1. Captures complex nonlinear relationships.
2. Learns feature interactions through decision trees.
3. Often provides strong performance on structured/tabular classification problems.
4. Supports binary and multiclass classification.
5. Can optimize classification-specific loss functions.
6. Does not require feature scaling for standard tree-based implementations.

## 18. Disadvantages of Gradient Boosting for Classification

1. Training is sequential, making it harder to parallelize across boosting iterations.
2. Can overfit with too many trees or overly complex trees.
3. Requires careful hyperparameter tuning.
4. Can be sensitive to noisy observations, depending on the loss function.
5. Training can be computationally expensive.
6. Probability calibration may require additional evaluation or calibration techniques.
7. Less interpretable than a simple Logistic Regression model.

## 19. Gradient Boosting vs Logistic Regression

| Property | Logistic Regression | Gradient Boosting |
|---|---|---|
| Model type | Linear classifier | Tree-based ensemble |
| Decision boundary | Linear in the supplied feature representation | Can be nonlinear |
| Learning | Optimizes coefficients | Adds weak learners sequentially |
| Loss | Log Loss | Differentiable classification loss |
| Nonlinear patterns | Requires feature engineering | Captures through trees |
| Interpretability | Generally high | Generally lower |
| Feature scaling | Often beneficial | Not required for standard tree-based implementations |
| Training | Generally faster | Can be computationally expensive |

## 20. Gradient Boosting vs Random Forest for Classification

| Property | Random Forest | Gradient Boosting |
|---|---|---|
| Training | Trees trained independently | Trees trained sequentially |
| Main idea | Reduce variance through averaging | Minimize loss through successive corrections |
| Tree dependency | Generally independent | Each new tree depends on the current ensemble |
| Parallelization | Trees can be trained in parallel | Boosting iterations are sequential |
| Loss optimization | Uses tree impurity criteria and ensemble aggregation | Uses gradients of a specified loss |
| Overfitting control | Bagging and tree constraints | Learning rate, tree constraints, early stopping |
