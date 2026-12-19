# Gradient Boosting for Regression

## 1. What is Gradient Boosting?

Gradient Boosting is an ensemble learning technique that combines multiple weak learners (usually Decision Trees) to create a strong predictive model.

It builds models sequentially, where each new model tries to correct the errors made by the existing ensemble.

**Core idea:**

- First, build an initial model.
- Calculate how much the model is wrong.
- Train a new weak learner to capture the remaining errors.
- Add the new learner to the existing model.
- Repeat this process for multiple iterations.

Unlike Bagging, where models are generally trained independently, Boosting builds models sequentially.

## 2. Why Do We Need Gradient Boosting?

Consider a regression problem where we want to predict house prices.

Suppose the actual values are:

Actual = [200, 300, 400, 500]

Initially, our model predicts the average:

Predictions = [350, 350, 350, 350]

The model is making errors because it predicts the same value for every observation.

Gradient Boosting tries to improve these predictions by adding weak learners sequentially.

Each new learner focuses on the errors or, more generally, the negative gradients of the loss function.

![alt text](../../../images/gd-boosting.png)


## 3. How Does Gradient Boosting Work?

Gradient Boosting follows an additive modelling approach.

The final model is the sum of multiple weak learners.

F(x) = F0(x) + h1(x) + h2(x) + ... + hM(x)

Where:

- F0(x) = Initial prediction.
- hm(x) = Prediction made by the weak learner added at iteration m.
- M = Total number of boosting iterations.

More generally, the model is:

Fm(x) = Fm-1(x) + learning_rate * hm(x)

Each new learner contributes an additional correction to the existing prediction.

The model is not replaced at every iteration. Instead, new learners are added to the existing ensemble.

## 4. Initial Model (F0)

Before building any trees, Gradient Boosting creates an initial prediction.

For squared error loss, the initial prediction is the mean of the target values.

F0(x) = mean(y)

Example:

Actual values = [200, 300, 400, 500]

Initial prediction:

F0(x) = (200 + 300 + 400 + 500) / 4

F0(x) = 350

Therefore, the initial model predicts 350 for every observation.

**Why the mean?**

Because the mean minimizes the sum of squared errors:

F0 = argmin over gamma of sum((yi - gamma)^2)

The optimal value of gamma is the mean of the target values.

Note: The initial constant depends on the loss function. The mean is specifically optimal for squared error loss.

## 5. Residuals: How Does the Model Identify Its Errors?

After obtaining the initial predictions, we calculate residuals.

Residual = Actual Value - Predicted Value

ri = yi - F0(xi)

Using our example:

| Actual | Prediction | Residual |
|---:|---:|---:|
| 200 | 350 | -150 |
| 300 | 350 | -50 |
| 400 | 350 | 50 |
| 500 | 350 | 150 |

Interpretation:

- Negative residual: Model predicted too high.
- Positive residual: Model predicted too low.
- Zero residual: Prediction is correct.

These residuals represent the corrections that the next learner should try to capture.

## 6. Training the Next Weak Learner

Now we train a weak learner, usually a shallow Decision Tree Regressor, using:

- Input features (X)
- Residuals as the new target

The tree learns patterns in the residuals.

For example, it may learn that observations with certain feature values need positive corrections, while others need negative corrections.

The new tree predicts these corrections.

Important: The tree is not trained to predict the original target y again. It is trained to predict the remaining errors for squared error loss.

After training, we add its predictions to the existing model.

F1(x) = F0(x) + h1(x)

This gives us updated predictions.

## 7. How Does the Process Continue?

After adding the first tree, calculate new residuals:

r1i = yi - F1(xi)

Then:

1. Train the second tree on the new residuals.
2. Add its predictions to the existing model.
3. Calculate updated residuals.
4. Train the third tree.
5. Continue until the specified number of boosting iterations is reached.

Each new tree tries to correct what the current ensemble still gets wrong.

The important point is that every tree works on the errors remaining after all previously added trees.

## 8. Why Is It Called Gradient Boosting?

So far, we have discussed residual fitting. But Gradient Boosting is more general than simply fitting residuals.

It uses the concept of **Gradient Descent in Function Space**.

To understand this, first distinguish ordinary Gradient Descent from Functional Gradient Descent.

### 8.1 Ordinary Gradient Descent

In ordinary Gradient Descent, we have a parameterized model.

For example:

y_hat = w1*x1 + w2*x2 + b

We calculate a loss and update the parameters:

w_new = w_old - learning_rate * gradient

Here, we optimize numerical parameters such as weights and bias.

### 8.2 Functional Gradient Descent

In Gradient Boosting, instead of directly updating the weights of one fixed model, we optimize the prediction function itself.

Our model is a function:

F(x) = Predicted value for input x

We want to find a function F that minimizes the total loss:

Objective = sum(L(yi, F(xi)))

At every iteration, we improve the current function by adding another weak learner.

Fm(x) = Fm-1(x) + gamma_m * hm(x)

Here:

- Fm-1(x) = Existing prediction function.
- hm(x) = New weak learner.
- gamma_m = Step size or multiplier.
- Fm(x) = Updated prediction function.

Therefore, we are moving through a space of possible prediction functions rather than directly updating the weights of one fixed parametric model.

This is called Functional Gradient Descent.

## 9. What Does Functional Space Mean? Is It N-Dimensional?

Suppose our training dataset contains n observations:

X = [x1, x2, ..., xn]

A prediction function F produces:

F(X) = [F(x1), F(x2), ..., F(xn)]

This is a vector containing n predictions.

For a fixed training dataset, we can represent the model's predictions as a point in an n-dimensional prediction space.

For example, if we have 4 training observations:

F(X) = [350, 350, 350, 350]

This prediction vector has 4 components, so it belongs to R^4.

Another model might produce:

F(X) = [250, 300, 400, 450]

This is another point in the same prediction space.

**Important distinction:**

- The prediction vector for n training observations has n components.
- The function F maps any input x to a prediction.
- The complete function space is generally not limited to n dimensions.
- The n-dimensional representation is useful for understanding predictions on the fixed training dataset.

Gradient Boosting moves the current prediction function toward a better function by adding weak learners.

## 10. Pseudo-Residuals: The Most Important Concept

In ordinary squared error regression, residuals are:

ri = yi - F(xi)

But Gradient Boosting can work with many differentiable loss functions, not just squared error.

For this reason, it calculates something called **Pseudo-Residuals**.

Formula:

rim = - [dL(yi, F(xi)) / dF(xi)] evaluated at F = Fm-1

In simple words:

Pseudo-residual = Negative gradient of the loss with respect to the current prediction.

Why negative gradient?

Because Gradient Descent moves in the negative gradient direction to reduce the loss.

### For Squared Error Loss

Let:

L(yi, F(xi)) = 1/2 * (yi - F(xi))^2

Differentiate with respect to F(xi):

dL/dF(xi) = F(xi) - yi

Take the negative gradient:

-dL/dF(xi) = yi - F(xi)

Therefore:

Pseudo-residual = Actual Value - Current Prediction

This is exactly the ordinary residual.

**Important conclusion:**

For squared error loss, pseudo-residuals and ordinary residuals are the same.

For other loss functions, pseudo-residuals may be different from ordinary residuals.

## 11. The Complete Functional Gradient Boosting Algorithm

Now let's understand the algorithm shown in the reference image, step by step.

### Input

The algorithm receives:

1. Training dataset: {(xi, yi)}
2. Differentiable loss function: L(y, F(x))
3. Number of boosting iterations: M

### Step 1: Initialize the Model

F0(x) = argmin over gamma of sum from i=1 to n of L(yi, gamma)

Meaning:

Find the best constant prediction that minimizes the total training loss.

For squared error loss, this constant is the mean of y.

### Step 2: Repeat for m = 1 to M

At every iteration, perform the following operations.

#### Step 2.1: Calculate Pseudo-Residuals

rim = - [dL(yi, F(xi)) / dF(xi)] evaluated at F = Fm-1

Meaning:

Calculate the negative gradient of the loss for every training observation using the current model.

For squared error loss:

rim = yi - Fm-1(xi)

These values indicate the direction in which the predictions should move to reduce the loss.

#### Step 2.2: Fit a Weak Learner to Pseudo-Residuals

Train a weak learner hm(x), usually a Decision Tree Regressor, using:

Training inputs = X

Training targets = Pseudo-residuals

The tree tries to approximate the negative gradient using the available input features.

Why do we train a tree here?

Because the negative gradient gives us desired correction values for the training observations, but we need a function that can predict corrections for new input observations too.

The weak learner approximates this correction function.

#### Step 2.3: Calculate the Multiplier (gamma_m)

The algorithm calculates:

gamma_m = argmin over gamma of:

sum from i=1 to n of L(yi, Fm-1(xi) + gamma * hm(xi))

Meaning:

Find the best multiplier gamma that minimizes the loss after adding the new weak learner.

Why is gamma needed?

The tree's predictions may be too large or too small. Multiplying them by gamma controls how much of the proposed correction is added.

This is a one-dimensional optimization problem because only gamma is being optimized here.

For a simplified squared-error example, gamma can be 1 when the learner's predictions already give the optimal correction. In general, it is determined by minimizing the loss.

#### Step 2.4: Update the Model

Fm(x) = Fm-1(x) + gamma_m * hm(x)

Meaning:

Add the scaled predictions of the new weak learner to the existing prediction function.

The updated model should have lower training loss than the previous model when the update is successfully optimized.

### Step 3: Output the Final Model

After M iterations:

FM(x) = F0(x) + gamma_1*h1(x) + gamma_2*h2(x) + ... + gamma_M*hM(x)

This is the final ensemble containing the initial model and all the added weak learners.

## 12. Numerical Understanding of Functional Gradient Boosting

Consider:

Actual values = [200, 300, 400, 500]

### Initial Model

F0 = 350

Predictions:

[350, 350, 350, 350]

Residuals:

[-150, -50, 50, 150]

### First Weak Learner

Suppose the tree learns these corrections:

h1(X) = [-100, -40, 40, 100]

Suppose the optimized multiplier is:

gamma1 = 0.5

The contribution of the first tree becomes:

gamma1 * h1(X) = [-50, -20, 20, 50]

### Update the Model

F1(X) = F0(X) + gamma1 * h1(X)

New predictions:

[300, 330, 370, 400]

### Calculate New Residuals

Actual = [200, 300, 400, 500]

Predictions = [300, 330, 370, 400]

New residuals:

[-100, -30, 30, 100]

Notice that the errors have reduced.

The next tree will learn from these new residuals, not the original residuals.

This process continues over multiple iterations.

## 13. Learning Rate

Learning Rate controls how much contribution each new weak learner makes to the existing model.

General update:

Fm(x) = Fm-1(x) + learning_rate * gamma_m * hm(x)

If learning rate is small:

- Each tree makes a smaller correction.
- Training generally needs more trees.
- It can help reduce overfitting.

If learning rate is large:

- Each tree makes a larger correction.
- The model can learn faster.
- It may overfit or become less stable.

There is a trade-off between learning rate and the number of estimators.

## 14. Important Hyperparameters

| Hyperparameter | Purpose |
|---|---|
| n_estimators | Number of boosting iterations/trees |
| learning_rate | Controls each tree's contribution |
| max_depth | Maximum depth of individual trees |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required in a leaf |
| subsample | Fraction of training observations used for each tree in stochastic boosting |
| loss | Loss function used for optimization |
| max_features | Number of features considered when looking for the best split |

Important: Exact available loss options and supported parameters depend on the implementation and library version.

## 15. Advantages of Gradient Boosting

1. Captures complex nonlinear relationships.
2. Can model feature interactions automatically through decision trees.
3. Often provides strong predictive performance on structured/tabular datasets.
4. Supports different loss functions.
5. Sequentially improves the existing model by learning remaining errors.
6. Does not require feature scaling for standard tree-based implementations.

## 16. Disadvantages of Gradient Boosting

1. Training is sequential, so it is harder to parallelize across boosting iterations.
2. Can overfit if too many trees or overly complex trees are used.
3. Requires careful hyperparameter tuning.
4. Can be sensitive to noisy observations and outliers, depending on the loss function.
5. Training can be computationally expensive for large datasets.
6. Less interpretable than a single Decision Tree or Linear Regression model.

## 17. Gradient Boosting vs Random Forest

| Property | Random Forest | Gradient Boosting |
|---|---|---|
| Training | Trees trained independently | Trees trained sequentially |
| Main idea | Reduce variance through averaging | Improve predictions by correcting remaining errors |
| Tree dependency | Generally independent | Each new tree depends on the current ensemble |
| Parallelization | Trees can be trained in parallel | Boosting iterations are sequential |
| Overfitting control | Bagging and tree constraints | Learning rate, tree constraints, early stopping |
| Prediction | Average tree predictions for regression | Sum of contributions from all learners |
