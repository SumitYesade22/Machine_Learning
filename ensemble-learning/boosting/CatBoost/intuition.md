# CatBoost

## 1. Introduction

CatBoost (Categorical Boosting) is a Gradient Boosting algorithm based on decision trees.

It is designed to handle categorical features efficiently and reduce prediction shift during boosting.

CatBoost builds decision trees sequentially, where each new tree attempts to correct errors made by the existing ensemble.

### Major Concepts

1. Ordered Target Statistics
2. Ordered Boosting
3. Symmetric (Oblivious) Trees
4. Categorical Feature Combinations
5. Numerical Feature Quantization

---

## 2. Ordered Target Statistics

### What is it?

Ordered Target Statistics is a technique used by CatBoost to convert categorical features into numerical representations using information from the target variable.

### Why is it needed?

Machine learning algorithms generally require numerical inputs. Instead of assigning arbitrary numerical values to categorical features, CatBoost creates numerical representations using their relationship with the target.

### How does it work?

1. CatBoost identifies categorical features.
2. It creates a random permutation of training observations.
3. For each observation, it considers only previous observations belonging to the same category.
4. It calculates a target-based statistic using their target values.
5. It applies prior-based smoothing to handle categories with few or no previous observations.
6. The resulting numerical representation is used during model training.

**General Formula:**

TS(c) = (Sum of previous target values for category c + a × Prior) / (Count of previous observations for category c + a)

Where:
- `c` = Category.
- `Prior` = Prior value used for smoothing.
- `a` = Prior weight.

### Example

Consider the following dataset:

| Customer | City | Churn |
|---|---|---:|
| C1 | Mumbai | 1 |
| C2 | Delhi | 0 |
| C3 | Mumbai | 0 |
| C4 | Delhi | 1 |
| C5 | Mumbai | 1 |

Assume the permutation is C1 → C2 → C3 → C4 → C5, with Prior = 0.5 and a = 1.

| Customer | City | Previous same-city targets | TS |
|---|---|---|---:|
| C1 | Mumbai | None | 0.50 |
| C2 | Delhi | None | 0.50 |
| C3 | Mumbai | 1 | 0.75 |
| C4 | Delhi | 0 | 0.25 |
| C5 | Mumbai | 1, 0 | 0.50 |

For C3:

TS = (1 + 0.5) / (1 + 1) = 0.75

The current observation's own target is not included in its statistic.

### Advantages

- Automatically converts categorical features into numerical representations.
- Captures relationships between categorical features and the target.
- Reduces direct target leakage through ordered calculation.
- Prior smoothing helps handle categories with very few observations.
- Reduces the need for manually applying traditional target encoding.

---

## 3. Ordered Boosting

### What is it?

Ordered Boosting is a boosting technique introduced in CatBoost to reduce prediction shift, which can occur in conventional Gradient Boosting.

### Why is it needed?

In conventional Gradient Boosting, predictions for training observations are generated using models trained on the same training dataset.

Since the model has already seen these observations and their targets, training predictions can have different statistical properties from predictions on unseen observations.

This difference can introduce prediction shift and contribute to overfitting.

### How does it work?

1. CatBoost creates a random permutation of training observations.
2. For each observation, it uses a model trained only on observations appearing before it in the permutation.
3. The current observation's target is excluded when generating its ordered training prediction.
4. Gradients or pseudo-residuals are calculated using these ordered predictions.
5. New decision trees are trained sequentially to improve the existing ensemble.
6. This process continues across boosting iterations.

### Example

Consider four observations in the following permutation:

A → B → C → D

| Observation | Data used to train its prediction model |
|---|---|
| A | No preceding observations |
| B | A |
| C | A, B |
| D | A, B, C |

For example, while generating the training prediction for C, its own target is not used to train the model producing that prediction.

CatBoost uses permutation-based prefix models to implement this idea. It does not mean that every observation gets a completely independent final ensemble.

### Advantages

- Reduces prediction shift.
- Reduces the risk of overfitting caused by biased training predictions.
- Helps reduce the difference between training and unseen-data prediction behaviour.
- Improves generalization in suitable datasets.

---

## 4. Symmetric Trees (Oblivious Decision Trees)

### What are they?

CatBoost commonly uses symmetric decision trees, also called Oblivious Trees.

In a symmetric tree, the same splitting condition is applied to all nodes at a particular depth.

This creates a balanced tree structure.

### Why is it needed?

Traditional decision trees can use different splitting conditions at different nodes at the same depth.

This can create irregular tree structures and make traversal more complex.

CatBoost uses symmetric trees to obtain a consistent structure that supports efficient prediction and execution.

### How does it work?

1. At a particular depth, CatBoost selects one splitting condition.
2. It applies the same splitting condition to all nodes at that depth.
3. Observations are divided into left and right branches according to the condition.
4. At the next depth, another splitting condition is selected and applied across all nodes.
5. This process continues until the maximum depth or another stopping condition is reached.

### Example

Suppose a tree has depth 2.

- Level 1: Age > 30?
- Level 2: Income > 50,000? (applied to every node at that level)

Every node at the same depth follows the same splitting condition.

### Advantages

- Produces balanced and consistent tree structures.
- Enables faster prediction through efficient tree traversal.
- Supports efficient model execution.
- Provides a predictable tree structure.

---

## 5. Categorical Feature Combinations

### What are they?

CatBoost can automatically create combinations of categorical features to capture interactions between them.

### Why are they needed?

Sometimes, a single categorical feature may not contain enough information to identify a useful pattern.

The relationship between multiple categorical features can be more informative than considering each feature independently.

### How does it work?

1. CatBoost identifies categorical features.
2. It considers useful combinations of categorical features.
3. These combinations are treated as new categorical representations.
4. Target Statistics can be calculated for these combined categories.
5. The resulting representations help the model capture feature interactions.

### Example

Consider a customer churn dataset:

| Customer | City | Membership | Churn |
|---|---|---|---:|
| C1 | Mumbai | Premium | 1 |
| C2 | Mumbai | Basic | 0 |
| C3 | Delhi | Premium | 0 |
| C4 | Delhi | Basic | 0 |

Individually, `City` and `Membership` may not capture the complete pattern.

CatBoost can consider a combined category:

- Mumbai + Premium
- Mumbai + Basic
- Delhi + Premium
- Delhi + Basic

This allows the model to capture relationships between the two categorical features.

### Advantages

- Captures interactions between categorical features.
- Can discover useful patterns automatically.
- Reduces the need for manually creating categorical interaction features.
- Can improve predictive performance when feature combinations contain useful information.

---

## 6. Numerical Feature Quantization

### What is it?

Numerical Feature Quantization is the process of converting continuous numerical values into a limited number of discrete bins.

CatBoost uses these bins to efficiently evaluate candidate splits.

### Why is it needed?

Evaluating every possible split point in continuous numerical features can be computationally expensive.

Quantization reduces the number of candidate split points and improves training efficiency.

### How does it work?

1. CatBoost analyses the distribution of numerical feature values.
2. It determines a set of borders to divide the values into bins.
3. Each numerical observation is assigned to a corresponding bin.
4. The model evaluates candidate splits using these bin boundaries.
5. The best split is selected based on the training objective.

### Example

Consider an Age feature:

`18, 20, 22, 25, 30, 35, 40, 45, 50`

Suppose quantization creates three bins:

| Bin | Age Range |
|---|---|
| Bin 1 | 18–25 |
| Bin 2 | 26–40 |
| Bin 3 | 41–50 |

Instead of evaluating every unique numerical value, the algorithm evaluates a limited number of candidate boundaries.

### Advantages

- Reduces the number of candidate split points.
- Improves training efficiency.
- Reduces memory requirements for numerical feature processing.
- Makes split finding more computationally efficient.

---

## 7. Disadvantages of CatBoost

1. **Training Speed:** CatBoost can be slower than LightGBM in some large tabular datasets, depending on the data and configuration.

2. **Memory Consumption:** Handling categorical features, permutations and intermediate representations can require additional memory.

3. **High Cardinality:** Features containing a very large number of unique categories can increase computational and memory requirements.

4. **Hyperparameter Tuning:** Parameters such as depth, learning rate, iterations and regularization require careful tuning.

5. **Interpretability:** Although individual symmetric trees have a structured form, an ensemble of many trees is difficult to interpret.

6. **Dataset Dependency:** CatBoost does not always outperform XGBoost or LightGBM. Performance depends on dataset characteristics, feature types and hyperparameter settings.

---

## 8. Key Takeaways

| Concept | Main Purpose |
|---|---|
| Ordered Target Statistics | Convert categorical features into numerical representations while reducing direct target leakage |
| Ordered Boosting | Reduce prediction shift during boosting |
| Symmetric Trees | Build balanced and efficient tree structures |
| Categorical Feature Combinations | Capture interactions between categorical features |
| Numerical Feature Quantization | Reduce candidate split points and improve efficiency |

**Overall:** CatBoost is particularly useful for tabular datasets containing categorical features. Its ordered techniques help reduce leakage-related issues, while symmetric trees and quantization support efficient training and prediction.