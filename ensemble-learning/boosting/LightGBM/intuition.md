# LightGBM (Light Gradient Boosting Machine)

## 1. Introduction

LightGBM is an optimized Gradient Boosting framework developed by Microsoft.

It uses decision trees as base learners and builds them sequentially, where each new tree attempts to correct the errors made by the existing ensemble.

LightGBM is designed to provide faster training, lower memory consumption and better scalability, especially on large tabular datasets.

### Major Concepts

1. Histogram-Based Learning
2. Leaf-Wise Tree Growth
3. Gradient-Based One-Side Sampling (GOSS)
4. Exclusive Feature Bundling (EFB)

---

## 2. Histogram-Based Learning

### What is it?

Histogram-Based Learning is a technique that converts continuous numerical feature values into a limited number of discrete bins.

Instead of evaluating every unique feature value as a possible split point, LightGBM evaluates splits using bin boundaries.

### Why is it needed?

Traditional split finding can be computationally expensive because it may require evaluating many possible split points.

For features containing numerous unique values, this increases training time and memory consumption.

### How does it work?

1. LightGBM analyses the distribution of numerical feature values.
2. It divides the values into a limited number of bins.
3. Each observation is assigned to its corresponding bin.
4. It constructs histograms containing gradient and Hessian statistics for the bins.
5. It evaluates candidate splits using these histogram statistics.
6. The split with the highest Gain is selected.

LightGBM also uses Histogram Subtraction, where the histogram of one child node can be calculated by subtracting the other child's histogram from the parent's histogram.

### Example

Consider an Age feature:

`18, 20, 22, 25, 30, 35, 40, 45, 50`

Suppose LightGBM creates three bins:

| Bin | Age Range |
|---|---|
| Bin 1 | 18–25 |
| Bin 2 | 26–40 |
| Bin 3 | 41–50 |

Instead of evaluating every unique numerical value, the algorithm evaluates candidate splits using the bin boundaries.

### Advantages

- Reduces the number of candidate split points.
- Improves training speed.
- Reduces memory consumption.
- Histogram subtraction further reduces computational work.

---

## 3. Leaf-Wise Tree Growth

### What is it?

Leaf-Wise Growth is a tree-building strategy in which LightGBM selects the leaf with the maximum potential loss reduction and splits it.

Unlike traditional level-wise growth, which splits nodes level by level, leaf-wise growth focuses on the leaf providing the highest Gain.

### Why is it needed?

Level-wise growth may split multiple nodes at the same depth, even when some splits provide very little improvement.

Leaf-wise growth prioritizes the most beneficial split, potentially reducing the training loss more efficiently.

### How does it work?

1. LightGBM starts with a root node.
2. It evaluates possible splits for the current leaves.
3. It calculates the Gain for each candidate split using gradient and Hessian statistics.
4. It identifies the leaf whose best available split provides the maximum Gain.
5. It splits that leaf into two child leaves.
6. It repeats this process until a stopping condition is reached.

**Gain Calculation:**

Gain = 1/2 × [G_L² / (H_L + λ) + G_R² / (H_R + λ) - G² / (H + λ)] - γ

Where:

- `G` = Sum of gradients.
- `H` = Sum of Hessians.
- `G_L, G_R` = Gradient sums of left and right child leaves.
- `H_L, H_R` = Hessian sums of left and right child leaves.
- `λ` = L2 regularization.
- `γ` = Split penalty.

### Example

Suppose the current tree has three leaves:

| Leaf | Best Available Gain |
|---|---:|
| Leaf A | 12 |
| Leaf B | 25 |
| Leaf C | 8 |

LightGBM selects Leaf B because its best split provides the maximum Gain.

After splitting Leaf B, the resulting child leaves become candidates for subsequent splits.

### Stopping Conditions

Tree growth can stop when:

- Maximum number of leaves (`num_leaves`) is reached.
- Maximum depth (`max_depth`) is reached.
- Best available Gain is below `min_gain_to_split`.
- A valid split cannot be found.
- Minimum data requirements for child leaves are not satisfied.

### Advantages

- Reduces loss efficiently by prioritizing high-Gain splits.
- Can achieve strong predictive performance.
- Often requires fewer splits to achieve a given loss reduction.
- Works efficiently on large tabular datasets.

**Limitation:** Leaf-wise growth can create deep and asymmetric trees, increasing the risk of overfitting. Parameters such as `num_leaves`, `max_depth` and `min_data_in_leaf` help control tree complexity.

---

## 4. Gradient-Based One-Side Sampling (GOSS)

### What is it?

GOSS is a sampling technique that selects training observations based on the magnitude of their gradients.

It retains observations with large absolute gradients and randomly samples a portion of observations with small absolute gradients.

### Why is it needed?

Not all training observations contribute equally to model improvement.

Observations with large absolute gradients generally indicate that the model still needs significant correction for those samples.

Processing every observation during sampling-based training can increase computational cost.

GOSS reduces the number of observations used for split evaluation while preserving important gradient information approximately.

### How does it work?

1. LightGBM calculates gradients for training observations.
2. It ranks observations based on the absolute magnitude of their gradients.
3. It retains all observations with large absolute gradients.
4. It randomly selects a portion of observations with small absolute gradients.
5. It assigns higher weights to the selected low-gradient observations.
6. It uses the retained observations and their weighted gradient/Hessian contributions for split evaluation.

**Reweighting Formula:**

Weight = (1 - a) / b

Where:

- `a` = Fraction of high-gradient observations retained.
- `b` = Fraction of low-gradient observations sampled.

### Example

Suppose the dataset contains 10,000 observations:

| Sample Type | Total Observations | Selected Observations |
|---|---:|---:|
| High Gradient | 2,000 | 2,000 |
| Low Gradient | 8,000 | 2,000 |
| Total | 10,000 | 4,000 |

Here:

- `a = 0.20`
- `b = 0.25`

Reweighting factor:

Weight = (1 - 0.20) / 0.25 = 3.2

Therefore, the selected low-gradient observations receive a weight of 3.2.

This compensates approximately for the low-gradient observations that were not selected.

### Advantages

- Reduces the number of observations used for split evaluation.
- Can reduce training computation.
- Retains all high-gradient observations.
- Reweighting helps preserve the contribution of sampled low-gradient observations.

---

## 5. Exclusive Feature Bundling (EFB)

### What is it?

Exclusive Feature Bundling is a technique that combines mutually exclusive sparse features into a single bundled feature.

Mutually exclusive features are features that are rarely or never non-zero simultaneously.

### Why is it needed?

High-dimensional datasets, especially those containing one-hot encoded categorical features, can contain many sparse features.

Most values in these features are zero.

Processing thousands of sparse features independently can increase memory consumption and computational requirements.

### How does it work?

1. LightGBM identifies sparse features.
2. It analyses which features are mutually exclusive.
3. It groups compatible features into bundles.
4. It assigns non-overlapping bin ranges to the features within a bundle.
5. It processes the bundled representation instead of handling every original feature independently.

### Example

Consider one-hot encoded city features:

| Customer | Mumbai | Delhi | Pune |
|---|---:|---:|---:|
| C1 | 1 | 0 | 0 |
| C2 | 0 | 1 | 0 |
| C3 | 0 | 0 | 1 |
| C4 | 1 | 0 | 0 |
| C5 | 0 | 1 | 0 |

Since a customer belongs to only one city, these features are mutually exclusive.

LightGBM can bundle them into a single feature using separate bin ranges.

Conceptually:

| Customer | Bundled City Feature |
|---|---:|
| C1 | 1 |
| C2 | 2 |
| C3 | 3 |
| C4 | 1 |
| C5 | 2 |

Here, the encoded values represent different original features.

### Advantages

- Reduces the effective number of features.
- Reduces memory consumption.
- Improves efficiency when processing sparse features.
- Particularly useful for high-dimensional sparse datasets.

**Note:** Features do not have to be perfectly mutually exclusive. LightGBM can also bundle features with limited conflicts, although bundling is most effective when conflicts are minimal.

---

## 6. Disadvantages of LightGBM

1. **Overfitting:** Leaf-wise growth can create deep and complex trees, especially on small datasets.

2. **Hyperparameter Sensitivity:** Parameters such as `num_leaves`, `max_depth`, `learning_rate` and `min_data_in_leaf` require careful tuning.

3. **Small Datasets:** LightGBM may not always perform well on small datasets without appropriate regularization and parameter tuning.

4. **Categorical Feature Handling:** Although LightGBM supports categorical features, its categorical handling may require more careful configuration than CatBoost in some situations.

5. **Interpretability:** An ensemble containing many decision trees is difficult to interpret directly.

6. **Training Behaviour:** Its aggressive leaf-wise growth can sometimes produce complex trees and poor generalization if tree complexity is not controlled.

---

## 7. Important Hyperparameters

| Parameter | Purpose |
|---|---|
| `n_estimators` | Number of boosting trees |
| `learning_rate` | Contribution of each new tree |
| `num_leaves` | Maximum number of leaves per tree |
| `max_depth` | Maximum tree depth |
| `min_child_samples` | Minimum number of observations required in a leaf |
| `max_bin` | Maximum number of bins for numerical features |
| `subsample` | Fraction of training observations used for bagging |
| `colsample_bytree` | Fraction of features used per tree |
| `reg_alpha` | L1 regularization |
| `reg_lambda` | L2 regularization |

---

## 8. Key Takeaways

| Concept | Main Purpose |
|---|---|
| Histogram-Based Learning | Reduce split-search computation |
| Leaf-Wise Growth | Prioritize splits with maximum Gain |
| GOSS | Reduce training observations using gradient-based sampling |
| EFB | Bundle mutually exclusive sparse features |

**Overall:** LightGBM is an efficient Gradient Boosting framework that uses histogram-based split finding, leaf-wise growth and data optimizations to achieve fast training and strong performance on large tabular datasets.