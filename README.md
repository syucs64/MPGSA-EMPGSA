# MPGSA and EMPGSA experiments

## Mathematical models

The model numbers follow Section 7 of *Proximal methods for structured nonsmooth optimization over Riemannian submanifolds*. In all three models, $X\in\mathbb R^{n\times p}$, $\lVert X\rVert_1$ is the sum of the absolute entries of $X$, and $\lVert X\rVert_{(K)}$ is the sum of its $K$ largest absolute entries.

**Model (77).** $\ell_1$-regularized trace ratio

$$
\min_{X^\top X=I_p}
\left\{\lambda\lVert X\rVert_1
-\frac{\operatorname{tr}(X^\top A_b X)}{\operatorname{tr}(X^\top A_w X)}\right\}.
$$

**Model (78).** Partial $\ell_1$-regularized trace ratio

$$
\min_{X^\top X=I_p}
\left\{\lambda\bigl(\lVert X\rVert_1-\lVert X\rVert_{(K)}\bigr)
-\frac{\operatorname{tr}(X^\top A_b X)}{\operatorname{tr}(X^\top A_w X)}\right\}.
$$

**Model (79).** Partial $\ell_1$ regularization with a nonsmooth numerator

$$
\min_{X^\top X=I_p}
\left\{\lambda\bigl(\lVert X\rVert_1-\lVert X\rVert_{(K)}\bigr)
-\frac{\lVert A_b^{1/2}X\rVert_1^2}{\operatorname{tr}(X^\top A_w X)}\right\}.
$$

## Experiment scripts

- [entrance__4_classification_Experiment4.m](entrance__4_classification_Experiment4.m) runs the four-class classification tests for models (77) and (78) in Experiment 1 (Table 1).
- [entrance_compare_Experiment2.m](entrance_compare_Experiment2.m) runs Experiment 2 (Table 2), which uses constructed instances of model (78) with $p=1$.
- [entrance_nonsmooth_f_Experiment3.m](entrance_nonsmooth_f_Experiment3.m) runs the four-class classification test for model (79) in Experiment 1 (Table 1).

The scripts for models (77) and (78) and for model (79) use identical training data, test data, and initial points in each corresponding trial.
