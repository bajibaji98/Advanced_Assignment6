"""
interpret.py
Produces feature importances, permutation importance, and PDP/ICE plots.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance, PartialDependenceDisplay


def model_feature_importance(pipeline, feature_names, out_png):
    """Plot model-specific feature importances."""
    clf = pipeline.named_steps["clf"]

    if not hasattr(clf, "feature_importances_"):
        raise RuntimeError("Model does not expose feature_importances_ attribute.")

    importances = clf.feature_importances_
    inds = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 4))
    plt.bar([feature_names[i] for i in inds], importances[inds])
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def permutation_importance_plot(pipeline, X_test, y_test, feature_names, out_png, n_repeats=20):
    """Plot permutation-based feature importance."""
    result = permutation_importance(
        pipeline, X_test, y_test, n_repeats=n_repeats, random_state=42
    )

    inds = np.argsort(result.importances_mean)[::-1]

    plt.figure(figsize=(8, 4))
    plt.bar([feature_names[i] for i in inds], result.importances_mean[inds])
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def pdp_and_ice(pipeline, X, features, out_png_prefix):
    """
    Generate PDP for multiple features and ICE for the first feature.
    """
    for feat in features:
        display = PartialDependenceDisplay.from_estimator(
            pipeline, X, [feat], kind="average"
        )
        plt.tight_layout()
        out_png = f"{out_png_prefix}_pdp_{feat}.png"
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        plt.savefig(out_png)
        plt.close()

    # ICE for the first feature
    feat = features[0]
    display = PartialDependenceDisplay.from_estimator(
        pipeline, X, [feat], kind="both",
        ice_lines_kw={"alpha": 0.1},
        pd_line_kw={"linewidth": 3}
    )
    out_png = f"{out_png_prefix}_ice_{feat}.png"
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
