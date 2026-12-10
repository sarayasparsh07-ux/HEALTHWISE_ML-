"""
================================================================================
HEALTHWISE - FIGURE GENERATION
Every chart is fully labelled: title, axis labels, units, legend where needed.
================================================================================
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix
import healthwise_core as hc
from healthwise_core import RANDOM_STATE, TEST_SIZE, TIERS, FEATURES, CLF_DEPTH

os.makedirs("figures", exist_ok=True)
with open("results/results.json") as _fh:
    R = json.load(_fh)
final = pd.read_csv("data/healthwise_enriched.csv")
# aliases: the export now names OOF and deployment columns explicitly
for src, dst in [("oof_predicted_tier", "predicted_tier"),
                 ("oof_predicted_cost", "predicted_cost"),
                 ("oof_estimated_premium", "final_premium")]:
    if src in final.columns and dst not in final.columns:
        final[dst] = final[src]
clean_df = pd.read_csv("data/healthwise_cleaned.csv")

NAVY, SKY = "#1B4965", "#5FA8D3"
GOOD, MID, BAD = "#2A9D8F", "#E9C46A", "#C1444F"
TIER_C = {"Low": GOOD, "Medium": MID, "High": BAD}
SMK_C = {"no": GOOD, "yes": BAD}
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.labelsize": 10, "figure.facecolor": "white",
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight"})
money = FuncFormatter(lambda x, p: f"${x:,.0f}")


def save(fig, name):
    fig.savefig(f"figures/{name}.png", facecolor="white")
    plt.close(fig)
    print("  figures/" + name + ".png")


# -------------------------------------------------- 1. target distribution --
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
sns.histplot(clean_df.annual_charge, kde=True, bins=40, color=NAVY, ax=ax[0])
ax[0].axvline(clean_df.annual_charge.mean(), color=BAD, ls="--", lw=2,
              label=f"Mean ${clean_df.annual_charge.mean():,.0f}")
ax[0].axvline(clean_df.annual_charge.median(), color=GOOD, ls="--", lw=2,
              label=f"Median ${clean_df.annual_charge.median():,.0f}")
ax[0].set(title=f"Distribution of Annual Charge (skew = {clean_df.annual_charge.skew():.2f})",
          xlabel="Annual medical charge (USD)", ylabel="Number of customers")
ax[0].xaxis.set_major_formatter(money); ax[0].legend(frameon=True)
sns.histplot(np.log(clean_df.annual_charge), kde=True, bins=40, color=SKY, ax=ax[1])
ax[1].set(title=f"Log-transformed Charge (skew = {np.log(clean_df.annual_charge).skew():.2f})",
          xlabel="log(Annual medical charge)", ylabel="Number of customers")
fig.suptitle("Target Variable: Annual Charge is Right-Skewed and Bimodal",
             fontsize=13, fontweight="bold", y=1.02)
save(fig, "01_target_distribution")

# ------------------------------------------------------- 2. smoker effect ---
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
sns.boxplot(data=clean_df, x="smoker", y="annual_charge", hue="smoker",
            palette=SMK_C, ax=ax[0], legend=False, order=["no", "yes"])
ax[0].set(title="Annual Charge by Smoker Status", xlabel="Smoker",
          ylabel="Annual medical charge (USD)"); ax[0].yaxis.set_major_formatter(money)
sns.violinplot(data=clean_df, x="smoker", y="annual_charge", hue="smoker",
               palette=SMK_C, ax=ax[1], legend=False, order=["no", "yes"], cut=0)
ax[1].set(title="Charge Density by Smoker Status", xlabel="Smoker",
          ylabel="Annual medical charge (USD)"); ax[1].yaxis.set_major_formatter(money)
h = R["hypothesis"]
means = [h["mean_nonsmoker"], h["mean_smoker"]]
b = ax[2].bar(["Non-smoker", "Smoker"], means, color=[GOOD, BAD], width=.6)
for r_, v in zip(b, means):
    ax[2].text(r_.get_x() + r_.get_width() / 2, v + 800, f"${v:,.0f}",
               ha="center", fontweight="bold")
ax[2].set(title=f"Mean Charge: Smokers Cost {h['ratio']:.2f}x More",
          xlabel="Smoker status", ylabel="Mean annual charge (USD)",
          ylim=(0, max(means) * 1.18))
ax[2].yaxis.set_major_formatter(money)
ax[2].annotate(f"Gap = ${h['abs_diff']:,.0f}\nWelch t = {h['smoker_t']:.1f}, p < 0.001\nCohen's d = {h['cohens_d']:.2f}",
               xy=(.5, .62), xycoords="axes fraction", ha="center", fontsize=9,
               bbox=dict(boxstyle="round,pad=0.4", fc="#FFF4E6", ec=BAD))
fig.suptitle("Smoking is the Single Largest Driver of Medical Cost",
             fontsize=13, fontweight="bold", y=1.02)
save(fig, "02_smoker_effect")

# ---------------------------------------------------- 3. feature audit ------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
pv = pd.Series(R["pearson_vs_charge"]).sort_values()
cols = [BAD if abs(v) < .1 else NAVY for v in pv.values]
ax[0].barh(pv.index, pv.values, color=cols)
ax[0].axvline(0, color="black", lw=.8)
for i, v in enumerate(pv.values):
    ax[0].text(v + (.012 if v >= 0 else -.012), i, f"{v:+.3f}", va="center",
               ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
ax[0].set(title="Numeric Features vs Annual Charge (Pearson r)",
          xlabel="Correlation with annual charge", ylabel="Feature",
          xlim=(-.4, .55))
ax[0].annotate("lucky_number ~ 0\n→ pure noise", xy=(-.031, 1), xytext=(-.30, 2.3),
               fontsize=8.5, color=BAD, arrowprops=dict(arrowstyle="->", color=BAD))
ca = pd.DataFrame(R["categorical_audit"]).T.sort_values("spread_pct")
c2 = [GOOD if p < .05 else BAD for p in ca["anova_p"]]
ax[1].barh(ca.index, ca["spread_pct"], color=c2)
for i, (s, p) in enumerate(zip(ca["spread_pct"], ca["anova_p"])):
    ax[1].text(s + 1.5, i, f"p={p:.3f}" + ("  ✓" if p < .05 else "  ✗"),
               va="center", fontsize=8.5,
               fontweight="bold", color=GOOD if p < .05 else BAD)
ax[1].set(title="Categorical Features: Apparent Spread vs Statistical Significance",
          xlabel="Spread of group mean charge (% of overall mean)", ylabel="",
          xlim=(0, 138))
ax[1].annotate("THE ZODIAC TRAP:\n17.5% spread looks big,\nbut ANOVA p = 0.82 → noise",
               xy=(18, 5), xytext=(52, 2.0), fontsize=8.5, color=BAD,
               arrowprops=dict(arrowstyle="->", color=BAD, connectionstyle="arc3,rad=-0.25"),
               bbox=dict(boxstyle="round,pad=0.35", fc="#FFF4E6", ec=BAD))
fig.suptitle("Feature Audit: Evidence for Dropping Useless Columns",
             fontsize=13, fontweight="bold", y=1.03)
save(fig, "03_feature_audit")

# ------------------------------------------------- 4. zodiac trap detail ----
fig, ax = plt.subplots(figsize=(11, 4.4))
z = clean_df.groupby("zodiac_sign")["annual_charge"].agg(["mean", "count", "sem"]).sort_values("mean")
ax.bar(z.index, z["mean"], yerr=1.96 * z["sem"], color=SKY, edgecolor=NAVY,
       capsize=4, error_kw=dict(lw=1.2, ecolor=NAVY))
ax.axhline(clean_df.annual_charge.mean(), color=BAD, ls="--", lw=2,
           label=f"Overall mean ${clean_df.annual_charge.mean():,.0f}")
for i, (m, c) in enumerate(zip(z["mean"], z["count"])):
    ax.text(i, 1200, f"n={c}", ha="center", fontsize=8, color="white", fontweight="bold")
ax.set(title="The Zodiac Trap: Every 95% Confidence Interval Overlaps the Overall Mean",
       xlabel="Zodiac sign", ylabel="Mean annual charge (USD)")
ax.yaxis.set_major_formatter(money)
plt.xticks(rotation=40, ha="right")
ax.legend()
ax.annotate(f"ANOVA F={R['categorical_audit']['zodiac_sign']['anova_F']:.2f}, "
            f"p={R['categorical_audit']['zodiac_sign']['anova_p']:.2f} "
            "→ differences are indistinguishable from random sampling noise",
            xy=(.5, -.42), xycoords="axes fraction", ha="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFF4E6", ec=BAD))
save(fig, "04_zodiac_trap")

# ------------------------------------------------- 5. correlation + VIF -----
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
nf = ["age", "bmi", "weight_kg", "children", "exercise_freq", "lucky_number", "annual_charge"]
sns.heatmap(clean_df[nf].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, ax=ax[0], cbar_kws={"label": "Pearson r"}, linewidths=.5)
ax[0].set_title("Pearson Correlation Matrix (numeric features)")
vb = pd.Series(R["vif_before"]); va = pd.Series(R["vif_after"])
x = np.arange(len(vb)); w = .38
ax[1].bar(x - w / 2, vb.values, w, label="Before (weight_kg kept)", color=BAD)
ax[1].bar(x + w / 2, [va.get(i, 0) for i in vb.index], w,
          label="After (weight_kg dropped)", color=GOOD)
ax[1].axhline(5, color="black", ls="--", lw=1.2, label="VIF = 5 threshold")
ax[1].axhline(10, color="black", ls=":", lw=1.2, label="VIF = 10 threshold")
for i, v in enumerate(vb.values):
    if v > 5: ax[1].text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
ax[1].set(title="Multicollinearity Collapses Once weight_kg is Dropped",
          xlabel="Feature", ylabel="Variance Inflation Factor (VIF)", yscale="log")
ax[1].set_xticks(x); ax[1].set_xticklabels(vb.index, rotation=25, ha="right")
ax[1].legend(fontsize=8)
fig.suptitle("Redundancy Diagnostics: bmi and weight_kg Carry the Same Information (r = 0.987)",
             fontsize=13, fontweight="bold", y=1.03)
save(fig, "05_correlation_vif")

# ------------------------------------------- 6. univariate EDA panel --------
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
specs = [("age", "Age (years)", NAVY), ("bmi", "Body Mass Index (kg/m²)", SKY),
         ("exercise_freq", "Workouts per week", GOOD),
         ("children", "Number of dependents", MID),
         ("health_score", "Health Score (0-100)", NAVY),
         ("final_premium", "Final premium (USD)", BAD)]
for axx, (c, lbl, col) in zip(axes.ravel(), specs):
    sns.histplot(final[c], kde=(final[c].nunique() > 8), bins=28, color=col, ax=axx)
    axx.axvline(final[c].mean(), color="black", ls="--", lw=1.4,
                label=f"Mean {final[c].mean():,.1f}")
    axx.set(title=f"{lbl}  (skew {final[c].skew():+.2f})", xlabel=lbl,
            ylabel="Number of customers")
    axx.legend(fontsize=8)
    if c == "final_premium": axx.xaxis.set_major_formatter(money)
fig.suptitle("Univariate Distributions of Key Modelling and Output Variables",
             fontsize=13, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "06_univariate_panel")

# --------------------------------------------- 7. bivariate relationships ---
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
a = axes[0, 0]
for s, c in SMK_C.items():
    d = final[final.smoker == s]
    a.scatter(d.age, d.annual_charge, s=11, alpha=.55, color=c,
              label=f"Smoker = {s}")
a.set(title="Age vs Annual Charge, split by Smoker", xlabel="Age (years)",
      ylabel="Annual charge (USD)"); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)

a = axes[0, 1]
for s, c in SMK_C.items():
    d = final[final.smoker == s]
    a.scatter(d.bmi, d.annual_charge, s=11, alpha=.55, color=c, label=f"Smoker = {s}")
a.set(title="BMI vs Annual Charge, split by Smoker", xlabel="BMI (kg/m²)",
      ylabel="Annual charge (USD)"); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)

a = axes[0, 2]
for s, c in SMK_C.items():
    d = final[final.smoker == s]
    a.scatter(d.health_score, d.annual_charge, s=11, alpha=.55, color=c, label=f"Smoker = {s}")
rho = stats.spearmanr(final.health_score, final.annual_charge)[0]
a.set(title=f"Health Score vs Annual Charge (Spearman ρ = {rho:.2f})",
      xlabel="Health Score (0-100, higher = healthier)", ylabel="Annual charge (USD)")
a.yaxis.set_major_formatter(money); a.legend(fontsize=8)

a = axes[1, 0]
sns.boxplot(data=final, x="risk_tier", y="annual_charge", order=TIERS,
            hue="risk_tier", palette=TIER_C, ax=a, legend=False)
a.set(title="Annual Charge by Risk Tier (near-perfect separation)",
      xlabel="Risk tier", ylabel="Annual charge (USD)"); a.yaxis.set_major_formatter(money)

a = axes[1, 1]
sns.boxplot(data=final, x="bmi_category", y="annual_charge",
            order=["Underweight", "Normal", "Overweight", "Obese"],
            hue="bmi_category", palette="YlOrRd", ax=a, legend=False)
a.set(title="Annual Charge by WHO BMI Category", xlabel="BMI category",
      ylabel="Annual charge (USD)"); a.yaxis.set_major_formatter(money)
plt.setp(a.get_xticklabels(), rotation=15)

a = axes[1, 2]
g = final.groupby("children")["annual_charge"].mean()
a.bar(g.index.astype(str), g.values, color=SKY, edgecolor=NAVY)
for i, v in enumerate(g.values):
    a.text(i, v + 400, f"${v:,.0f}", ha="center", fontsize=8.5, fontweight="bold")
a.set(title="Mean Annual Charge by Number of Dependents",
      xlabel="Number of dependents", ylabel="Mean annual charge (USD)")
a.yaxis.set_major_formatter(money)
fig.suptitle("Bivariate Analysis: What Actually Moves Medical Cost",
             fontsize=13, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "07_bivariate_panel")

# ------------------------------------------------- 8. multivariate ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
a = axes[0]
sc = a.scatter(final.age, final.bmi, c=final.annual_charge, s=18,
               cmap="RdYlGn_r", alpha=.8)
plt.colorbar(sc, ax=a, label="Annual charge (USD)", format=money)
a.set(title="Age × BMI × Charge", xlabel="Age (years)", ylabel="BMI (kg/m²)")

a = axes[1]
piv = final.pivot_table(index="age_group", columns="bmi_category",
                        values="annual_charge", aggfunc="mean", observed=True)
sns.heatmap(piv, annot=True, fmt=",.0f", cmap="YlOrRd", ax=a,
            cbar_kws={"label": "Mean annual charge (USD)"}, linewidths=.5)
a.set(title="Mean Charge by Age Group × BMI Category",
      xlabel="BMI category", ylabel="Age group")

a = axes[2]
piv2 = final.pivot_table(index="age_group", columns="smoker",
                         values="annual_charge", aggfunc="mean", observed=True)
piv2.plot(kind="bar", ax=a, color=[GOOD, BAD], edgecolor="white", width=.78)
a.set(title="Mean Charge by Age Group and Smoker Status",
      xlabel="Age group", ylabel="Mean annual charge (USD)")
a.yaxis.set_major_formatter(money)
a.legend(title="Smoker", fontsize=8); plt.setp(a.get_xticklabels(), rotation=0)
fig.suptitle("Multivariate Interactions: Risk Compounds Rather Than Adds",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "08_multivariate")

# --------------------------------------------- 9. health score -------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
a = axes[0]
w = pd.Series(R["health_weights"]).sort_values()
bars = a.barh(w.index, w.values * 100, color=[SKY, MID, NAVY, BAD][:len(w)])
for i, v in enumerate(w.values * 100):
    a.text(v + .8, i, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9)
a.set(title="Health Score Weights (data-derived)", xlabel="Weight (% of score)",
      ylabel="Health metric", xlim=(0, 56))
a = axes[1]
sns.histplot(final.health_score, bins=32, kde=True, color=NAVY, ax=a)
for th, lb in [(35, "Fair"), (55, "Good"), (75, "Excellent")]:
    a.axvline(th, color=BAD, ls="--", lw=1.2)
    a.text(th + 1, a.get_ylim()[1] * .9, lb, fontsize=8, color=BAD, rotation=90)
a.set(title=f"Health Score Distribution (mean {final.health_score.mean():.1f})",
      xlabel="Health Score (0-100, higher = healthier)", ylabel="Number of customers")
a = axes[2]
hb = final.groupby("health_band", observed=True).agg(
    n=("age", "size"), charge=("annual_charge", "mean")).reindex(
    ["Poor", "Fair", "Good", "Excellent"])
bars = a.bar(hb.index, hb["charge"], color=[BAD, "#E8825F", MID, GOOD])
for i, (v, nn) in enumerate(zip(hb["charge"], hb["n"])):
    a.text(i, v + 700, f"${v:,.0f}\n(n={int(nn)})", ha="center", fontsize=8.5,
           fontweight="bold")
a.set(title="Mean Annual Charge by Health Band", xlabel="Health band",
      ylabel="Mean annual charge (USD)", ylim=(0, hb["charge"].max() * 1.25))
a.yaxis.set_major_formatter(money)
fig.suptitle("Health Score: Construction and Validation Against Observed Cost",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "09_health_score")

# ----------------------------------------- 10. smoker deep comparison -------
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
a = axes[0]
cnt = final.smoker.value_counts().reindex(["no", "yes"])
b = a.bar(["Non-smoker", "Smoker"], cnt.values, color=[GOOD, BAD], width=.6)
for r_, v in zip(b, cnt.values):
    a.text(r_.get_x() + r_.get_width() / 2, v + 12,
           f"{v}\n({v/len(final)*100:.1f}%)", ha="center", fontweight="bold", fontsize=9)
a.set(title="Portfolio Composition", xlabel="Smoker status",
      ylabel="Number of customers", ylim=(0, cnt.max() * 1.25))
a = axes[1]
sns.violinplot(data=final, x="smoker", y="health_score", hue="smoker",
               palette=SMK_C, ax=a, order=["no", "yes"], legend=False, cut=0)
a.set(title="Health Score by Smoker Status", xlabel="Smoker",
      ylabel="Health Score (0-100)")
a = axes[2]
sns.boxplot(data=final, x="smoker", y="final_premium", hue="smoker",
            palette=SMK_C, ax=a, order=["no", "yes"], legend=False)
a.set(title="Final Premium by Smoker Status", xlabel="Smoker",
      ylabel="Final premium (USD)"); a.yaxis.set_major_formatter(money)
a = axes[3]
st = pd.DataFrame(R["smoker_table"])
lbl = ["Mean\nHealth Score", "Mean\nCharge ($k)", "Mean\nPremium ($k)"]
nonv = [st.loc["no", "mean_health"], st.loc["no", "mean_charge"] / 1000,
        st.loc["no", "mean_premium"] / 1000]
smkv = [st.loc["yes", "mean_health"], st.loc["yes", "mean_charge"] / 1000,
        st.loc["yes", "mean_premium"] / 1000]
x = np.arange(3); w_ = .38
a.bar(x - w_ / 2, nonv, w_, label="Non-smoker", color=GOOD)
a.bar(x + w_ / 2, smkv, w_, label="Smoker", color=BAD)
for i, (n_, s_) in enumerate(zip(nonv, smkv)):
    a.text(i - w_ / 2, n_ + 1, f"{n_:.1f}", ha="center", fontsize=8, fontweight="bold")
    a.text(i + w_ / 2, s_ + 1, f"{s_:.1f}", ha="center", fontsize=8, fontweight="bold")
a.set(title="Quantified Smoker Gap", xlabel="Metric", ylabel="Value")
a.set_xticks(x); a.set_xticklabels(lbl, fontsize=8); a.legend(fontsize=8)
fig.suptitle("Smoker vs Non-Smoker: Quantified Across Health, Cost and Price",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "10_smoker_analysis")

# ------------------------------------------- 11. classification results -----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
cm = np.array(R["clf_best"]["confusion_matrix"])
a = axes[0]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=a,
            xticklabels=TIERS, yticklabels=TIERS, cbar_kws={"label": "Customers"},
            linewidths=.5)
a.set(title=f"Confusion Matrix — {R['clf_best']['name']}\nTest accuracy = {R['clf_best']['test_acc']:.1%}",
      xlabel="Predicted risk tier", ylabel="Actual risk tier")
a = axes[1]
cc = pd.DataFrame(R["classification_comparison"])
cc["cv_mean"] = cc["cv_mean"].astype(float)
x = np.arange(len(cc)); w_ = .38
a.bar(x - w_ / 2, cc.train_acc, w_, label="Train accuracy", color=SKY)
a.bar(x + w_ / 2, cc.cv_mean, w_, label="CV accuracy (train only)", color=NAVY)
a.set(title="Stage-1 Model Comparison (train-partition CV)",
      xlabel="Model", ylabel="Accuracy",
      ylim=(.6, 1.05))
a.set_xticks(x); a.set_xticklabels([m.replace(" (", "\n(") for m in cc.model],
                                   rotation=30, ha="right", fontsize=7.5)
a.legend(fontsize=8)
a = axes[2]
rep = R["clf_best"]["report"]
met = pd.DataFrame({t: {k: rep[t][k] for k in ["precision", "recall", "f1-score"]}
                    for t in TIERS}).T
met.plot(kind="bar", ax=a, color=[NAVY, SKY, GOOD], edgecolor="white", width=.78)
a.set(title="Per-Tier Precision / Recall / F1", xlabel="Risk tier",
      ylabel="Score", ylim=(0, 1.15))
a.legend(fontsize=8, ncol=3); plt.setp(a.get_xticklabels(), rotation=0)
for c_ in a.containers: a.bar_label(c_, fmt="%.2f", fontsize=7, padding=1)
fig.suptitle("Stage 1 — Risk-Tier Classification Performance",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "11_classification")

# ------------------------------------------- 12. two-stage vs global --------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
RA = R["repeated_cv"]["final"]["A_analytical"]
BM = RA["by_method"]
HVf = RA["vs_flat"]["Two-stage, hard routing"]
a = axes[0]
labels = ["Global\n(flat model)", "Two-stage\n(predicted tier)", "Two-stage\n(true tier,\nBENCHMARK)"]
keys_ = ["Flat regression", "Two-stage, hard routing", "Oracle tier (BENCHMARK ONLY)"]
maes = [BM[k]["MAE"]["mean"] for k in keys_]
errs = [[BM[k]["MAE"]["mean"] - BM[k]["MAE"]["min"] for k in keys_],
        [BM[k]["MAE"]["max"] - BM[k]["MAE"]["mean"] for k in keys_]]
b = a.bar(labels, maes, color=[BAD, GOOD, SKY], width=.6, yerr=errs, capsize=4,
          ecolor="#333333")
for r_, v in zip(b, maes):
    a.text(r_.get_x() + r_.get_width() / 2, v + 130, f"${v:,.0f}", ha="center",
           fontweight="bold", fontsize=9.5)
a.set(title="MAE, 10x5 Repeated Nested CV (bars: repetition range)", xlabel="Pricing approach",
      ylabel="MAE (USD)", ylim=(0, max(maes) * 1.2))
a.yaxis.set_major_formatter(money)
a.annotate(f"{HVf['improvement_pct_point']:.0f}% error reduction\n(95% CI "
           f"{HVf['improvement_pct_CI95'][0]:.0f}-{HVf['improvement_pct_CI95'][1]:.0f}%)",
           xy=(1.25, maes[1] * .55), xytext=(1.30, maes[0] * .58), fontsize=9, color=GOOD,
           fontweight="bold", ha="left",
           arrowprops=dict(arrowstyle="->", color=GOOD, connectionstyle="arc3,rad=0.2"))
a = axes[1]
r2s = [BM[k]["R2"]["mean"] for k in keys_]
b = a.bar(labels, r2s, color=[BAD, GOOD, SKY], width=.6)
for r_, v in zip(b, r2s):
    a.text(r_.get_x() + r_.get_width() / 2, v + .015, f"{v:.3f}", ha="center",
           fontweight="bold", fontsize=9.5)
a.set(title="R² — Variance Explained (10x5 CV mean)", xlabel="Pricing approach", ylabel="R²",
      ylim=(0, 1.1))
a = axes[2]
pt = pd.DataFrame(R["per_tier"]).T
x = np.arange(len(pt)); w_ = .38
a.bar(x - w_ / 2, pt["simple_R2"].astype(float), w_,
      label="Simple (1 feature)", color=MID)
a.bar(x + w_ / 2, pt["multiple_R2"].astype(float), w_,
      label="Multiple (all features)", color=NAVY)
for i, (s_, m_) in enumerate(zip(pt["simple_R2"].astype(float),
                                 pt["multiple_R2"].astype(float))):
    a.text(i - w_ / 2, s_ + .02, f"{s_:.2f}", ha="center", fontsize=8, fontweight="bold")
    a.text(i + w_ / 2, m_ + .02, f"{m_:.2f}", ha="center", fontsize=8, fontweight="bold")
a.set(title="Simple vs Multiple Regression, per Tier", xlabel="Risk tier",
      ylabel="Test R²", ylim=(0, 1.05))
a.set_xticks(x); a.set_xticklabels(pt.index); a.legend(fontsize=8)
fig.suptitle("Board Question 1 — The Two-Stage Engine Decisively Beats One Flat Model",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "12_two_stage_vs_global")

# ----------------------------------------------- 13. regression diagnostics -
dm_ = pd.get_dummies(pd.read_csv("data/healthwise_cleaned.csv")[
    FEATURES + ["annual_charge", "risk_tier"]],
    columns=["sex", "smoker", "region"], drop_first=True)
FE = [c for c in dm_.columns if c not in ("annual_charge", "risk_tier")]
Rtr, Rte, rtr, rte = train_test_split(dm_[FE], dm_["annual_charge"],
                                      test_size=TEST_SIZE, random_state=RANDOM_STATE)
gm = LinearRegression().fit(Rtr, rtr); gp = gm.predict(Rte)
res_g = rte - gp
oof_res = final.predicted_cost - final.annual_charge

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
a = axes[0, 0]
a.scatter(rte, gp, s=14, alpha=.5, color=BAD)
lims = [rte.min(), rte.max()]
a.plot(lims, lims, "k--", lw=1.5, label="Perfect prediction")
a.set(title=f"GLOBAL model: Actual vs Predicted (R² = {R['global_model']['R2']:.3f})",
      xlabel="Actual annual charge (USD)", ylabel="Predicted annual charge (USD)")
a.xaxis.set_major_formatter(money); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[0, 1]
a.scatter(gp, res_g, s=14, alpha=.5, color=BAD); a.axhline(0, color="black", lw=1.2)
a.set(title="GLOBAL model: Residuals vs Fitted (clear structure = misspecified)",
      xlabel="Predicted annual charge (USD)", ylabel="Residual (actual − predicted)")
a.xaxis.set_major_formatter(money); a.yaxis.set_major_formatter(money)
a = axes[0, 2]
sns.histplot(res_g, bins=35, kde=True, color=BAD, ax=a)
a.axvline(0, color="black", lw=1.2)
a.set(title="GLOBAL model: Residual Distribution", xlabel="Residual (USD)",
      ylabel="Number of customers"); a.xaxis.set_major_formatter(money)
a = axes[1, 0]
for t in TIERS:
    d = final[final.predicted_tier == t]
    a.scatter(d.annual_charge, d.predicted_cost, s=12, alpha=.6,
              color=TIER_C[t], label=f"{t} tier")
lims = [final.annual_charge.min(), final.annual_charge.max()]
a.plot(lims, lims, "k--", lw=1.5)
a.set(title=f"TWO-STAGE engine: Actual vs Predicted (out-of-fold, R² = {R['oof']['R2']:.3f})",
      xlabel="Actual annual charge (USD)", ylabel="Predicted annual charge (USD)")
a.xaxis.set_major_formatter(money); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[1, 1]
a.scatter(final.predicted_cost, oof_res, s=12, alpha=.5, color=NAVY)
a.axhline(0, color="black", lw=1.2)
a.set(title="TWO-STAGE engine: Residuals vs Fitted (out-of-fold)",
      xlabel="Predicted annual charge (USD)", ylabel="Residual (USD)")
a.xaxis.set_major_formatter(money); a.yaxis.set_major_formatter(money)
a.annotate("The few large residuals are\nStage-1 tier misclassifications",
           xy=(.42, .88), xycoords="axes fraction", fontsize=8.5,
           bbox=dict(boxstyle="round,pad=0.35", fc="#FFF4E6", ec=BAD))
a = axes[1, 2]
stats.probplot(res_g, dist="norm", plot=a)
a.set(title="GLOBAL model: Normal Q-Q Plot of Residuals",
      xlabel="Theoretical quantiles", ylabel="Ordered residuals")
a.get_lines()[0].set(markersize=3, color=BAD); a.get_lines()[1].set(color="black")
fig.suptitle("Regression Diagnostics — Why One Flat Model Cannot Work",
             fontsize=13, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "13_regression_diagnostics")

# ----------------------------------------------- 14. bias-variance ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
a = axes[0]
dc = pd.DataFrame(R["depth_curve"])
a.plot(dc.depth, dc.train, "o-", color=SKY, label="Training accuracy")
a.plot(dc.depth, dc.cv, "s-", color=NAVY, label="5-fold CV accuracy (train only)")
a.fill_between(dc.depth, dc.cv - dc.cv_std, dc.cv + dc.cv_std,
               alpha=.15, color=NAVY, label="CV +/- 1 sd")
best_d = int(dc.loc[dc.cv.idxmax(), "depth"])
a.axvline(CLF_DEPTH, color=BAD, ls="--", lw=1.5,
          label=f"Chosen depth = {CLF_DEPTH} (CV peak)")
a.fill_between(dc.depth, dc.train, dc.cv, alpha=.12, color=BAD)
a.set(title="Model Complexity Curve —\nDecision Tree Depth",
      xlabel="Maximum tree depth", ylabel="Accuracy")
a.legend(fontsize=8)
a.annotate("Underfitting\n(high bias)", xy=(1.5, .80), fontsize=8, color=NAVY, ha="center")
a.annotate("Overfitting\n(high variance)", xy=(12, .96), fontsize=8, color=BAD, ha="center")
a = axes[1]
l = R["learning_curves"]["classifier_tree_best"]
a.plot(l["sizes"], l["train_mean"], "o-", color=SKY, label="Training score")
a.fill_between(l["sizes"], np.array(l["train_mean"]) - np.array(l["train_std"]),
               np.array(l["train_mean"]) + np.array(l["train_std"]), alpha=.15, color=SKY)
a.plot(l["sizes"], l["val_mean"], "s-", color=NAVY, label="Cross-validation score")
a.fill_between(l["sizes"], np.array(l["val_mean"]) - np.array(l["val_std"]),
               np.array(l["val_mean"]) + np.array(l["val_std"]), alpha=.15, color=NAVY)
a.set(title=f"Learning Curve —\nStage-1 Classifier (depth {CLF_DEPTH})",
      xlabel="Number of training samples", ylabel="Accuracy")
a.legend(fontsize=8)
a = axes[2]
l = R["learning_curves"]["global_linear"]
a.plot(l["sizes"], l["train_mean"], "o-", color=BAD, label="Training R²")
a.plot(l["sizes"], l["val_mean"], "s-", color=NAVY, label="Cross-validation R²")
a.fill_between(l["sizes"], np.array(l["val_mean"]) - np.array(l["val_std"]),
               np.array(l["val_mean"]) + np.array(l["val_std"]), alpha=.15, color=NAVY)
a.set(title="Learning Curve — GLOBAL Linear Model\n(converged low = high bias)",
      xlabel="Number of training samples", ylabel="R²", ylim=(0, 1))
a.axhline(R["two_stage_oracle"]["R2"], color=GOOD, ls="--", lw=1.5,
          label=f"Two-stage ceiling R² = {R['two_stage_oracle']['R2']:.2f}")
a.legend(fontsize=8)
fig.suptitle("Bias–Variance Diagnostics — Evidence, Not Assertion",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "14_bias_variance")

# ----------------------------------------------- 15. feature importance -----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
a = axes[0]
fi = pd.Series(R["clf_best"]["feature_importance"]).sort_values()
fi = fi[fi > 0.0005]
a.barh(fi.index, fi.values, color=NAVY)
for i, v in enumerate(fi.values):
    a.text(v + .008, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
a.set(title="Stage-1 Classifier — Gini Feature Importance",
      xlabel="Importance (mean decrease in impurity)", ylabel="Feature",
      xlim=(0, fi.max() * 1.22))
a = axes[1]
pi = pd.DataFrame(R["permutation_importance_global"]).T.sort_values("mean")
a.barh(pi.index, pi["mean"], xerr=pi["std"], color=SKY, ecolor=NAVY, capsize=3)
a.set(title="Global Regressor — Permutation Importance",
      xlabel="Drop in R² when the feature is shuffled", ylabel="Feature")
a = axes[2]
co = pd.DataFrame({t: R["alpha_sweeps"][t]["lasso_coefficients"] for t in TIERS})
co = co.loc[co.abs().max(axis=1).sort_values(ascending=False).index]
co.plot(kind="barh", ax=a, color=[TIER_C[t] for t in TIERS], edgecolor="white")
a.axvline(0, color="black", lw=1)
a.set(title="Tuned Lasso Coefficients, by Tier (standardised features)",
      xlabel="Coefficient (USD per 1 SD of the feature)", ylabel="Feature")
a.legend(title="Risk tier", fontsize=8)
fig.suptitle("Model Interpretability — Which Attributes Actually Drive Cost",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "15_feature_importance")

# ----------------------------------------------- 16. alpha sweep ------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for a, t in zip(axes, TIERS):
    rr = pd.DataFrame(R["alpha_sweeps"][t]["ridge_candidates"])
    ll = pd.DataFrame(R["alpha_sweeps"][t]["lasso_candidates"])
    a.plot(rr.alpha, rr.cv_r2_mean, "o-", color=NAVY, label="Ridge (train CV)")
    a.fill_between(rr.alpha, rr.cv_r2_mean - rr.cv_r2_std,
                   rr.cv_r2_mean + rr.cv_r2_std, alpha=.13, color=NAVY)
    a.plot(ll.alpha, ll.cv_r2_mean, "s-", color=BAD, label="Lasso (train CV)")
    bl = R["alpha_sweeps"][t]["best_lasso"]
    a.axvline(bl["alpha"], color=GOOD, ls="--", lw=1.4,
              label=f"Selected Lasso alpha = {bl['alpha']}")
    a.set(title=f"{t} Tier - Alpha Selected on Training Folds",
          xlabel="Alpha (log scale)",
          ylabel="Cross-validated R-squared (training)",
          xscale="log", ylim=(0, 1))
    a.legend(fontsize=7.5)
fig.suptitle("Regularisation Tuning - Alpha Chosen by Training-Fold CV, Never by Test Score",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "16_alpha_sweep")

# ----------------------------------------------- 17. premium analysis -------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
a = axes[0, 0]
sns.histplot(final.final_premium, bins=38, kde=True, color=NAVY, ax=a)
a.axvline(final.final_premium.mean(), color=BAD, ls="--", lw=2,
          label=f"Mean ${final.final_premium.mean():,.0f}")
a.axvline(final.final_premium.median(), color=GOOD, ls="--", lw=2,
          label=f"Median ${final.final_premium.median():,.0f}")
a.set(title="Final Premium Distribution", xlabel="Final premium (USD)",
      ylabel="Number of customers"); a.xaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[0, 1]
sns.boxplot(data=final, x="predicted_tier", y="final_premium", order=TIERS,
            hue="predicted_tier", palette=TIER_C, ax=a, legend=False)
a.set(title="Premium by Predicted Risk Tier", xlabel="Predicted risk tier (prices the policy)",
      ylabel="Final premium (USD)")
a.yaxis.set_major_formatter(money)
a = axes[0, 2]
for s, c in SMK_C.items():
    d = final[final.smoker == s]
    a.scatter(d.age, d.final_premium, s=12, alpha=.55, color=c, label=f"Smoker = {s}")
a.set(title="Premium vs Age, split by Smoker", xlabel="Age (years)",
      ylabel="Final premium (USD)"); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[1, 0]
for s, c in SMK_C.items():
    d = final[final.smoker == s]
    a.scatter(d.bmi, d.final_premium, s=12, alpha=.55, color=c, label=f"Smoker = {s}")
a.set(title="Premium vs BMI, split by Smoker", xlabel="BMI (kg/m²)",
      ylabel="Final premium (USD)"); a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[1, 1]
a.scatter(final.health_score, final.final_premium, s=12, alpha=.5, color=NAVY)
z_ = np.polyfit(final.health_score, final.final_premium, 1)
xs = np.linspace(final.health_score.min(), final.health_score.max(), 50)
a.plot(xs, np.polyval(z_, xs), color=BAD, lw=2, label="Linear trend")
rho = stats.spearmanr(final.health_score, final.final_premium)[0]
a.set(title=f"Premium vs Health Score (Spearman ρ = {rho:.2f})",
      xlabel="Health Score (0-100, higher = healthier)", ylabel="Final premium (USD)")
a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[1, 2]
hb = final.groupby("health_band", observed=True)["final_premium"].mean().reindex(
    ["Poor", "Fair", "Good", "Excellent"])
b = a.bar(hb.index, hb.values, color=[BAD, "#E8825F", MID, GOOD])
for i, v in enumerate(hb.values):
    a.text(i, v + 700, f"${v:,.0f}", ha="center", fontsize=9, fontweight="bold")
a.set(title="Mean Premium by Health Band", xlabel="Health band",
      ylabel="Mean final premium (USD)", ylim=(0, hb.max() * 1.2))
a.yaxis.set_major_formatter(money)
fig.suptitle("Insurance Premium Analysis — Risk-Based Pricing in Action",
             fontsize=13, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "17_premium_analysis")

# ----------------------------------------------- 18. fairness ---------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
a = axes[0]
f_ = pd.DataFrame(R["fairness"]["sex"])
x = np.arange(len(f_)); w_ = .38
a.bar(x - w_ / 2, f_["mean_actual"], w_, label="Mean actual charge", color=SKY)
a.bar(x + w_ / 2, f_["mean_premium"], w_, label="Mean premium", color=NAVY)
a.set(title="Actual Cost vs Premium by Sex", xlabel="Sex", ylabel="USD")
a.set_xticks(x); a.set_xticklabels(f_.index); a.yaxis.set_major_formatter(money)
a.legend(fontsize=8)
a = axes[1]
f2 = pd.DataFrame(R["fairness"]["region"])
a.bar(f2.index, f2["MAE_pct_of_actual"], color=SKY, edgecolor=NAVY)
for i, v in enumerate(f2["MAE_pct_of_actual"]):
    a.text(i, v + .2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
a.set(title="Model Error Rate by Region (parity check)", xlabel="Region",
      ylabel="MAE as % of mean actual charge", ylim=(0, f2["MAE_pct_of_actual"].max() * 1.3))
a = axes[2]
f3 = pd.DataFrame(R["fairness"]["age_group"])
a.bar(f3.index, f3["MAE_pct_of_actual"], color=MID, edgecolor=NAVY)
for i, v in enumerate(f3["MAE_pct_of_actual"]):
    a.text(i, v + .2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
a.set(title="Model Error Rate by Age Group (parity check)", xlabel="Age group",
      ylabel="MAE as % of mean actual charge", ylim=(0, f3["MAE_pct_of_actual"].max() * 1.3))
fig.suptitle("Fairness Diagnostics — Does the Engine Serve Every Group Equally Well?",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "18_fairness")

# ----------------------------------------------- 19. error propagation ------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
a = axes[0]
dh = R["probability_weighted"]["by_model"]["A_analytical"]["detail"]["hard"]
e = {"MAE_correct": dh["MAE_correctly_classified"], "MAE_misclassified": dh["MAE_misclassified"]}
mis_rate = 1 - RA["classification"]["accuracy"]["mean"]
b = a.bar(["Correctly\nclassified", "Misclassified\nby Stage 1"],
          [e["MAE_correct"], e["MAE_misclassified"]], color=[GOOD, BAD], width=.55)
for r_, v in zip(b, [e["MAE_correct"], e["MAE_misclassified"]]):
    a.text(r_.get_x() + r_.get_width() / 2, v + 350, f"${v:,.0f}", ha="center",
           fontweight="bold", fontsize=10)
a.set(title=f"Cost of a Stage-1 Mistake ({mis_rate:.1%} of customers, 10x5 CV)",
      xlabel="Stage-1 outcome", ylabel="Mean absolute pricing error (USD)",
      ylim=(0, e["MAE_misclassified"] * 1.22))
a.yaxis.set_major_formatter(money)
a.annotate(f"{e['MAE_misclassified']/e['MAE_correct']:.0f}x larger error",
           xy=(1, e["MAE_misclassified"]), xytext=(.35, e["MAE_misclassified"] * .72),
           fontsize=9.5, color=BAD, fontweight="bold",
           arrowprops=dict(arrowstyle="->", color=BAD))
a = axes[1]
cm = np.array(R["clf_best"]["confusion_matrix"])
cmn = cm / cm.sum(1, keepdims=True) * 100
sns.heatmap(cmn, annot=True, fmt=".1f", cmap="Reds", ax=a,
            xticklabels=TIERS, yticklabels=TIERS,
            cbar_kws={"label": "% of actual tier"}, linewidths=.5)
a.set(title="Where Misclassifications Land (row-normalised %)",
      xlabel="Predicted risk tier", ylabel="Actual risk tier")
fig.suptitle("Error Propagation — Stage 2 Inherits Every Stage-1 Mistake",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "19_error_propagation")

# ------------------------------------- 24. repeated nested CV distributions --
REP = pd.read_csv("results/repeated_cv_repetitions.csv")
FOLD = pd.read_csv("results/repeated_cv_results.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
a = axes[0]
meths = ["Flat regression", "Two-stage, hard routing",
         "Two-stage, weighted (raw tree prob.)", "Two-stage, weighted (calibrated prob.)",
         "Oracle tier (BENCHMARK ONLY)"]
short = ["Flat", "Two-stage\nhard", "Weighted\n(raw)", "Weighted\n(calibrated)", "Oracle\n(benchmark)"]
ra = REP[(REP.variant == "final") & (REP.model == "A_analytical")]
for i, m in enumerate(meths):
    v = ra[f"{m}|MAE"]
    a.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, s=22,
              color=[BAD, GOOD, MID, "#E8825F", SKY][i], edgecolor="white", lw=.5, zorder=3)
    a.hlines(v.mean(), i - .25, i + .25, color="black", lw=1.6, zorder=4)
a.set_xticks(range(len(meths))); a.set_xticklabels(short, fontsize=8)
a.set(title="MAE in Each of 10 Repetitions (Model A)", ylabel="MAE (USD)", xlabel="")
a.yaxis.set_major_formatter(money)
a = axes[1]
fo = FOLD[(FOLD.variant == "original") & (FOLD.model == "A_analytical")]
a.hist(fo.MAE_hard, bins=14, color=SKY, edgecolor=NAVY)
ss = R["end_to_end_original_config"]["predicted_tier"]["MAE"]
a.axvline(ss, color=BAD, ls="--", lw=2, label=f"Single split ${ss:,.0f}")
a.axvline(fo.MAE_hard.mean(), color=NAVY, lw=2, label=f"Fold mean ${fo.MAE_hard.mean():,.0f}")
a.set(title="Two-stage MAE in 50 Outer Folds of 240 Customers",
      xlabel="Fold MAE (USD)", ylabel="Number of folds")
a.xaxis.set_major_locator(plt.MaxNLocator(5))
a.xaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[2]
a.scatter(fo.n_misclassified, fo.MAE_hard, s=26, color=NAVY, alpha=.75)
z_ = np.polyfit(fo.n_misclassified, fo.MAE_hard, 1)
xs = np.linspace(fo.n_misclassified.min(), fo.n_misclassified.max(), 20)
a.plot(xs, np.polyval(z_, xs), color=BAD, lw=1.8)
a.scatter([R["end_to_end_original_config"]["n_misclassified"]], [ss], s=90, marker="*",
          color=BAD, zorder=5, label="Single split")
a.set(title=f"Fold MAE Tracks Stage-1 Mistakes (r = {np.corrcoef(fo.n_misclassified, fo.MAE_hard)[0,1]:.2f})",
      xlabel="Misclassified customers in the fold (of 240)", ylabel="Fold MAE (USD)")
a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
fig.suptitle("Repeated Nested Cross-Validation — the Headline Under Resampling",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "24_repeated_cv")

# ------------------------------- 25. probability calibration & weighting ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
a = axes[0]
cal = RA["calibration"]
for tag, lab, col in (("raw_tree", "Raw tree leaf probability", BAD),
                      ("platt_calibrated", "Platt-calibrated", NAVY)):
    rel = pd.DataFrame(cal[tag]["reliability"])
    rel = rel[rel.n >= 50]           # bins with fewer than 50 predictions are noise
    a.plot(rel.mean_conf, rel.accuracy, "o-", color=col,
           label=f"{lab} (ECE {cal[tag]['ece_top_label']:.3f}, Brier {cal[tag]['brier']:.3f})")
a.plot([0.3, 1], [0.3, 1], ls=":", color="grey", label="Perfect calibration")
a.set(title="Reliability of the Top-Tier Probability (bins with n >= 50)",
      xlabel="Predicted probability of the chosen tier", ylabel="Observed accuracy",
      xlim=(.3, 1.02), ylim=(.3, 1.02))
a.legend(fontsize=7.5, loc="upper left")
a = axes[1]
det = R["probability_weighted"]["by_model"]["A_analytical"]["detail"]
modes = ["hard", "weighted_raw", "weighted_calibrated"]
labs = ["Hard routing", "Weighted (raw)", "Weighted (calibrated)"]
x = np.arange(2); w_ = .26
for k, (m, l) in enumerate(zip(modes, labs)):
    vals = [det[m]["MAE_correctly_classified"], det[m]["MAE_misclassified"]]
    b = a.bar(x + (k - 1) * w_, vals, w_, label=l, color=[GOOD, MID, "#E8825F"][k])
    for r_, v in zip(b, vals):
        a.text(r_.get_x() + r_.get_width() / 2, v * 1.08, f"${v:,.0f}", ha="center",
               fontsize=7, va="bottom")
a.set_yscale("log"); a.set_ylim(500, 60000)
a.set_xticks(x); a.set_xticklabels(["Tier correctly classified\n(~92% of customers)",
                                    "Tier misclassified\n(~8% of customers)"])
a.set(title="Weighted Pricing Trims Big Misses but Adds Error to Everyone Else",
      ylabel="MAE (USD, log scale)")
a.legend(fontsize=8)
fig.suptitle("Probability-Weighted Pricing Experiment (Model A, 10x5 CV)",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "25_probability_weighting")

# ---------------------------------------------------- 26. monotonicity ------
import joblib
eng_ = pd.read_csv("data/healthwise_engineered.csv")
orig = hc.TwoStageEngine("A_analytical", intervals=False,
                         **hc.ENGINE_VARIANTS["original"]).fit(eng_, eng_.risk_tier, eng_.annual_charge)
finE = joblib.load("models/healthwise_model.joblib")["engine"]
grid = np.arange(16, 48.01, 0.5)
prof = pd.DataFrame({"age": 55, "bmi": grid, "children": 2, "exercise_freq": 3,
                     "sex": "female", "smoker": "yes", "region": "north"})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
a = axes[0]
a.plot(grid, hc.premium_from_cost(orig.predict_cost(prof)), color=BAD, lw=2,
       label="Original engine (1-customer leaves)")
a.plot(grid, hc.premium_from_cost(finE.predict_cost(prof)), color=NAVY, lw=2, ls="--",
       label=f"Final engine (leaves of {finE.min_leaf_}+ customers)")
a.set(title="Premium vs BMI: 55-year-old Smoker, 2 Dependents",
      xlabel="BMI (kg/m²)", ylabel="Estimated premium (USD)")
a.yaxis.set_major_formatter(money); a.legend(fontsize=8)
a = axes[1]
mo = R["monotonicity"]
rows = []
for k, lab in (("A_analytical", "Model A"), ("B_restricted", "Model B")):
    for feat in ("age", "bmi"):
        rows.append((f"{lab}\n{feat.upper() if feat == 'bmi' else 'Age'}",
                     mo[k]["before_original_config"][feat]["pct_profiles_with_violation"],
                     mo[k]["after_final_config"][feat]["pct_profiles_with_violation"]))
x = np.arange(len(rows)); w_ = .38
a.bar(x - w_ / 2, [r[1] for r in rows], w_, color=BAD, label="Before (original)")
a.bar(x + w_ / 2, [r[2] for r in rows], w_, color=NAVY, label="After (final)")
for i, r in enumerate(rows):
    a.text(i - w_ / 2, r[1] + .4, f"{r[1]:.1f}%", ha="center", fontsize=8)
    a.text(i + w_ / 2, r[2] + .4, f"{r[2]:.1f}%", ha="center", fontsize=8)
a.set_xticks(x); a.set_xticklabels([r[0] for r in rows], fontsize=8.5)
a.set(title="Profiles Where the Premium Ever Falls as the Factor Rises",
      ylabel="% of tested profiles", ylim=(0, max(r[1] for r in rows) * 1.3 + 1))
a.legend(fontsize=8)
fig.suptitle("Underwriting Consistency — Premiums Must Not Fall as Age or BMI Rises",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "26_monotonicity")

# ----------------------------------------------- 27. interval coverage ------
PI = R["prediction_interval"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.7, 1]})
a = axes[0]
groups = [("Overall", {"all": {"coverage_pct": PI["observed_coverage_pct"],
                                "wilson95_rep0_pct": PI["wilson95_rep0_pct"]}})]
groups += [("Tier", PI["by_predicted_tier"]), ("Smoker", PI["by_smoker"]),
           ("Sex", PI["by_sex"]), ("Premium", PI["by_premium_quintile"])]
labs, vals, lo_, hi_ = [], [], [], []
for g_, d_ in groups:
    for k, v in d_.items():
        labs.append(f"{g_}: {k}" if g_ != "Overall" else "Overall")
        vals.append(v["coverage_pct"])
        lo_.append(v["coverage_pct"] - v["wilson95_rep0_pct"][0])
        hi_.append(v["wilson95_rep0_pct"][1] - v["coverage_pct"])
y = np.arange(len(labs))[::-1]
a.errorbar(vals, y, xerr=[lo_, hi_], fmt="o", color=NAVY, ecolor=SKY, capsize=3)
a.axvline(80, color=BAD, ls="--", lw=1.5, label="Target 80%")
a.set_yticks(y); a.set_yticklabels(labs, fontsize=8)
a.set(title="Observed Coverage of the Estimated 80% Interval (out-of-fold)",
      xlabel="% of customers whose actual charge fell inside the interval", xlim=(50, 100))
a.legend(fontsize=8)
a = axes[1]
w = pd.DataFrame([{"Tier": t, "Mean width": PI["by_predicted_tier"][t]["mean_width"]}
                  for t in TIERS if t in PI["by_predicted_tier"]])
b = a.bar(w.Tier, w["Mean width"], color=[TIER_C[t] for t in w.Tier])
for r_, v in zip(b, w["Mean width"]):
    a.text(r_.get_x() + r_.get_width() / 2, v * 1.02, f"${v:,.0f}", ha="center", fontsize=9)
a.set(title="Mean Interval Width by Predicted Tier", xlabel="Predicted tier",
      ylabel="Width of the cost interval (USD)")
a.yaxis.set_major_formatter(money)
fig.suptitle(f"Prediction Interval: target 80%, observed {PI['observed_coverage_pct']:.1f}% "
             f"(repetitions {PI['repetition_range_pct'][0]:.1f}–{PI['repetition_range_pct'][1]:.1f}%)",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "27_interval_coverage")

# -------------------------------------------- 28. sex-related error analysis --
SA = R["sex_error_analysis"]["A_analytical"]
SB = R["sex_error_analysis"]["B_restricted"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
a = axes[0]
reps_ = np.arange(1, 11)
a.plot(reps_, SA["per_repetition_rate_pct"]["female"], "o-", color=BAD, label="Women (Model A)")
a.plot(reps_, SA["per_repetition_rate_pct"]["male"], "s-", color=NAVY, label="Men (Model A)")
a.plot(reps_, SB["per_repetition_rate_pct"]["female"], "o:", color=BAD, alpha=.5, label="Women (Model B)")
a.plot(reps_, SB["per_repetition_rate_pct"]["male"], "s:", color=NAVY, alpha=.5, label="Men (Model B)")
a.set(title="Tier Misclassification Rate by Sex, per Repetition",
      xlabel="Repetition", ylabel="% of customers misclassified", ylim=(0, 12))
a.set_xticks(reps_); a.legend(fontsize=7.5, ncol=2)
a = axes[1]
ft = pd.DataFrame({s_: SA["by_sex"][s_]["error_rate_by_actual_tier_pct"] for s_ in ("female", "male")}).reindex(TIERS)
ft.plot(kind="bar", ax=a, color=[BAD, NAVY], edgecolor="white")
for c_ in a.containers: a.bar_label(c_, fmt="%.1f%%", fontsize=7.5)
a.set(title="Misclassification Rate by Sex and Actual Tier (Model A)",
      xlabel="Actual tier", ylabel="% misclassified")
plt.setp(a.get_xticklabels(), rotation=0); a.legend(["Women", "Men"], fontsize=8)
fig.suptitle("Sex-Related Error Investigation — about 1 Point, Consistent, Not Significant at Customer Level",
             fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "28_sex_error_analysis")

print("\nAll figures generated.")

