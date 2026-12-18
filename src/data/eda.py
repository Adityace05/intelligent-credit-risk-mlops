"""Automated EDA for Home Credit dataset"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional
from rich.console import Console
from src.data.load import load_train, load_config

console = Console()
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 100


class EDAReport:
    """Generate automated EDA report with plots"""
    
    def __init__(self, df: pd.DataFrame, target_col: str = "TARGET",
                 reports_dir: str = "reports/eda", sample_size: int = 100000):
        self.df = df
        self.target_col = target_col
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.sample_size = min(sample_size, len(df))
        self.sample = df.sample(self.sample_size, random_state=42) \
            if len(df) > sample_size else df
        self.insights = []
    
    # ─── 1. Target Distribution ───
    def plot_target_distribution(self):
        console.print("📊 Plotting target distribution...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        target_counts = (
            self.df[self.target_col]
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )
        colors = ["#2ecc71", "#e74c3c"]
        axes[0].bar(
            ["Repaid (0)", "Default (1)"],
            target_counts.values,
            color=colors,
            edgecolor="black",
        )
        axes[0].set_title("Target Count", fontsize=14, fontweight="bold")
        axes[0].set_ylabel("Count")
        offset = max(int(target_counts.max() * 0.02), 1)
        for i, v in enumerate(target_counts.values):
            axes[0].text(
                i,
                v + offset,
                f"{v:,}\n({v / max(len(self.df), 1):.2%})",
                ha="center",
                fontsize=11,
            )

        # Pie chart
        axes[1].pie(
            target_counts.values,
            labels=["Repaid", "Default"],
            autopct="%1.2f%%",
            colors=colors,
            startangle=90,
            explode=(0, 0.05),
            shadow=True,
        )
        axes[1].set_title("Target Proportion", fontsize=14, fontweight="bold")

        plt.tight_layout()
        path = self.reports_dir / "01_target_distribution.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()

        default_rate = float(self.df[self.target_col].mean()) * 100
        repaid_rate = 100.0 - default_rate
        ratio = (
            f"{target_counts.loc[0] / target_counts.loc[1]:.1f}:1"
            if target_counts.loc[1] > 0
            else "N/A"
        )
        self.insights.append(
            f"**Class Imbalance:** {default_rate:.2f}% defaults vs "
            f"{repaid_rate:.2f}% repaid ({ratio} ratio). "
            f"Need techniques like class weights, SMOTE, or focal loss."
        )
        console.print(f"   ✅ Saved: {path}")
    
    # ─── 2. Missing Values ───
    def plot_missing_values(self, top_n: int = 30):
        console.print("📊 Plotting missing values...")
        
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).sort_values(ascending=False)
        missing_pct = missing_pct[missing_pct > 0].head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(missing_pct) * 0.3)))
        
        colors = ["#e74c3c" if x > 60 else "#f39c12" if x > 30 else "#3498db"
                 for x in missing_pct.values]
        ax.barh(range(len(missing_pct)), missing_pct.values, color=colors, edgecolor="black")
        ax.set_yticks(range(len(missing_pct)))
        ax.set_yticklabels(missing_pct.index, fontsize=9)
        ax.set_xlabel("Missing Percentage (%)")
        ax.set_title(f"Top {top_n} Features with Missing Values", fontsize=14, fontweight="bold")
        ax.axvline(30, color="orange", linestyle="--", alpha=0.7, label="30% threshold")
        ax.axvline(60, color="red", linestyle="--", alpha=0.7, label="60% threshold")
        ax.legend()
        ax.invert_yaxis()
        
        plt.tight_layout()
        path = self.reports_dir / "02_missing_values.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        
        n_above_30 = (missing_pct > 30).sum()
        n_above_60 = (missing_pct > 60).sum()
        self.insights.append(
            f"**Missing Values:** {len(missing_pct)} features have missing data. "
            f"{n_above_30} above 30%, {n_above_60} above 60%. "
            f"Top missing: {', '.join(missing_pct.head(3).index.tolist())}."
        )
        console.print(f"   ✅ Saved: {path}")
    
    # ─── 3. Numerical Features Distribution ───
    def plot_numerical_distributions(self, top_n: int = 12):
        console.print("📊 Plotting numerical distributions...")
        
        # Select top numerical features by variance (excluding ID and target)
        num_cols = self.sample.select_dtypes(include=[np.number]).columns.tolist()
        exclude = ["SK_ID_CURR", "SK_ID_BUREAU", "SK_ID_PREV", self.target_col]
        num_cols = [c for c in num_cols if c not in exclude][:top_n]

        if not num_cols:
            console.print("   ⚠️ No numerical columns found")
            return
        
        n_cols = 3
        n_rows = (len(num_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.5))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for i, col in enumerate(num_cols):
            data = self.sample[col].dropna()
            if len(data) > 0:
                axes[i].hist(data, bins=50, color="#3498db", 
                           edgecolor="black", alpha=0.7)
                axes[i].set_title(col, fontsize=10, fontweight="bold")
                axes[i].set_ylabel("Count")
        
        for j in range(len(num_cols), len(axes)):
            axes[j].axis("off")
        
        plt.tight_layout()
        path = self.reports_dir / "03_numerical_distributions.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        
        self.insights.append(
            f"**Numerical Features:** {len(num_cols)} key features plotted. "
            f"Many features show skewed distributions and outliers."
        )
        console.print(f"   ✅ Saved: {path}")
    
    # ─── 4. Correlation Heatmap ───
    def plot_correlation_heatmap(self, top_n: int = 25):
        console.print("📊 Plotting correlation heatmap...")

        # Top features correlated with target
        num_df = self.sample.select_dtypes(include=[np.number])
        if self.target_col not in num_df.columns:
            console.print("   ⚠️ Numeric target column not found for correlation heatmap")
            return
        correlations = num_df.corr()[self.target_col].abs().sort_values(ascending=False)
        top_features = correlations.head(top_n).index.tolist()
        
        corr_matrix = num_df[top_features].corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(corr_matrix, annot=False, cmap="RdBu_r", center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title(f"Top {top_n} Features Correlated with Target", 
                    fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        path = self.reports_dir / "04_correlation_heatmap.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        
        top_corr = correlations.drop(self.target_col).head(5)
        top_str = ", ".join([f"{k} ({v:.3f})" for k, v in top_corr.items()])
        self.insights.append(
            f"**Top Correlations with Target:** {top_str}. "
            f"External sources (EXT_SOURCE_*) typically dominate."
        )
        console.print(f"   ✅ Saved: {path}")
    
    # ─── 5. Categorical Features ───
    def plot_categorical_features(self, top_n: int = 6):
        console.print("📊 Plotting categorical features...")
        
        cat_cols = self.df.select_dtypes(include=["category", "object", "string"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c != self.target_col][:top_n]

        if not cat_cols:
            console.print("   ⚠️ No categorical columns found")
            return

        overall_rate = float(self.df[self.target_col].mean()) * 100
        n_cols = 2
        n_rows = (len(cat_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
        axes = axes.flatten() if n_rows > 1 else axes

        for i, col in enumerate(cat_cols):
            # Top categories by default rate
            grouped = self.df.groupby(col, observed=True)[self.target_col].agg(["mean", "count"])
            grouped = grouped[grouped["count"] > 100]  # min count filter
            grouped = grouped.sort_values("mean", ascending=False).head(15)

            if len(grouped) == 0:
                continue

            axes[i].barh(
                range(len(grouped)),
                grouped["mean"] * 100,
                color="#9b59b6",
                edgecolor="black",
                alpha=0.7,
            )
            axes[i].set_yticks(range(len(grouped)))
            axes[i].set_yticklabels(grouped.index.astype(str), fontsize=8)
            axes[i].set_xlabel("Default Rate (%)")
            axes[i].set_title(f"{col} (top 15 by default rate)", fontsize=10, fontweight="bold")
            axes[i].axvline(overall_rate, color="red", linestyle="--", alpha=0.5, label="Overall avg")
            axes[i].invert_yaxis()
        
        for j in range(len(cat_cols), len(axes)):
            axes[j].axis("off")
        
        plt.tight_layout()
        path = self.reports_dir / "05_categorical_features.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        
        self.insights.append(
            f"**Categorical Features:** {len(cat_cols)} categorical features analyzed. "
            f"Significant variation in default rates across categories."
        )
        console.print(f"   ✅ Saved: {path}")
    
    # ─── 6. Target vs Numeric (Boxplots) ───
    def plot_target_boxplots(self, top_n: int = 6):
        console.print("📊 Plotting target vs numeric boxplots...")

        # Features with highest correlation to target
        num_df = self.sample.select_dtypes(include=[np.number])
        if self.target_col not in num_df.columns:
            console.print("   ⚠️ Numeric target column not found for boxplots")
            return
        correlations = num_df.corr()[self.target_col].abs().sort_values(ascending=False)
        top_features = [c for c in correlations.index 
                       if c not in [self.target_col, "SK_ID_CURR"]][:top_n]
        if not top_features:
            console.print("   ⚠️ No numeric features found for boxplots")
            return
        
        n_cols = 2
        n_rows = (len(top_features) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4))
        axes = axes.flatten() if n_rows > 1 else axes
        
        for i, col in enumerate(top_features):
            data = [self.sample[self.sample[self.target_col] == 0][col].dropna(),
                   self.sample[self.sample[self.target_col] == 1][col].dropna()]
            
            bp = axes[i].boxplot(data, labels=["Repaid (0)", "Default (1)"],
                               patch_artist=True, showfliers=False)
            bp["boxes"][0].set_facecolor("#2ecc71")
            bp["boxes"][1].set_facecolor("#e74c3c")
            axes[i].set_title(f"{col}", fontsize=10, fontweight="bold")
            axes[i].set_ylabel("Value")
        
        for j in range(len(top_features), len(axes)):
            axes[j].axis("off")
        
        plt.tight_layout()
        path = self.reports_dir / "06_target_boxplots.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        console.print(f"   ✅ Saved: {path}")
    
    # ─── Generate Full Report ───
    def generate_all(self):
        console.print("\n[bold cyan]🔍 Generating EDA Report...[/bold cyan]\n")
        
        self.plot_target_distribution()
        self.plot_missing_values()
        self.plot_numerical_distributions()
        self.plot_correlation_heatmap()
        self.plot_categorical_features()
        self.plot_target_boxplots()
        
        # Write markdown report
        self._write_report()
        
        console.print(f"\n[bold green]✅ EDA Report complete![/bold green]")
        console.print(f"   Location: {self.reports_dir}")
    
    def _write_report(self):
        """Write markdown report"""
        n_rows, n_cols = self.df.shape
        default_rate = float(self.df[self.target_col].mean()) * 100
        report = f"""# 📊 EDA Report — Home Credit Default Risk

**Generated:** Auto EDA  
**Dataset:** {n_rows:,} rows × {n_cols:,} columns  
**Target:** {self.target_col} (0=repaid, 1=default)  
**Default Rate:** {default_rate:.2f}%

---

## 🔍 Key Insights

"""
        for i, insight in enumerate(self.insights, 1):
            report += f"{i}. {insight}\n\n"
        
        report += """
---

## 📈 Generated Plots

| Plot | File | Description |
|------|------|-------------|
| Target Distribution | `01_target_distribution.png` | Class balance |
| Missing Values | `02_missing_values.png` | Top 30 features with missing data |
| Numerical Distributions | `03_numerical_distributions.png` | Histograms of numeric features |
| Correlation Heatmap | `04_correlation_heatmap.png` | Top 25 features correlated with target |
| Categorical Features | `05_categorical_features.png` | Default rate by category |
| Target Boxplots | `06_target_boxplots.png` | Distribution of top features by target |

---

## 🎯 Next Steps (Feature Engineering)

1. **Handle Missing Values:**
   - `EXT_SOURCE_*` features → keep, they're informative
   - High missing features (>60%) → consider dropping or special encoding

2. **Feature Engineering Ideas:**
   - Ratios: `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`
   - Aggregations from bureau, previous_application
   - Age groups, income brackets

3. **Class Imbalance Handling:**
   - Use `class_weight='balanced'` in LightGBM
   - Or SMOTE / focal loss

4. **Feature Selection:**
   - Remove low-importance features
   - Keep `EXT_SOURCE_*` (usually top features)

---

*Report generated by src/data/eda.py*
"""
        
        report_path = self.reports_dir / "README.md"
        report_path.write_text(report, encoding="utf-8")
        console.print(f"   ✅ Report: {report_path}")


if __name__ == "__main__":
    config = load_config()
    df = load_train(config)
    eda = EDAReport(df, target_col=config["data"]["target_column"])
    eda.generate_all()