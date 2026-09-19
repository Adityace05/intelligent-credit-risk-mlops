"""Data validation for Home Credit dataset"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from rich.console import Console
from rich.table import Table
from src.data.load import load_train, load_config

console = Console()


class DataValidator:
    """Validate data quality and integrity"""
    
    def __init__(self, df: pd.DataFrame, target_col: str = "TARGET"):
        self.df = df
        self.target_col = target_col
        self.errors = []
        self.warnings = []
    
    def check_shape(self) -> Dict:
        """Basic shape info"""
        return {
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "memory_mb": self.df.memory_usage(deep=True).sum() / 1024**2,
        }
    
    def check_target(self) -> Dict:
        """Target column validation"""
        if self.target_col not in self.df.columns:
            self.errors.append(f"❌ Target column '{self.target_col}' missing")
            return {}
        
        target = self.df[self.target_col]
        n_zeros = (target == 0).sum()
        n_ones = (target == 1).sum()
        n_nulls = target.isnull().sum()
        default_rate = target.mean()
        
        if n_nulls > 0:
            self.errors.append(f"❌ Target has {n_nulls} nulls")
        
        if not set(target.dropna().unique()).issubset({0, 1}):
            self.errors.append(f"❌ Target has values other than 0/1")
        
        if default_rate > 0.5:
            self.warnings.append(f"⚠️ Very high default rate: {default_rate:.2%}")
        
        return {
            "n_default": int(n_ones),
            "n_repaid": int(n_zeros),
            "n_null": int(n_nulls),
            "default_rate": float(default_rate),
            "imbalance_ratio": float(n_zeros / n_ones) if n_ones > 0 else 0,
        }
    
    def check_missing(self, threshold_warn: float = 0.3, threshold_error: float = 0.8) -> Dict:
        """Missing values analysis"""
        missing = self.df.isnull().sum()
        missing_pct = missing / len(self.df)
        
        high_missing = missing_pct[missing_pct > threshold_error].to_dict()
        medium_missing = missing_pct[
            (missing_pct > threshold_warn) & (missing_pct <= threshold_error)
        ].to_dict()
        
        # Important: don't error on high missing — Home Credit has many such columns
        if len(high_missing) > 0:
            self.warnings.append(
                f"⚠️ {len(high_missing)} columns have >80% missing"
            )
        
        return {
            "total_columns": len(self.df.columns),
            "columns_with_missing": int((missing_pct > 0).sum()),
            "columns_above_30pct": len(medium_missing),
            "columns_above_80pct": len(high_missing),
            "top_missing": dict(
                sorted(missing_pct[missing_pct > 0].nlargest(10).items(), 
                       key=lambda x: -x[1])
            ),
        }
    
    def check_dtypes(self) -> Dict:
        """Column dtype distribution"""
        dtypes = self.df.dtypes.value_counts().to_dict()
        return {
            "numeric": int(sum(v for k, v in dtypes.items() if "int" in str(k) or "float" in str(k))),
            "categorical": int(sum(v for k, v in dtypes.items() if "category" in str(k) or "object" in str(k))),
            "other": int(sum(v for k, v in dtypes.items() if not any(x in str(k) for x in ["int", "float", "category", "object"]))),
        }
    
    def check_duplicates(self) -> Dict:
        """Duplicate rows check"""
        dup_count = self.df.duplicated().sum()
        if dup_count > 0:
            self.warnings.append(f"⚠️ {dup_count} duplicate rows found")
        return {"n_duplicates": int(dup_count)}
    
    def check_id_column(self, id_col: str = "SK_ID_CURR") -> Dict:
        """ID column should be unique"""
        if id_col not in self.df.columns:
            self.errors.append(f"❌ ID column '{id_col}' missing")
            return {}
        
        n_unique = self.df[id_col].nunique()
        n_rows = len(self.df)
        
        if n_unique != n_rows:
            self.errors.append(f"❌ ID column has {n_rows - n_unique} duplicates")
        
        return {
            "n_unique": int(n_unique),
            "n_rows": int(n_rows),
            "unique_ratio": float(n_unique / n_rows),
        }
    
    def run_all(self) -> Dict:
        """Run all checks"""
        console.print("\n[bold cyan]🔍 Running data validation...[/bold cyan]\n")
        
        results = {
            "shape": self.check_shape(),
            "target": self.check_target(),
            "missing": self.check_missing(),
            "dtypes": self.check_dtypes(),
            "duplicates": self.check_duplicates(),
            "id_column": self.check_id_column(),
            "errors": self.errors,
            "warnings": self.warnings,
        }
        
        # Display
        self._display(results)
        
        return results
    
    def _display(self, results: Dict):
        # Shape
        s = results["shape"]
        console.print(f"[bold]📊 Shape:[/bold] {s['rows']:,} rows × {s['columns']} cols ({s['memory_mb']:.1f} MB)")
        
        # Target
        t = results["target"]
        if t:
            console.print(f"\n[bold]🎯 Target Distribution:[/bold]")
            console.print(f"   Default (1): {t['n_default']:,}  ({t['default_rate']:.2%})")
            console.print(f"   Repaid (0):  {t['n_repaid']:,}  ({1-t['default_rate']:.2%})")
            console.print(f"   Imbalance:   {t['imbalance_ratio']:.1f}:1")
        
        # Missing
        m = results["missing"]
        console.print(f"\n[bold]❓ Missing Values:[/bold]")
        console.print(f"   Columns with missing: {m['columns_with_missing']}/{m['total_columns']}")
        console.print(f"   Columns >30% missing: {m['columns_above_30pct']}")
        console.print(f"   Columns >80% missing: {m['columns_above_80pct']}")
        
        # Dtypes
        d = results["dtypes"]
        console.print(f"\n[bold]🔢 Dtypes:[/bold] numeric={d['numeric']}, categorical={d['categorical']}")
        
        # Duplicates
        dup = results["duplicates"]
        console.print(f"\n[bold]👥 Duplicates:[/bold] {dup['n_duplicates']}")
        
        # ID
        idc = results["id_column"]
        if idc:
            console.print(f"[bold]🆔 ID Column:[/bold] {idc['n_unique']:,} unique (ratio: {idc['unique_ratio']:.4f})")
        
        # Errors/Warnings
        if results["errors"]:
            console.print(f"\n[bold red]❌ Errors:[/bold red]")
            for e in results["errors"]:
                console.print(f"   {e}")
        
        if results["warnings"]:
            console.print(f"\n[bold yellow]⚠️ Warnings:[/bold yellow]")
            for w in results["warnings"]:
                console.print(f"   {w}")
        
        # Final status
        console.print()
        if results["errors"]:
            console.print("[bold red]❌ VALIDATION FAILED[/bold red]")
        else:
            console.print("[bold green]✅ VALIDATION PASSED[/bold green]")


if __name__ == "__main__":
    config = load_config()
    df = load_train(config)
    validator = DataValidator(df, target_col=config["data"]["target_column"])
    results = validator.run_all()