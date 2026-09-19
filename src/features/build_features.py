"""
Master feature engineering pipeline.
Loads all tables, creates features, merges, and saves to parquet.
"""
import pandas as pd
import numpy as np
import time
from pathlib import Path
from typing import Optional
from rich.console import Console

from src.data.load import load_config, reduce_memory, load_train, load_test, load_supplementary
from src.features.application_features import create_application_features
from src.features.bureau_features import create_bureau_features
from src.features.previous_loan_features import create_previous_loan_features
from src.features.other_tables_features import create_other_tables_features

console = Console()


class FeaturePipeline:
    """End-to-end feature engineering pipeline"""
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.raw_dir = Path(self.config["paths"]["data"]["raw"])
        self.features_dir = Path(self.config["paths"]["data"]["features"])
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        # Cache for shared auxiliary tables
        self._bureau_feat = None
        self._prev_feat = None
        self._other_feat = None
    
    def _build_shared_features(self):
        """Build features from auxiliary tables (shared between train/test)"""
        if self._bureau_feat is not None:
            return  # Already built
        
        console.print("\n[bold cyan]📦 Building SHARED features (aux tables)...[/bold cyan]")
        
        # Bureau
        console.print("\n[cyan]→ Bureau[/cyan]")
        bureau = load_supplementary("bureau", self.config)
        bureau_balance = load_supplementary("bureau_balance", self.config)
        self._bureau_feat = create_bureau_features(bureau, bureau_balance)
        
        # Previous applications
        console.print("\n[cyan]→ Previous applications[/cyan]")
        prev = load_supplementary("previous_application", self.config)
        self._prev_feat = create_previous_loan_features(prev)
        
        # POS_CASH + Installments + Credit Card
        console.print("\n[cyan]→ POS_CASH + Installments + Credit Card[/cyan]")
        pos = load_supplementary("pos_cash_balance", self.config)
        inst = load_supplementary("installments_payments", self.config)
        cc = load_supplementary("credit_card_balance", self.config)
        self._other_feat = create_other_tables_features(pos, inst, cc)
        
        console.print("\n[bold green]✅ Shared features built[/bold green]")
    
    def build_split(self, split: str = "train") -> pd.DataFrame:
        """
        Build features for train or test split.
        
        Args:
            split: 'train' or 'test'
        """
        console.print(f"\n[bold magenta]{'='*60}[/bold magenta]")
        console.print(f"[bold magenta]🚀 Building features for: {split.upper()}[/bold magenta]")
        console.print(f"[bold magenta]{'='*60}[/bold magenta]")
        
        t0 = time.time()
        
        # Load main application table
        if split == "train":
            df = load_train(self.config)
        else:
            df = load_test(self.config)
        
        # Build application features
        console.print("\n[cyan]→ Application features[/cyan]")
        df = create_application_features(df, drop_categorical=False)
        
        # Build/load shared features
        self._build_shared_features()
        
        # Merge
        console.print("\n[cyan]→ Merging all features...[/cyan]")
        df = df.merge(self._bureau_feat, on="SK_ID_CURR", how="left")
        console.print(f"   + bureau: {df.shape}")
        
        df = df.merge(self._prev_feat, on="SK_ID_CURR", how="left")
        console.print(f"   + previous: {df.shape}")
        
        df = df.merge(self._other_feat, on="SK_ID_CURR", how="left")
        console.print(f"   + other tables: {df.shape}")
        
        # Memory optimization
        console.print("\n[cyan]→ Optimizing memory...[/cyan]")
        df = reduce_memory(df)
        
        elapsed = time.time() - t0
        console.print(f"\n[bold green]✅ {split} complete in {elapsed:.1f}s[/bold green]")
        console.print(f"   Shape: {df.shape}")
        
        return df
    
    def build_all(self):
        """Build train and test features, save to parquet"""
        console.print("\n[bold yellow]🔥 STARTING FULL PIPELINE[/bold yellow]")
        start = time.time()
        
        # Train
        df_train = self.build_split("train")
        train_path = self.features_dir / "train_features.parquet"
        df_train.to_parquet(train_path, index=False, compression="snappy")
        console.print(f"\n[bold green]💾 Saved: {train_path}[/bold green]")
        console.print(f"   Size: {train_path.stat().st_size / 1024**2:.1f} MB")
        
        # Test
        df_test = self.build_split("test")
        test_path = self.features_dir / "test_features.parquet"
        df_test.to_parquet(test_path, index=False, compression="snappy")
        console.print(f"\n[bold green]💾 Saved: {test_path}[/bold green]")
        console.print(f"   Size: {test_path.stat().st_size / 1024**2:.1f} MB")
        
        # Summary
        total = time.time() - start
        console.print(f"\n[bold magenta]{'='*60}[/bold magenta]")
        console.print(f"[bold magenta]🎉 PIPELINE COMPLETE[/bold magenta]")
        console.print(f"[bold magenta]{'='*60}[/bold magenta]")
        console.print(f"   Train: {df_train.shape}")
        console.print(f"   Test:  {df_test.shape}")
        console.print(f"   Total time: {total/60:.1f} minutes")
        
        return df_train, df_test


if __name__ == "__main__":
    pipeline = FeaturePipeline()
    df_train, df_test = pipeline.build_all()