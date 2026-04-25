"""Train/test data splitting strategies."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from typing import Tuple
from pathlib import Path


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create random train/test split.
    
    Args:
        df: Input DataFrame
        test_size: Fraction of data for test set (0-1)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    
    print(f"Random split: {len(train_df)} train, {len(test_df)} test")
    print(f"  Train: {100*(1-test_size):.1f}%")
    print(f"  Test: {100*test_size:.1f}%")
    
    return train_df, test_df


def create_stratified_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/test split (balanced by target class).
    
    Ensures each class is proportionally represented in train and test sets.
    
    Args:
        df: Input DataFrame
        target_col: Target column name to stratify by
        test_size: Fraction of data for test set (0-1)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    
    print(f"Stratified split (by {target_col}): {len(train_df)} train, {len(test_df)} test")
    print(f"  Train class distribution:")
    for cls, count in train_df[target_col].value_counts().items():
        print(f"    {cls}: {count} ({100*count/len(train_df):.1f}%)")
    print(f"  Test class distribution:")
    for cls, count in test_df[target_col].value_counts().items():
        print(f"    {cls}: {count} ({100*count/len(test_df):.1f}%)")
    
    return train_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = "data/splits",
) -> None:
    """
    Save train and test splits to CSV files for reproducibility.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        output_dir: Output directory path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"✓ Splits saved:")
    print(f"  Train: {train_path}")
    print(f"  Test: {test_path}")


def load_splits(
    input_dir: str | Path = "data/splits",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load previously saved train/test splits.
    
    Args:
        input_dir: Input directory path
        
    Returns:
        Tuple of (train_df, test_df)
    """
    input_dir = Path(input_dir)
    
    train_df = pd.read_csv(input_dir / "train.csv")
    test_df = pd.read_csv(input_dir / "test.csv")
    
    print(f"✓ Splits loaded:")
    print(f"  Train: {len(train_df)} records")
    print(f"  Test: {len(test_df)} records")
    
    return train_df, test_df
