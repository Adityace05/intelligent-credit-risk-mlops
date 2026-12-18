"""Manual verification script for Phase 2.4 — All feature tables."""

from src.data.load import load_train, load_supplementary
from src.features.application_features import create_application_features
from src.features.bureau_features import create_bureau_features
from src.features.previous_loan_features import create_previous_loan_features
from src.features.other_tables_features import create_other_tables_features


def main() -> None:
    print("\n🔧 Testing Phase 2.4 — All feature tables\n")

    # Load all tables
    df = load_train()
    bureau = load_supplementary("bureau")
    bureau_balance = load_supplementary("bureau_balance")
    prev = load_supplementary("previous_application")
    pos = load_supplementary("pos_cash_balance")
    inst = load_supplementary("installments_payments")
    cc = load_supplementary("credit_card_balance")

    # Create features
    print("\n--- Application ---")
    df_app = create_application_features(df, drop_categorical=False)

    print("\n--- Bureau ---")
    df_bureau = create_bureau_features(bureau, bureau_balance)

    print("\n--- Previous ---")
    df_prev = create_previous_loan_features(prev)

    print("\n--- Other Tables ---")
    df_other = create_other_tables_features(pos, inst, cc)

    print(f"\n✅ Application: {df_app.shape}")
    print(f"✅ Bureau: {df_bureau.shape}")
    print(f"✅ Previous: {df_prev.shape}")
    print(f"✅ Other: {df_other.shape}")

    # Merge all
    merged = df_app.merge(df_bureau, on="SK_ID_CURR", how="left")
    merged = merged.merge(df_prev, on="SK_ID_CURR", how="left")
    merged = merged.merge(df_other, on="SK_ID_CURR", how="left")

    print(f"\n🎯 FINAL MERGED SHAPE: {merged.shape}")
    print(f"   Total features: {merged.shape[1] - 1}")
    print("\n   Match rates:")
    print(f"   - Bureau: {merged['BUREAU_LOAN_COUNT'].notna().mean():.2%}")
    print(f"   - Previous: {merged['PREV_APP_COUNT'].notna().mean():.2%}")
    print(f"   - POS_CASH: {merged['POS_COUNT'].notna().mean():.2%}")
    print(f"   - Installments: {merged['INST_COUNT'].notna().mean():.2%}")
    print(f"   - Credit Card: {merged['CC_COUNT'].notna().mean():.2%}")


if __name__ == "__main__":
    main()
