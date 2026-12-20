import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from iot_soc.data import load_config, load_processed, leak_audit


def main():
    cfg = load_config()
    xtr, xte, ytr, yte = load_processed("corrected", cfg)
    lb = cfg["columns"]["label_binary"]
    htr = set(pd.util.hash_pandas_object(xtr, index=False))
    hte = pd.util.hash_pandas_object(xte, index=False)
    print("Test rows identical to a train row:", int(hte.isin(htr).sum()), "of", len(xte))

    ytr_b, yte_b = ytr[lb].astype(int), yte[lb].astype(int)
    model = XGBClassifier(n_estimators=50, max_depth=6, n_jobs=-1, random_state=cfg["seed"])
    model.fit(xtr.to_numpy("float32"), ytr_b)
    print("Confusion matrix:\n", confusion_matrix(yte_b, model.predict(xte.to_numpy("float32"))))
    imp = pd.Series(model.feature_importances_, index=xtr.columns).sort_values(ascending=False)
    print("Top features:\n", imp.head(8).round(4).to_string())
    print("Best single columns (binary):", leak_audit(xtr, ytr_b, cfg)[:5])


if __name__ == "__main__":
    main()