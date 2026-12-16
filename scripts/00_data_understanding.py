"""Step 00: data understanding. Shape, data types, unique counts, missing values, random records."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data import dump_json, load_raw  # noqa: E402


def main():
    df = load_raw()
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({"column": c, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "unique": int(s.nunique()),
                     "example": None if s.dropna().empty else str(s.dropna().iloc[0])})
    sample = df.sample(5, random_state=C.RANDOM_STATE).to_dict(orient="records")
    out = {"shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
           "dtype_counts": {str(k): int(v) for k, v in df.dtypes.astype(str).value_counts().items()},
           "columns": cols,
           "random_records": sample}
    path = dump_json(out, "data_understanding.json")
    print("shape:", out["shape"], "| saved:", path)
    print(pd.DataFrame(cols)[["column", "dtype", "missing", "unique"]].to_string(index=False))


if __name__ == "__main__":
    main()
