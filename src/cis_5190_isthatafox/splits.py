"""The team's single validation benchmark: leak-free 5-fold split of `url_train.csv`."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .mask import extract_label, extract_section, mask_slug


def describe(urls: pd.Series) -> pd.DataFrame:
    """`url,label,masked_slug,section` for a series of full URLs."""
    columns = {"label": extract_label, "masked_slug": mask_slug, "section": extract_section}
    return pd.DataFrame({"url": urls} | {name: urls.map(extract) for name, extract in columns.items()})


def build_folds(train_csv: str) -> pd.DataFrame:
    """Stratified by label and grouped by `masked_slug`, so no masked slug spans two folds."""
    folds = describe(pd.read_csv(train_csv).url)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, held_out) in enumerate(splitter.split(folds, folds.label, folds.masked_slug)):
        folds.loc[held_out, "fold"] = fold
    return folds.astype({"fold": int})
