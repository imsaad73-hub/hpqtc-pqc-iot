import numpy as np, pandas as pd
from scipy import stats

ORDER = ['ECDH', 'MLKEM512', 'StaticHybrid', 'Hybrid+WD', 'HPQTC-policy', 'Hybrid+OF', 'HPQTC', 'HPQTC-KEM']
# paper names: the recommended configuration (LOW links keyed with ML-KEM-512 alone) is 'HPQTC';
# the variant that keeps ECDH-only LOW links is 'HPQTC-EC'
LABEL = {'ECDH': 'ECDH', 'MLKEM512': 'ML-KEM-512', 'StaticHybrid': 'Static hybrid', 'Hybrid+WD': 'Hybrid+WD',
         'HPQTC-policy': 'HPQTC-policy', 'Hybrid+OF': 'Hybrid+OF', 'HPQTC': 'HPQTC-EC', 'HPQTC-KEM': 'HPQTC'}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def summ(df, by, cols):
    g = df.groupby(by)
    out = g[cols].mean()
    for c in cols:
        out[c + '_ci'] = g[c].apply(ci)
    out['n_seeds'] = g.size()
    return out


def paired(df, a, b, col, keys):
    """mean of (a - b) over matched seeds with 95 % CI and relative change"""
    A = df[df.scheme == a].set_index(keys)[col]
    B = df[df.scheme == b].set_index(keys)[col]
    j = A.index.intersection(B.index)
    d = (A.loc[j] - B.loc[j]).values
    rel = 100 * d.mean() / B.loc[j].mean()
    p = stats.ttest_rel(A.loc[j].values, B.loc[j].values).pvalue if len(j) > 1 else np.nan
    return d.mean(), ci(d), rel, len(j), p


def fmt(m, c, nd=1):
    return f"{m:.{nd}f} ± {c:.{nd}f}"
