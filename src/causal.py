"""
因果估计用的函数：设计矩阵、倾向得分、IPW、回归标准化（g-formula）、AIPW（双重稳健）、平衡性、E-value。

记号：A = 处理（0/1），Y = 结果（0/1），X = 处理前的协变量。
目标量：ATE = E[Y(1)] - E[Y(0)]（平均处理效应，风险差），同时报告风险比 RR = E[Y(1)] / E[Y(0)]。
识别假设：(1) 条件可交换性 Y(a) ⊥ A | X；(2) 正值性 0 < P(A=1|X) < 1；(3) 一致性。
"""
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

Z95 = 1.959964


def design_matrix(df, num_covs, bin_covs, cat_covs):
    """
    把协变量整理成数值矩阵：
      - 计数类变量取 log(1+x)（分布很偏），再标准化
      - 0/1 变量原样保留
      - 分类变量（下单月份、星期几）转成虚拟变量（去掉第一类）
    """
    parts = []
    if num_covs:
        num = df.select([pl.col(c).cast(pl.Float64).clip(lower_bound=0).log1p() for c in num_covs]).to_numpy()
        sd = num.std(axis=0)
        sd[sd == 0] = 1.0
        parts.append((num - num.mean(axis=0)) / sd)
    if bin_covs:
        parts.append(df.select([pl.col(c).cast(pl.Float64) for c in bin_covs]).to_numpy())
    if cat_covs:
        dummies = df.select([pl.col(c).cast(pl.String) for c in cat_covs]).to_dummies(drop_first=True)
        parts.append(dummies.to_numpy().astype(float))
    return np.hstack(parts)


def _logit(X, y):
    """几乎不加惩罚的逻辑回归（C 很大），只是为了数值稳定"""
    return LogisticRegression(C=1e4, max_iter=5000).fit(X, y)


def propensity(X, A):
    """倾向得分 e(X) = P(A=1 | X)"""
    return _logit(X, A).predict_proba(X)[:, 1]


def estimate_effects(df, y_col, num_covs, bin_covs, cat_covs, a_col="A", trim=0.01):
    """
    对同一份数据用四种方法估计 ATE，返回一个列表（每种方法一行）：
      naive  ：两组原始结果率之差（不调整，作对照）
      gform  ：回归标准化 / g-formula：分别在两组拟合 P(Y=1|X)，对全样本预测后取平均
      ipw    ：逆概率加权（Hajek 归一化），倾向得分截断在 [trim, 1-trim]
      aipw   ：增强 IPW（双重稳健）：结果模型或倾向得分模型有一个对就一致
    标准误：naive 用二项公式；ipw、aipw 用影响函数（influence function）；
    gform 用 aipw 的标准误作近似（两者在模型正确时渐近等价），表中注明。
    """
    X = design_matrix(df, num_covs, bin_covs, cat_covs)
    A = df[a_col].cast(pl.Int8).to_numpy()
    Y = df[y_col].cast(pl.Float64).to_numpy()
    n, n1 = len(A), int(A.sum())

    # ---- 倾向得分 ----
    e_raw = propensity(X, A)
    e = np.clip(e_raw, trim, 1 - trim)
    n_trim = int(((e_raw < trim) | (e_raw > 1 - trim)).sum())

    # ---- 结果模型：两组分别拟合 ----
    m1 = _logit(X[A == 1], Y[A == 1]).predict_proba(X)[:, 1]
    m0 = _logit(X[A == 0], Y[A == 0]).predict_proba(X)[:, 1]

    out = []

    def row(method, mu1, mu0, se, note=""):
        ate = mu1 - mu0
        rr = mu1 / mu0 if mu0 > 0 else np.nan
        out.append({"method": method, "n": n, "n_treated": n1, "n_trimmed": n_trim,
                    "mu1": mu1, "mu0": mu0, "ATE": ate, "SE": se,
                    "CI_low": ate - Z95 * se, "CI_high": ate + Z95 * se, "RR": rr, "note": note})

    # naive
    p1, p0 = Y[A == 1].mean(), Y[A == 0].mean()
    row("naive", p1, p0, np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / (n - n1)))

    # AIPW（先算，gform 借用它的标准误）
    psi1 = m1 + A * (Y - m1) / e
    psi0 = m0 + (1 - A) * (Y - m0) / (1 - e)
    se_aipw = np.std(psi1 - psi0, ddof=1) / np.sqrt(n)

    # g-formula
    row("gform", m1.mean(), m0.mean(), se_aipw, "SE borrowed from AIPW")

    # IPW（Hajek）
    w1, w0 = A / e, (1 - A) / (1 - e)
    mu1_ipw, mu0_ipw = (w1 * Y).sum() / w1.sum(), (w0 * Y).sum() / w0.sum()
    if_ipw = w1 * (Y - mu1_ipw) / w1.mean() - w0 * (Y - mu0_ipw) / w0.mean()
    row("ipw", mu1_ipw, mu0_ipw, np.std(if_ipw, ddof=1) / np.sqrt(n))

    # AIPW
    row("aipw", psi1.mean(), psi0.mean(), se_aipw)

    return out, e_raw


def smd_table(df, covs, a_col="A", weights=None):
    """
    标准化均值差 SMD = (处理组均值 - 对照组均值) / sqrt((方差1 + 方差0) / 2)。
    给 weights（IPW 权重）就算加权后的 SMD。|SMD| < 0.1 通常认为平衡。
    """
    A = df[a_col].cast(pl.Boolean).to_numpy()
    w = np.ones(len(A)) if weights is None else np.asarray(weights)
    rows = []
    for c in covs:
        x = df[c].cast(pl.Float64).to_numpy()
        def wmv(mask):
            ww = w[mask]
            m = np.average(x[mask], weights=ww)
            v = np.average((x[mask] - m) ** 2, weights=ww)
            return m, v
        m1, v1 = wmv(A)
        m0, v0 = wmv(~A)
        rows.append({"covariate": c, "mean_A1": m1, "mean_A0": m0,
                     "SMD": (m1 - m0) / np.sqrt((v1 + v0) / 2) if (v1 + v0) > 0 else 0.0})
    return pl.DataFrame(rows)


def e_value(rr):
    """
    E-value（VanderWeele & Ding 2017）：一个未观测混杂需要和处理、结果都至少有多强的关联（风险比），
    才能把观察到的 RR 完全解释掉。RR < 1 时先取倒数。
    """
    if rr is None or not np.isfinite(rr):
        return np.nan
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


def e_value_ci(rr, rr_low, rr_high):
    """CI 中离 1 较近的那一端的 E-value；CI 跨过 1 则为 1"""
    if rr_low <= 1 <= rr_high:
        return 1.0
    return e_value(rr_low if rr > 1 else rr_high)
