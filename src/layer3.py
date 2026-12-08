"""
问题 2：第三层（反事实）量，全部从观测数据识别（STATS 420 L06 / L08 / L09 的框架）。

记号（和课上一致）：X = 处理（这里是促销 A），Y = 结果，Z = 处理前协变量（混杂），W = 中介。
  P(y_x | x')            ：实际处理为 x' 的人，如果处理被设为 x，结果的概率（事实与假设冲突 → 第三层）
  P(y_{x1, W_x0} | x1)   ：嵌套反事实：处理设为 x1，但 W 取它在 x0 下本来会取的值

人群轴（谁）：
  TV  = P(y | x1) - P(y | x0)                       观测到的差（第一层）
  ETT = P(y_x1 | x1) - P(y_x0 | x1)                 对实际被促销的人的效应（第三层）
  ETU = P(y_x1 | x0) - P(y_x0 | x0)                 对实际没被促销的人的效应（第三层）
  x-SE = P(y_x0 | x0) - P(y_x0 | x1)                虚假部分：两组人本来（都不促销时）就不一样
  分解：TV = ETT - x-SE
机制轴（哪条路径），以被促销的人为参照：
  x-DE = P(y_{x1, W_x0} | x1) - P(y_x0 | x1)        直接效应（W 固定在不促销时的自然值）
  x-IE = P(y_{x1, W_x0} | x1) - P(y_x1 | x1)        间接效应（x1 → x0 方向，只动 W）
  分解：ETT = x-DE - x-IE

识别（马尔可夫模型 + Z 满足后门，见报告的 DAG）：
  P(y_x0 | x1)          = Σ_z P(y | x0, z) P(z | x1)
  P(y_{x1, W_x0} | x1)  = Σ_{z,w} P(y | x1, z, w) P(w | x0, z) P(z | x1)
"""
import numpy as np

from src.causal import _logit, Z95


def _pred(X_fit, y_fit, X_new):
    """在 (X_fit, y_fit) 上拟合逻辑回归，返回 X_new 上 P(y=1) 的预测"""
    return _logit(X_fit, y_fit).predict_proba(X_new)[:, 1]


def nuisances(X, A, Y, trim=0.01, folds=None):
    """
    倾向得分 e(z) 与两组结果模型 m1(z), m0(z)。
    folds=None：全样本拟合；给 folds（每行的折编号）就做交叉拟合（每折用其他折拟合）。
    """
    n = len(A)
    e, m1, m0 = np.empty(n), np.empty(n), np.empty(n)
    parts = [np.ones(n, bool)] if folds is None else [folds == k for k in np.unique(folds)]
    for test in parts:
        train = ~test if folds is not None else test
        e[test] = _pred(X[train], A[train], X[test])
        m1[test] = _pred(X[train & (A == 1)], Y[train & (A == 1)], X[test])
        m0[test] = _pred(X[train & (A == 0)], Y[train & (A == 0)], X[test])
    return np.clip(e, trim, 1 - trim), m1, m0


def aipw_scores(A, Y, e, m1, m0):
    """AIPW 伪结果 φ：E[φ | Z] = 条件平均效应 z-TE（无未测混杂时）"""
    return m1 - m0 + A * (Y - m1) / e - (1 - A) * (Y - m0) / (1 - e)


def population_axis(X, A, Y, trim=0.01):
    """
    人群轴：TV、ATE、ETT、ETU、x-SE，以及四个（反）事实均值。
    反事实均值用双重稳健估计，标准误来自影响函数（把 nuisance 当作已知）。
    """
    A = A.astype(float)
    n, p = len(A), A.mean()
    e, m1, m0 = nuisances(X, A, Y, trim)

    y1 = Y[A == 1].mean()                     # P(y | x1) = P(y_x1 | x1)（一致性）
    y0 = Y[A == 0].mean()                     # P(y | x0) = P(y_x0 | x0)
    # P(y_x0 | x1)：被促销的人如果没被促销
    s01 = (A * m0 + (1 - A) * e / (1 - e) * (Y - m0)) / p
    c01 = s01.mean()
    # P(y_x1 | x0)：没被促销的人如果被促销
    s10 = ((1 - A) * m1 + A * (1 - e) / e * (Y - m1)) / (1 - p)
    c10 = s10.mean()

    # 影响函数
    if_y1 = A * (Y - y1) / p
    if_y0 = (1 - A) * (Y - y0) / (1 - p)
    if_c01 = s01 - A * c01 / p
    if_c10 = s10 - (1 - A) * c10 / (1 - p)
    ett, etu, tv = y1 - c01, c10 - y0, y1 - y0
    if_ett, if_etu, if_tv = if_y1 - if_c01, if_c10 - if_y0, if_y1 - if_y0
    ate = p * ett + (1 - p) * etu
    if_ate = p * if_ett + (1 - p) * if_etu + (ett - etu) * (A - p)

    def row(name, est, inf, meaning):
        se = np.std(inf, ddof=1) / np.sqrt(n)
        return {"quantity": name, "estimate": est, "SE": se,
                "CI_low": est - Z95 * se, "CI_high": est + Z95 * se, "meaning": meaning}

    return [
        row("P(y|x1)", y1, if_y1, "promoted: observed shipment rate"),
        row("P(y_x0|x1)", c01, if_c01, "promoted: shipment rate had they NOT been promoted"),
        row("P(y|x0)", y0, if_y0, "not promoted: observed shipment rate"),
        row("P(y_x1|x0)", c10, if_c10, "not promoted: shipment rate had they been promoted"),
        row("TV", tv, if_tv, "observed difference (Layer 1)"),
        row("ATE", ate, if_ate, "effect for everyone (Layer 2)"),
        row("ETT", ett, if_ett, "effect for the promoted (Layer 3)"),
        row("ETU", etu, if_etu, "effect for the not promoted (Layer 3)"),
        row("x-SE", y0 - c01, if_ett - if_tv, "spurious part: TV = ETT - x-SE"),
    ], (e, m1, m0)


def subgroup_effects(groups, A, phi):
    """
    每个子群的 z-TE（AIPW 伪结果的均值）以及它在两组里的占比 P(g | x1)、P(g | x0)。
    ETT 和 ETU 不同，就是因为两组人的子群构成不同（z-TE 按不同权重平均）。
    """
    rows = []
    for g in np.unique(groups):
        s = groups == g
        rows.append({"group": g, "n": int(s.sum()),
                     "share_promoted": s[A == 1].mean(), "share_not_promoted": s[A == 0].mean(),
                     "promotion_rate": A[s].mean(),
                     "z_TE": phi[s].mean(), "SE": phi[s].std(ddof=1) / np.sqrt(s.sum())})
    return rows


def policy_comparison(sub_rows, n_budget):
    """
    新策略的 ETT（L08：ETT_new(y | x1) = Σ_g z-TE_g · P_new(g | x1)），g 是 subgroup_effects 的子群。
    促销总数不变（= n_budget，现在被促销的人数），只改变“发给哪些子群”：
      current ：公司现在的子群构成 P(g | x1)
      random  ：随机发，子群构成 = 全体的构成 P(g)（即 ATE）
      best_first：按 z-TE 从高到低，先把一个子群发满，再发下一个
    子群的 z-TE 互相独立（不相交的样本），所以 SE = sqrt(Σ_g 权重_g² · SE_g²)（权重视为固定）。
    """
    tes = np.array([r["z_TE"] for r in sub_rows])
    ses = np.array([r["SE"] for r in sub_rows])
    ns = np.array([r["n"] for r in sub_rows], float)
    cur = np.array([r["share_promoted"] for r in sub_rows])
    rand = ns / ns.sum()
    best = np.zeros(len(tes))
    left = n_budget
    for g in np.argsort(-tes):                         # 效应最大的子群先发
        take = min(left, ns[g])
        best[g], left = take / n_budget, left - take
    rows = []
    for name, w in [("current", cur), ("random", rand), ("best_first", best)]:
        d = w - cur
        rows.append({"policy": name, "ETT_policy": float(tes @ w), "SE": float(np.sqrt((w ** 2) @ (ses ** 2))),
                     "diff_vs_current": float(tes @ d), "diff_SE": float(np.sqrt((d ** 2) @ (ses ** 2))),
                     **{f"share[{r['group']}]": float(wi) for r, wi in zip(sub_rows, w)}})
    return rows


def mediation_treated(X, A, W, Y):
    """
    机制轴（以被促销的人为参照），W 为二元中介。返回四个嵌套反事实均值
      q[a, b] = P(y_{x=a, W_{x=b}} | x1) = Σ_{z,w} P(y | a, z, w) P(w | b, z) P(z | x1)
    q[1,1] = P(y_x1 | x1)，q[0,0] = P(y_x0 | x1)。用插入法（g-formula）估计。
    """
    A = A.astype(int)
    XW1, XW0 = np.column_stack([X, np.ones(len(X))]), np.column_stack([X, np.zeros(len(X))])
    XW = np.column_stack([X, W])
    t = A == 1
    q, pw = {}, {}
    for b in (0, 1):                                    # P(w=1 | x=b, z)，在被促销的人的 z 上预测
        pw[b] = _pred(X[A == b], W[A == b], X[t])
    for a in (0, 1):                                    # P(y | x=a, z, w)
        mod = _logit(XW[A == a], Y[A == a])
        mu_w1 = mod.predict_proba(XW1[t])[:, 1]
        mu_w0 = mod.predict_proba(XW0[t])[:, 1]
        for b in (0, 1):
            q[a, b] = np.mean(mu_w1 * pw[b] + mu_w0 * (1 - pw[b]))
    ett = q[1, 1] - q[0, 0]
    x_de = q[1, 0] - q[0, 0]            # x0 → x1，W 固定在 x0 下的值
    x_ie = q[1, 0] - q[1, 1]            # x1 → x0 方向的间接效应（课上记号 x-IE_{x1,x0}）
    x_de_rev = q[1, 1] - q[0, 1]        # 反方向的直接效应（W 固定在 x1 下的值），取负号后可比
    return {"P(y_x1|x1)": q[1, 1], "P(y_x0|x1)": q[0, 0], "P(y_{x1,W_x0}|x1)": q[1, 0],
            "P(y_{x0,W_x1}|x1)": q[0, 1],
            "P(w_x1|x1)": pw[1].mean(), "P(w_x0|x1)": pw[0].mean(),
            "effect_on_W": pw[1].mean() - pw[0].mean(),
            "ETT": ett, "x-DE": x_de, "x-IE": x_ie, "x-DE (reverse direction)": x_de_rev,
            "share_mediated": -x_ie / ett if ett != 0 else np.nan}
