"""Survival & binary clinical evaluation metrics (IPCW Uno C-index, tdAUROC, IBS, DCA).

All censoring distributions G(t) = P(C > t) are estimated strictly from the
training fold to prevent any test-set leakage.
"""
from __future__ import annotations

import numpy as np
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


class CensoringKM:
    """Right-continuous Kaplan-Meier estimator for censoring survival G(t) = P(C > t)."""

    def __init__(self) -> None:
        self.times_: np.ndarray = np.array([0.0])
        self.surv_: np.ndarray = np.array([1.0])

    def fit(self, times: np.ndarray, events: np.ndarray) -> "CensoringKM":
        t = np.asarray(times, dtype=np.float64)
        cens_event = 1.0 - np.asarray(events, dtype=np.float64)
        order = np.argsort(t, kind="mergesort")
        t_s, c_s = t[order], cens_event[order]

        uniq_t = np.unique(t_s)
        n_total = float(len(t_s))
        surv = 1.0
        km_t = [0.0]
        km_s = [1.0]

        at_risk = n_total
        idx = 0
        for ut in uniq_t:
            n_at_t = 0
            n_cens_t = 0
            while idx < len(t_s) and t_s[idx] == ut:
                n_at_t += 1
                if c_s[idx] == 1.0:
                    n_cens_t += 1
                idx += 1
            if n_cens_t > 0 and at_risk > 0:
                surv *= 1.0 - (n_cens_t / at_risk)
            km_t.append(float(ut))
            km_s.append(float(surv))
            at_risk -= n_at_t

        self.times_ = np.asarray(km_t, dtype=np.float64)
        self.surv_ = np.asarray(km_s, dtype=np.float64)
        return self

    def predict(self, t_query: np.ndarray, left_limit: bool = False, min_prob: float = 1e-4) -> np.ndarray:
        """Evaluate G(t) (or G(t-) if left_limit=True) clamped at min_prob."""
        q = np.asarray(t_query, dtype=np.float64)
        side = "left" if left_limit else "right"
        idx = np.searchsorted(self.times_, q, side=side) - 1
        idx = np.clip(idx, 0, len(self.surv_) - 1)
        return np.maximum(self.surv_[idx], min_prob)


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Harrell's C-index (higher risk_score = higher hazard / shorter survival)."""
    return float(concordance_index(time, -np.asarray(risk_score, dtype=np.float64), event))


def uno_ipcw_c_index(
    time_train: np.ndarray,
    event_train: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    risk_test: np.ndarray,
    tau: float | None = None,
) -> float:
    """Uno et al. (2011) IPCW C-index with censoring KM fit strictly on training fold."""
    t_tr = np.asarray(time_train, dtype=np.float64)
    e_tr = np.asarray(event_train, dtype=np.float64)
    t_te = np.asarray(time_test, dtype=np.float64)
    e_te = np.asarray(event_test, dtype=np.float64)
    r_te = np.asarray(risk_test, dtype=np.float64)

    km_c = CensoringKM().fit(t_tr, e_tr)
    if tau is None:
        ev_times = t_te[e_te == 1.0]
        tau = float(np.max(ev_times)) if len(ev_times) else float(np.max(t_te))

    g_left = km_c.predict(t_te, left_limit=True, min_prob=1e-4)
    num = 0.0
    den = 0.0

    n = len(t_te)
    for i in range(n):
        if e_te[i] != 1.0 or t_te[i] > tau:
            continue
        w_i = 1.0 / (g_left[i] ** 2)
        ti, ri = t_te[i], r_te[i]
        # Comparable j: t_j > t_i, or (t_j == t_i and e_j == 0)
        comp = (t_te > ti) | ((t_te == ti) & (e_te == 0.0))
        if not np.any(comp):
            continue
        rj = r_te[comp]
        conc = np.sum(ri > rj) + 0.5 * np.sum(ri == rj)
        cnt = float(np.sum(comp))
        num += w_i * conc
        den += w_i * cnt

    return float(num / den) if den > 0.0 else float("nan")


def ipcw_td_auroc(
    time_train: np.ndarray,
    event_train: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    risk_test: np.ndarray,
    t_eval: float = 365.0,
) -> float:
    """Cumulative/dynamic IPCW time-dependent AUROC at t_eval (Uno et al. 2007)."""
    t_te = np.asarray(time_test, dtype=np.float64)
    e_te = np.asarray(event_test, dtype=np.float64)
    r_te = np.asarray(risk_test, dtype=np.float64)

    km_c = CensoringKM().fit(time_train, event_train)
    cases = (t_te <= t_eval) & (e_te == 1.0)
    ctrls = t_te > t_eval
    if not np.any(cases) or not np.any(ctrls):
        return float("nan")

    w_cases = 1.0 / km_c.predict(t_te[cases], left_limit=True, min_prob=1e-4)
    r_cases = r_te[cases]
    r_ctrls = r_te[ctrls]

    num = 0.0
    for wi, ri in zip(w_cases, r_cases):
        num += wi * (np.sum(ri > r_ctrls) + 0.5 * np.sum(ri == r_ctrls))
    den = float(np.sum(w_cases)) * float(len(r_ctrls))
    return float(num / den) if den > 0.0 else float("nan")


def integrated_brier_score(
    time_train: np.ndarray,
    event_train: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    surv_probs: np.ndarray,
    eval_times: np.ndarray,
) -> float:
    """IPCW Integrated Brier Score across eval_times (e.g. 30..730 days)."""
    t_te = np.asarray(time_test, dtype=np.float64)
    e_te = np.asarray(event_test, dtype=np.float64)
    km_c = CensoringKM().fit(time_train, event_train)

    g_left = km_c.predict(t_te, left_limit=True, min_prob=1e-4)
    g_eval = km_c.predict(eval_times, left_limit=False, min_prob=1e-4)

    n = len(t_te)
    bs_t = np.zeros(len(eval_times), dtype=np.float64)
    for k, t in enumerate(eval_times):
        s_t = surv_probs[:, k]
        case = (t_te <= t) & (e_te == 1.0)
        ctrl = t_te > t
        contrib = np.zeros(n, dtype=np.float64)
        contrib[case] = ((0.0 - s_t[case]) ** 2) / g_left[case]
        contrib[ctrl] = ((1.0 - s_t[ctrl]) ** 2) / g_eval[k]
        bs_t[k] = float(np.mean(contrib))

    span = float(eval_times[-1] - eval_times[0])
    return float(np.trapz(bs_t, eval_times) / span) if span > 0 else float(np.mean(bs_t))


def binary_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute AUROC, Brier score, calibration intercept/slope, and DCA summary."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(yp / (1.0 - yp)).reshape(-1, 1)

    cal_lr = LogisticRegression(C=1e9, max_iter=1000)
    cal_lr.fit(logit_p, yt)

    return {
        "auroc": float(roc_auc_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "calib_intercept": float(cal_lr.intercept_[0]),
        "calib_slope": float(cal_lr.coef_[0, 0]),
    }


def decision_curve_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Compute Decision Curve Analysis net benefit across probability thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.15, 0.61, 0.05), 2)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    n = float(len(yt))
    prev = float(np.mean(yt))

    out = []
    for pt in thresholds:
        pred = yp >= pt
        tp = float(np.sum((pred == 1) & (yt == 1)))
        fp = float(np.sum((pred == 1) & (yt == 0)))
        nb_model = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        out.append({"threshold": float(pt), "net_benefit": float(nb_model), "treat_all": float(nb_all)})
    return out
