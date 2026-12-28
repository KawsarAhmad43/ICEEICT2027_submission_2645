"""Clinical baseline risk scores, decision curve analysis (DCA), and subgroup calibration."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss


def ada_risk_score(df):
    """Computes the American Diabetes Association (ADA) Diabetes Risk Score (0-10+ points).

    Criteria:
    - Age: <40 (0 pts), 40-49 (1 pt), 50-59 (2 pts), 60+ (3 pts)
    - Sex: Male (1 pt), Female (0 pts)
    - Family history of diabetes: Yes (1 pt)
    - High blood pressure: Yes (1 pt)
    - Physical inactivity: Yes (1 pt)
    - BMI: Normal (0 pts), Overweight (1 pt), Obese (2 pts), Severely Obese (3 pts)
      (with lower thresholds of 23, 27.5 for Asian adults per ADA guidelines)
    """
    pts = np.zeros(len(df), dtype=int)
    
    # Age
    pts += np.where(df['age'] >= 60, 3, np.where(df['age'] >= 50, 2, np.where(df['age'] >= 40, 1, 0)))
    
    # Sex (DIQ/DEMO: 0 = Male, 1 = Female or 1 = Male, 2 = Female in raw NHANES; in preprocessed data: 0=Male, 1=Female)
    pts += np.where(df['sex'] == 0, 1, 0)
    
    # Family history
    if 'famhx' in df.columns:
        pts += np.where(df['famhx'] > 0, 1, 0)
        
    # High Blood Pressure
    htn = np.zeros(len(df), dtype=bool)
    if 'htn_dx' in df.columns:
        htn |= (df['htn_dx'] > 0)
    if 'sbp' in df.columns and 'dbp' in df.columns:
        htn |= (df['sbp'] >= 140) | (df['dbp'] >= 90)
    pts += np.where(htn, 1, 0)
    
    # Physical inactivity
    inactive = np.zeros(len(df), dtype=bool)
    if 'pa_mod_rec' in df.columns:
        inactive = (df['pa_mod_rec'] == 0) & (df.get('pa_vig_rec', 0) == 0)
    pts += np.where(inactive, 1, 0)
    
    # BMI scoring with Asian-specific lower cutoffs
    is_asian = (df.get('race', '') == 'Asian') | (df.get('g', -1) == 0)
    bmi = df['bmi'].to_numpy() if 'bmi' in df.columns else np.full(len(df), 25.0)
    
    bmi_pts = np.zeros(len(df), dtype=int)
    # Asian cutoffs: <23 (0), 23-27.4 (1), 27.5-39.9 (2), >=40 (3)
    asian_pts = np.where(bmi >= 40, 3, np.where(bmi >= 27.5, 2, np.where(bmi >= 23.0, 1, 0)))
    # Non-Asian cutoffs: <25 (0), 25-29.9 (1), 30-39.9 (2), >=40 (3)
    std_pts = np.where(bmi >= 40, 3, np.where(bmi >= 30.0, 2, np.where(bmi >= 25.0, 1, 0)))
    
    pts += np.where(is_asian, asian_pts, std_pts)
    
    # Standard sigmoid mapping to obtain continuous predicted risk probability
    # ADA score >= 5 indicates high risk
    prob = 1.0 / (1.0 + np.exp(-(pts - 5.0) * 0.7))
    return pts, prob


def net_benefit(y_true, y_prob, threshold):
    """Computes Net Benefit for Decision Curve Analysis (DCA)."""
    n = len(y_true)
    if n == 0:
        return 0.0
    pred = (y_prob >= threshold)
    tp = np.sum((pred == 1) & (y_true == 1))
    fp = np.sum((pred == 1) & (y_true == 0))
    w = threshold / (1.0 - threshold)
    return (tp / n) - (fp / n) * w


def decision_curve(y_true, preds_dict, thresholds=np.linspace(0.05, 0.40, 36)):
    """Computes decision curves (Net Benefit) across threshold probabilities."""
    n = len(y_true)
    prev = np.mean(y_true)
    dca = pd.DataFrame({'threshold': thresholds})
    
    # Treat None (Net Benefit = 0)
    dca['Treat None'] = 0.0
    
    # Treat All
    dca['Treat All'] = [prev - (1.0 - prev) * (t / (1.0 - t)) for t in thresholds]
    
    for name, prob in preds_dict.items():
        dca[name] = [net_benefit(y_true, prob, t) for t in thresholds]
    return dca


def subgroup_calibration_table(y_true, y_prob, groups, group_names, n_bins=10):
    """Computes Brier Score and Expected Calibration Error (ECE) per demographic group."""
    rows = []
    for g_id, g_name in enumerate(group_names):
        idx = (groups == g_id)
        if np.sum(idx) == 0:
            continue
        yg = y_true[idx]
        pg = y_prob[idx]
        
        # Brier score
        brier = brier_score_loss(yg, pg)
        
        # ECE
        bins = np.linspace(0, 1, n_bins + 1)
        bin_idx = np.digitize(pg, bins) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        ece = 0.0
        for b in range(n_bins):
            mask = (bin_idx == b)
            if np.sum(mask) > 0:
                bin_acc = np.mean(yg[mask])
                bin_conf = np.mean(pg[mask])
                ece += (np.sum(mask) / len(yg)) * np.abs(bin_acc - bin_conf)
                
        # AUROC
        auc = roc_auc_score(yg, pg) if len(np.unique(yg)) > 1 else np.nan
        
        rows.append({
            'Group': g_name,
            'N': len(yg),
            'Prevalence': np.mean(yg),
            'AUROC': auc,
            'Brier Score': brier,
            'ECE': ece
        })
    return pd.DataFrame(rows).set_index('Group')
