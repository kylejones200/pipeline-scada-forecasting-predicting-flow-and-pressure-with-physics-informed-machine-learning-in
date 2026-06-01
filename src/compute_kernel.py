import numpy as np
MIN_SUCTION, MIN_DISCHARGE, MAX_DP = 550.0, 520.0, 40.0

def enforce_physical_constraints(p_suction, p_discharge):
    ps = np.asarray(p_suction, dtype=float).copy()
    pd = np.asarray(p_discharge, dtype=float).copy()
    raw_d = int(np.sum(pd > ps))
    raw_dp = int(np.sum(ps - pd > MAX_DP))
    ps = np.maximum(ps, MIN_SUCTION)
    pd = np.maximum(pd, MIN_DISCHARGE)
    pd = np.minimum(pd, ps - 1.0)
    pd = np.maximum(pd, ps - MAX_DP)
    post_d = int(np.sum(pd > ps))
    return ps, pd, raw_d, raw_dp, post_d
