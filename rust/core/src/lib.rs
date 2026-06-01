//! Physics-informed constraint enforcement on suction/discharge pressure arrays.

const MIN_SUCTION_PRESSURE: f64 = 550.0;
const MIN_DISCHARGE_PRESSURE: f64 = 520.0;
const MAX_PRESSURE_DROP: f64 = 40.0;

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintResult {
    pub p_suction_out: Vec<f64>,
    pub p_discharge_out: Vec<f64>,
    pub raw_violations_discharge_exceeds: usize,
    pub raw_violations_dp_exceeds: usize,
    pub post_violations_discharge_exceeds: usize,
}

pub fn enforce_physical_constraints(p_suction: &[f64], p_discharge: &[f64]) -> ConstraintResult {
    let n = p_suction.len();
    assert_eq!(n, p_discharge.len());

    let mut raw_discharge = 0usize;
    let mut raw_dp = 0usize;
    let mut p_suction_out = Vec::with_capacity(n);
    let mut p_discharge_out = Vec::with_capacity(n);

    for i in 0..n {
        let ps = p_suction[i];
        let pd = p_discharge[i];
        if pd > ps {
            raw_discharge += 1;
        }
        if ps - pd > MAX_PRESSURE_DROP {
            raw_dp += 1;
        }

        let mut ps_c = ps.max(MIN_SUCTION_PRESSURE);
        let mut pd_c = pd.max(MIN_DISCHARGE_PRESSURE);
        pd_c = pd_c.min(ps_c - 1.0);
        pd_c = pd_c.max(ps_c - MAX_PRESSURE_DROP);

        p_suction_out.push(ps_c);
        p_discharge_out.push(pd_c);
    }

    let mut post_discharge = 0usize;
    for i in 0..n {
        if p_discharge_out[i] > p_suction_out[i] {
            post_discharge += 1;
        }
    }

    ConstraintResult {
        p_suction_out,
        p_discharge_out,
        raw_violations_discharge_exceeds: raw_discharge,
        raw_violations_dp_exceeds: raw_dp,
        post_violations_discharge_exceeds: post_discharge,
    }
}
