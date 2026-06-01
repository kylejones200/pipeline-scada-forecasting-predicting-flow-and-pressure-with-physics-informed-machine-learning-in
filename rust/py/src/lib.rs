use pipeline_scada_forecasting_predicting_flow_and_pressure_with_physics_informed_machine_learning_in_core::enforce_physical_constraints;
use numpy::{PyArray1, PyReadonlyArray1, IntoPyArray};
use pyo3::prelude::*;

#[pyfunction]
fn enforce_physical_constraints_py<'py>(py: Python<'py>, p_suction: PyReadonlyArray1<f64>, p_discharge: PyReadonlyArray1<f64>) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, usize, usize, usize)> {
    let r = enforce_physical_constraints(p_suction.as_slice()?, p_discharge.as_slice()?);
    Ok((r.p_suction_out.into_pyarray(py), r.p_discharge_out.into_pyarray(py), r.raw_violations_discharge_exceeds, r.raw_violations_dp_exceeds, r.post_violations_discharge_exceeds))
}

#[pyfunction]
#[pyo3(signature = (p_suction, p_discharge, iterations=10_000))]
fn bench_kernel_py(p_suction: PyReadonlyArray1<f64>, p_discharge: PyReadonlyArray1<f64>, iterations: usize) -> PyResult<f64> {
    let ps = p_suction.as_slice()?.to_vec(); let pd = p_discharge.as_slice()?.to_vec();
    let start = std::time::Instant::now();
    for _ in 0..iterations { let _ = enforce_physical_constraints(&ps, &pd); }
    Ok(start.elapsed().as_secs_f64())
}

#[pymodule]
fn pipeline_scada_forecasting_predicting_flow_and_pressure_with_physics_informed_machine_learning_in_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(enforce_physical_constraints_py, m)?)?;
    m.add_function(wrap_pyfunction!(bench_kernel_py, m)?)?;
    Ok(())
}
