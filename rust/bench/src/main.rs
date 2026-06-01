use pipeline_scada_forecasting_predicting_flow_and_pressure_with_physics_informed_machine_learning_in_core::enforce_physical_constraints;
fn main() { let ps: Vec<f64>=(0..1000).map(|i| 560.+ (i%50) as f64).collect(); let pd: Vec<f64>=(0..1000).map(|i| 530.+(i%60) as f64).collect(); for _ in 0..10000 { let _=enforce_physical_constraints(&ps,&pd); } }
