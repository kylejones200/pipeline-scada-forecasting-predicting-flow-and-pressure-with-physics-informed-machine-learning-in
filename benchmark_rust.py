#!/usr/bin/env python3
import time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/"src"))
from compute_kernel import enforce_physical_constraints
def main():
    ps=np.ascontiguousarray(560+np.arange(1000)%50, dtype=float)
    pd=np.ascontiguousarray(530+np.arange(1000)%60, dtype=float)
    t0=time.perf_counter()
    for _ in range(10000):
        enforce_physical_constraints(ps,pd)
    py_s=time.perf_counter()-t0
    try:
        import pipeline_scada_forecasting_predicting_flow_and_pressure_with_physics_informed_machine_learning_in_rs as rs
    except ImportError:
        print("Build rust extension"); return
    rs_s=rs.bench_kernel_py(ps,pd,10000)
    print(f"Python {py_s:.3f}s Rust {rs_s:.3f}s speedup {py_s/max(rs_s,1e-9):.1f}x")
    py=enforce_physical_constraints(ps[:100],pd[:100])
    rs_out=rs.enforce_physical_constraints_py(ps[:100],pd[:100])
    np.testing.assert_allclose(py[0], np.asarray(rs_out[0]), rtol=1e-10)
    np.testing.assert_allclose(py[1], np.asarray(rs_out[1]), rtol=1e-10)
    print("Correctness: OK")
if __name__=="__main__": main()
