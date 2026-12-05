# Execution Providers

> Skeleton created in M0; populated in M5–M7 as pure-Rust and worker engines are implemented.

## Engine Dispatch

Every `solvingMethod` maps deterministically to an execution backend:
- Pure-Rust in-process (`faer`, `nalgebra`, `ode_solvers`, `petgraph`)
- Isolated worker process (`moqui-math-worker`: `tch`, `highs`, `russcip`, `ort`, `opencv`, OpenFOAM)

Methods without a wired engine fail explicitly with an error (no silent fallback).
