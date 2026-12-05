//! `Pumpkin` constraint programming provider (`MmsmPumpkin`, T5.7).

use pumpkin_solver::Solver;
use pumpkin_solver::constraints;
use pumpkin_solver::results::{ProblemSolution, SatisfactionResult};
use pumpkin_solver::termination::Indefinite;
use pumpkin_solver::variables::TransformableVariable;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpStatus {
    Satisfiable(Vec<i32>),
    Unsatisfiable,
    Unknown,
}

/// Solves N-queens using `pumpkin-solver` (`all_different` on columns and diagonals).
pub fn solve_n_queens(n: usize) -> CpStatus {
    let mut solver = Solver::default();
    let cols: Vec<_> = (0..n)
        .map(|_| solver.new_bounded_integer(0, (n as i32) - 1))
        .collect();

    let diag1: Vec<_> = (0..n)
        .map(|_| solver.new_bounded_integer(-(n as i32), (n as i32) * 2))
        .collect();
    let diag2: Vec<_> = (0..n)
        .map(|_| solver.new_bounded_integer(-(n as i32), (n as i32) * 2))
        .collect();

    // Link diag1[i] = cols[i] + i, diag2[i] = cols[i] - i
    let tag = solver.new_constraint_tag();
    for i in 0..n {
        let _ = solver
            .add_constraint(constraints::equals(
                [cols[i].scaled(1), diag1[i].scaled(-1)],
                -(i as i32),
                tag,
            ))
            .post();
        let _ = solver
            .add_constraint(constraints::equals(
                [cols[i].scaled(1), diag2[i].scaled(-1)],
                i as i32,
                tag,
            ))
            .post();
    }
    let _ = solver
        .add_constraint(constraints::all_different(cols.clone(), tag))
        .post();
    let _ = solver
        .add_constraint(constraints::all_different(diag1, tag))
        .post();
    let _ = solver
        .add_constraint(constraints::all_different(diag2, tag))
        .post();

    let mut brancher = solver.default_brancher();
    match solver.satisfy(&mut brancher, &mut Indefinite) {
        SatisfactionResult::Satisfiable(sol) => {
            let s = sol.solution();
            let vals = cols.iter().map(|&v| s.get_integer_value(v)).collect();
            CpStatus::Satisfiable(vals)
        }
        SatisfactionResult::Unsatisfiable(_, _) => CpStatus::Unsatisfiable,
        SatisfactionResult::Unknown(_, _) => CpStatus::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n_queens_oracles_8_sat_3_unsat() {
        match solve_n_queens(8) {
            CpStatus::Satisfiable(cols) => {
                assert_eq!(cols.len(), 8);
                for i in 0..8 {
                    for j in (i + 1)..8 {
                        assert_ne!(cols[i], cols[j]);
                        assert_ne!((cols[i] - cols[j]).abs(), (i as i32 - j as i32).abs());
                    }
                }
            }
            other => panic!("expected 8-queens satisfiable, got {other:?}"),
        }

        assert_eq!(solve_n_queens(3), CpStatus::Unsatisfiable);
    }
}
