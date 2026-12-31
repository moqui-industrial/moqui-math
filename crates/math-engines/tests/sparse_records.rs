//! Matrices and tensors of the database kept sparse (Language.md 8.10): `MtSparse` and `TtSparse` say that an element
//! without a record is 0; any other record still needs every element (E015). Indices given twice, outside the size or
//! not whole, element indices that do not give the linear index, a wrong `nnz`, a sparse tensor kept in a field or with
//! a fill value other than 0 are E047. The values are written here by hand; random matrices are run dense and sparse on
//! Reference, Faer and Candle and compared.
mod common;
use common::ir_of;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::BTreeMap;
use std::path::Path;

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

const TEXT: &str = "definition Mix : LinearAlgebra
  let I, J, K be sets
  let M ∈ ℝ^{3×2}
  let A ∈ ℝ^{I×J}
  let T ∈ ℝ^{I×J×K}
  let B ∈ 𝔹^{I×J}
  let C ∈ 𝔹^{J×K}
  let z ∈ ℝ^2
  let x ∈ ℝ^J
  w ≔ M z
  y ≔ A x
  t ≔ 2 T
  D ≔ B · C

model mix ≔ Mix solved by Direct
  where I = {a, b, c}, J = {p, q}, K = {u, v}, x = (3, 4), z = (3, 4),
        M = [1 0; 0 −2; 0 0], A = [1 0; 0 −2; 0 0],
        B = [1 0; 0 0; 1 1], C = [0 1; 1 0]
";

type Attrs = BTreeMap<String, String>;

fn attrs(pairs: &[(&str, &str)]) -> Attrs {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// The model with the elements of T written by hand, dense: every one of its 12 elements, `T_{ijk} = 100 i + 10 j + k`.
fn base() -> MathIr {
    let mut ir = ir_of(TEXT);
    for li in 0..12 {
        let (i, j, k) = (li / 4, li / 2 % 2, li % 2);
        let v = (100 * i + 10 * j + k).to_string();
        let id = format!("Mix_T_{li}");
        ir.insert_record(
            "moqui.math.TensorElement",
            &id,
            attrs(&[("tensorElementId", &id), ("tensorId", "Mix_T"), ("linearIndex", &li.to_string()), ("realValue", &v)]),
        );
    }
    ir
}

fn set(ir: &mut MathIr, entity: &str, id: &str, field: &str, value: &str) {
    ir.entities.get_mut(entity).unwrap().get_mut(id).unwrap().insert(field.into(), value.into());
}

/// The records of `entity` whose `realValue` is 0, taken away.
fn drop_zeros(ir: &mut MathIr, entity: &str, owner: &str, of: &str) {
    let records = ir.entities.get_mut(entity).unwrap();
    records.retain(|_, a| !(a.get(owner).map(String::as_str) == Some(of) && a.get("realValue").map(String::as_str) == Some("0")));
}

fn run(engine: &str, ir: &MathIr) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut plan = ProviderRegistry::with_builtin_pure_rust().get(engine).unwrap().compile(ir, &request)?;
    plan.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn values(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors[name].data.clone()
}

fn code(engine: &str, ir: &MathIr) -> (Option<&'static str>, String) {
    match run(engine, ir) {
        Ok(_) => (None, String::new()),
        Err(e) => (e.code, e.message),
    }
}

#[test]
fn a_sparse_record_reads_as_its_dense_form_on_every_engine() {
    let dense = base();
    let mut sparse = dense.clone();
    set(&mut sparse, "moqui.math.Matrix", "mix_M", "matrixTypeEnumId", "MtSparse");
    drop_zeros(&mut sparse, "moqui.math.MatrixComponent", "matrixId", "mix_M");
    set(&mut sparse, "moqui.math.Tensor", "mix_A", "tensorTypeEnumId", "TtSparse");
    drop_zeros(&mut sparse, "moqui.math.TensorElement", "tensorId", "mix_A");
    set(&mut sparse, "moqui.math.Tensor", "mix_B", "tensorTypeEnumId", "TtSparse");
    drop_zeros(&mut sparse, "moqui.math.TensorElement", "tensorId", "mix_B");
    // T: only the elements that are not 0, in an order other than their positions, and nnz said
    set(&mut sparse, "moqui.math.Tensor", "Mix_T", "tensorTypeEnumId", "TtSparse");
    set(&mut sparse, "moqui.math.Tensor", "Mix_T", "nnz", "11");
    drop_zeros(&mut sparse, "moqui.math.TensorElement", "tensorId", "Mix_T");
    let records = sparse.entities.get_mut("moqui.math.TensorElement").unwrap();
    let moved: Vec<(String, Attrs)> = records.iter().filter(|(_, a)| a.get("tensorId").map(String::as_str) == Some("Mix_T")).map(|(k, a)| (k.clone(), a.clone())).collect();
    for (k, a) in moved {
        records.remove(&k);
        let id = format!("z{}", 99 - a["linearIndex"].parse::<usize>().unwrap());
        records.insert(id.clone(), Attrs::from_iter(a.into_iter().map(|(f, v)| if f == "tensorElementId" { (f, id.clone()) } else { (f, v) })));
    }
    assert_eq!(sparse.entities["moqui.math.MatrixComponent"].values().filter(|a| a["matrixId"] == "mix_M").count(), 2);
    for engine in ENGINES {
        let (d, s) = (run(engine, &dense).unwrap(), run(engine, &sparse).unwrap_or_else(|e| panic!("{engine}: {}", e.message)));
        // M z and A x: (1·3, −2·4, 0)
        assert_eq!(values(&s, "w"), [3.0, -8.0, 0.0], "{engine}");
        assert_eq!(values(&s, "y"), [3.0, -8.0, 0.0], "{engine}");
        // B · C in 𝔹: a → v; b → nothing; c → u, v
        assert_eq!(values(&s, "D"), [0.0, 1.0, 0.0, 0.0, 1.0, 1.0], "{engine}");
        let t: Vec<f64> = (0..12).map(|li| 2.0 * (100 * (li / 4) + 10 * (li / 2 % 2) + li % 2) as f64).collect();
        assert_eq!(values(&s, "t"), t, "{engine}");
        for name in ["w", "y", "t", "D"] {
            assert_eq!(values(&d, name), values(&s, name), "{engine}: {name}");
        }
    }
}

#[test]
fn a_sparse_record_without_records_is_zero_and_a_dense_one_is_e015() {
    let mut zero = base();
    set(&mut zero, "moqui.math.Matrix", "mix_M", "matrixTypeEnumId", "MtSparse");
    zero.entities.get_mut("moqui.math.MatrixComponent").unwrap().retain(|_, a| a["matrixId"] != "mix_M");
    let mut missing = base();
    missing.entities.get_mut("moqui.math.MatrixComponent").unwrap().remove("mix_M_2_1");
    // a record that is there without a value is no 0, sparse or not
    let mut unvalued = base();
    set(&mut unvalued, "moqui.math.Matrix", "mix_M", "matrixTypeEnumId", "MtSparse");
    unvalued.entities.get_mut("moqui.math.MatrixComponent").unwrap().get_mut("mix_M_0_0").unwrap().remove("realValue");
    // no type is dense, as before
    let mut untyped = base();
    untyped.entities.get_mut("moqui.math.Matrix").unwrap().get_mut("mix_M").unwrap().remove("matrixTypeEnumId");
    untyped.entities.get_mut("moqui.math.MatrixComponent").unwrap().remove("mix_M_2_1");
    for engine in ENGINES {
        assert_eq!(values(&run(engine, &zero).unwrap(), "w"), [0.0, 0.0, 0.0], "{engine}");
        assert_eq!(code(engine, &missing).0, Some("E015"), "{engine}");
        assert_eq!(code(engine, &untyped).0, Some("E015"), "{engine}");
        let (c, m) = code(engine, &unvalued);
        assert_eq!((c, m.contains("mix_M_0_0")), (Some("E015"), true), "{engine}: {m}");
    }
}

#[test]
fn records_that_break_a_rule_are_e047_dense_or_sparse() {
    let component = |row: &str, col: &str| {
        attrs(&[
            ("matrixComponentId", "extra"),
            ("matrixId", "mix_M"),
            ("rowIndex", row),
            ("colIndex", col),
            ("componentTypeEnumId", "MctSparse"),
            ("realValue", "7"),
        ])
    };
    let mut cases: Vec<(&str, MathIr, &str)> = Vec::new();
    for sparse in [false, true] {
        let with = |a: Attrs| {
            let mut ir = base();
            if sparse {
                set(&mut ir, "moqui.math.Matrix", "mix_M", "matrixTypeEnumId", "MtSparse");
            }
            ir.insert_record("moqui.math.MatrixComponent", "extra", a);
            ir
        };
        cases.push(("twice", with(component("0", "0")), "the element at (0, 0) is given twice"));
        // a column past the last would have been read as the next row
        cases.push(("column", with(component("0", "2")), "extra has colIndex 2, not a whole number in [0, 2)"));
        cases.push(("row", with(component("3", "0")), "extra has rowIndex 3, not a whole number in [0, 3)"));
        cases.push(("negative", with(component("-1", "0")), "extra has rowIndex -1, not a whole number in [0, 3)"));
        cases.push(("half", with(component("0.5", "0")), "extra has rowIndex 0.5, not a whole number in [0, 3)"));
    }
    let tensor = |edit: &dyn Fn(&mut MathIr)| {
        let mut ir = base();
        set(&mut ir, "moqui.math.Tensor", "Mix_T", "tensorTypeEnumId", "TtSparse");
        edit(&mut ir);
        ir
    };
    cases.push(("linear", tensor(&|ir| set(ir, "moqui.math.TensorElement", "Mix_T_3", "linearIndex", "12")), "Mix_T_3 has linearIndex 12, not a whole number in [0, 12)"));
    cases.push(("nnz", tensor(&|ir| set(ir, "moqui.math.Tensor", "Mix_T", "nnz", "5")), "Tensor Mix_T: nnz is 5 and it has 12 elements"));
    cases.push(("field", tensor(&|ir| set(ir, "moqui.math.Tensor", "Mix_T", "storageTypeEnumId", "TstSparseCSR")), "kept as TstSparseCSR, in a field the run does not read"));
    cases.push(("fill", tensor(&|ir| set(ir, "moqui.math.Tensor", "Mix_T", "fillValueReal", "1")), "its elements without a record would be 1"));
    cases.push(("symbolic fill", tensor(&|ir| set(ir, "moqui.math.Tensor", "Mix_T", "fillValueSymbolic", "θ")), "would be θ"));
    // element indices: one per axis, inside its size, in row-major order; T_5 is (1, 0, 1)
    let index = |ir: &mut MathIr, axis: usize, value: &str| {
        let id = format!("Mix_T_5#{axis}");
        let axis = axis.to_string();
        ir.insert_record(
            "moqui.math.TensorElementIndex",
            &id,
            attrs(&[("tensorElementId", "Mix_T_5"), ("axisIndex", &axis), ("dimensionValue", value)]),
        );
    };
    let indices = "the TensorElementIndex of Mix_T_5 do not give its linearIndex 5";
    cases.push(("index other", tensor(&|ir| {
        index(ir, 0, "1");
        index(ir, 1, "1");
        index(ir, 2, "1");
    }), indices));
    cases.push(("index incomplete", tensor(&|ir| {
        index(ir, 0, "1");
        index(ir, 2, "1");
    }), indices));
    cases.push(("index outside", tensor(&|ir| {
        index(ir, 0, "0");
        index(ir, 1, "0");
        index(ir, 2, "5");
    }), indices));
    for engine in ENGINES {
        for (name, ir, want) in &cases {
            let (c, m) = code(engine, ir);
            assert!(c == Some("E047") && m.contains(want), "{engine}: {name}: {c:?} {m}");
        }
    }
    // the right indices, and a fill value of 0, are read
    let fine = tensor(&|ir| {
        index(ir, 0, "1");
        index(ir, 1, "0");
        index(ir, 2, "1");
        set(ir, "moqui.math.Tensor", "Mix_T", "fillValueReal", "0");
        set(ir, "moqui.math.Tensor", "Mix_T", "storageTypeEnumId", "TstRowElement");
    });
    for engine in ENGINES {
        assert_eq!(values(&run(engine, &fine).unwrap(), "t")[5], 202.0, "{engine}");
    }
}

/// A matrix of random values with about `density` of them not 0, as text.
fn random(seed: &mut u64, rows: usize, cols: usize, density: f64) -> Vec<Vec<f64>> {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..rows)
        .map(|_| {
            (0..cols)
                .map(|_| if next() < density { ((next() * 20.0).floor() - 10.0) / 2.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

#[test]
fn random_matrices_give_the_same_products_dense_and_sparse() {
    let mut seed = 7u64;
    for (rows, cols, density) in [(1, 1, 0.0), (1, 1, 1.0), (4, 3, 0.2), (5, 7, 0.5), (8, 2, 0.9), (6, 6, 0.0)] {
        let m = random(&mut seed, rows, cols, density);
        let v = random(&mut seed, cols, 1, 1.0);
        let text = |vals: &[Vec<f64>]| vals.iter().map(|r| r.iter().map(|x| format!("{x}").replace('-', "−")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("; ");
        let src = format!(
            "definition P : LinearAlgebra\n  let M ∈ ℝ^{{{rows}×{cols}}}\n  let v ∈ ℝ^{{{cols}×1}}\n  w ≔ M v\n\nmodel p ≔ P solved by Direct\n  where M = [{}], v = [{}]\n",
            text(&m),
            text(&v)
        );
        let dense = ir_of(&src);
        let mut sparse = dense.clone();
        set(&mut sparse, "moqui.math.Matrix", "p_M", "matrixTypeEnumId", "MtSparse");
        drop_zeros(&mut sparse, "moqui.math.MatrixComponent", "matrixId", "p_M");
        let want: Vec<f64> = m.iter().map(|r| r.iter().zip(&v).map(|(a, b)| a * b[0]).sum::<f64>() + 0.0).collect();
        for engine in ENGINES {
            let (d, s) = (run(engine, &dense).unwrap(), run(engine, &sparse).unwrap());
            assert_eq!(values(&d, "w"), values(&s, "w"), "{engine}: {rows}×{cols} at {density}");
            let got: Vec<f64> = values(&s, "w").iter().map(|x| x + 0.0).collect();
            assert_eq!(got, want, "{engine}: {rows}×{cols} at {density}");
        }
    }
}

#[test]
fn a_sparse_matrix_record_solves_as_the_pairs_of_a_tuple_set() {
    // Language.md 8.10: K ∈ ℝ^E over the pairs it has, and the same K as a sparse 3 × 3 record
    let grid = "definition Grid : LinearAlgebra, Analysis
  let V be a set
  let E ⊆ V × V
  let K ∈ ℝ^E,  b ∈ ℝ^V
  x ≔ K \\ b

model g ≔ Grid solved by Direct
  where V = {1, 2, 3}, E = {(1,1), (1,2), (2,1), (2,2), (2,3), (3,2), (3,3)},
        K = (4, −1, −1, 4, −1, −1, 4), b = (1, 2, 3)
";
    let record = "definition Dense : LinearAlgebra
  let K ∈ ℝ^{3×3}
  let b ∈ ℝ^{3×1}
  x ≔ K \\ b

model d ≔ Dense solved by Direct
  where K = [4 −1 0; −1 4 −1; 0 −1 4], b = [1; 2; 3]
";
    let mut sparse = ir_of(record);
    set(&mut sparse, "moqui.math.Matrix", "d_K", "matrixTypeEnumId", "MtSparse");
    drop_zeros(&mut sparse, "moqui.math.MatrixComponent", "matrixId", "d_K");
    assert_eq!(sparse.entities["moqui.math.MatrixComponent"].values().filter(|a| a["matrixId"] == "d_K").count(), 7);
    let pairs = run("MmsmFaer", &ir_of(grid)).unwrap();
    // Faer is the engine that solves (docs/Providers.md): the reference executor and Candle refuse `\`
    for engine in ["MmsmFaer"] {
        let got = values(&run(engine, &sparse).unwrap(), "x");
        let want = values(&pairs, "x");
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12), "{engine}: {got:?} {want:?}");
    }
}
