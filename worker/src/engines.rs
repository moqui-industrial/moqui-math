//! Feature-gated native worker engine adapters (`M7`–`M8`).
//!
//! Each engine is compiled only when its feature (`libtorch`, `ort`, `highs`,
//! `scip`, `opencv`, `openfoam`) is enabled on `moqui-math-worker`.

use math_ir::MathIr;
use std::collections::BTreeSet;

/// Validates an OpenFOAM case IR before launching external `blockMesh`/`icoFoam`/`simpleFoam`
/// (`T8.5`): rejects cases with missing boundary conditions before invoking OpenFOAM.
pub fn validate_openfoam_case(ir: &MathIr) -> Result<(), String> {
    let mut patches = BTreeSet::new();
    if let Some(groups) = ir.entities.get("moqui.math.MeshGroup") {
        for (_id, attrs) in groups {
            if let Some(name) = attrs.get("groupName") {
                patches.insert(name.clone());
            }
        }
    }
    let mut covered = BTreeSet::new();
    if let Some(data) = ir.entities.get("moqui.math.MathModelData") {
        for (_id, attrs) in data {
            if let Some(purpose) = attrs.get("dataPurposeEnumId")
                && purpose.starts_with("MmdpBc")
                && let Some(mg) = attrs.get("meshGroupId")
            {
                covered.insert(mg.clone());
            }
        }
    }
    for p in patches {
        if !covered.contains(&p) {
            return Err(format!(
                "OpenFOAM case missing boundary condition for patch `{p}`"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn openfoam_rejects_missing_boundary_condition_before_launch() {
        let mut ir = MathIr::new();
        let mut g = BTreeMap::new();
        g.insert("groupName".into(), "inlet".into());
        ir.insert_record("moqui.math.MeshGroup", "g_inlet", g);
        let err = validate_openfoam_case(&ir).unwrap_err();
        assert!(err.contains("inlet"));
    }
}
