//! Feature-gated native worker engine adapters (`M7`–`M8`).
//!
//! Each engine is compiled only when its feature (`libtorch`, `ort`, `highs`,
//! `scip`, `opencv`, `openfoam`) is enabled on `moqui-math-worker`.

use math_ir::MathIr;
use std::collections::{BTreeMap, BTreeSet};

/// Validates an OpenFOAM case before launching `blockMesh`/`icoFoam`/`simpleFoam` (`T8.5`): every boundary patch
/// of the mesh (`MeshGroup` with purpose `MgpBoundaryCondition`) has a boundary condition among the model's
/// `MathModelData` (purpose `MmdpBc…`), matched by `meshGroupId`. The error names the patch by its `groupName`.
pub fn validate_openfoam_case(ir: &MathIr, model_id: &str) -> Result<(), String> {
    let mut patches: BTreeMap<String, String> = BTreeMap::new();
    if let Some(groups) = ir.entities.get("moqui.math.MeshGroup") {
        for (id, attrs) in groups {
            if attrs.get("purposeEnumId").map(String::as_str) == Some("MgpBoundaryCondition") {
                patches.insert(
                    id.clone(),
                    attrs.get("groupName").cloned().unwrap_or_else(|| id.clone()),
                );
            }
        }
    }
    let mut covered = BTreeSet::new();
    if let Some(data) = ir.entities.get("moqui.math.MathModelData") {
        for attrs in data.values() {
            if attrs.get("mathModelId").map(String::as_str) == Some(model_id)
                && attrs.get("purposeEnumId").is_some_and(|p| p.starts_with("MmdpBc"))
                && let Some(mg) = attrs.get("meshGroupId")
            {
                covered.insert(mg.clone());
            }
        }
    }
    for (id, name) in &patches {
        if !covered.contains(id) {
            return Err(format!(
                "OpenFOAM case `{model_id}`: nessuna condizione al contorno per il patch `{name}` ({id})"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cavity() -> MathIr {
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../test/math/openfoam_cavity.expected.xml"
        ))
        .unwrap();
        MathIr::from_seed_xml(&xml).unwrap()
    }

    #[test]
    fn openfoam_cavity_has_a_condition_on_every_patch() {
        let ir = cavity();
        validate_openfoam_case(&ir, "CavityIcoFoam").unwrap();
        validate_openfoam_case(&ir, "CavityFvm").unwrap();
    }

    #[test]
    fn openfoam_rejects_a_patch_without_condition_before_launch() {
        let mut ir = cavity();
        // drop the front-and-back condition of CavityIcoFoam
        ir.entities
            .get_mut("moqui.math.MathModelData")
            .unwrap()
            .remove("CavityIcoFoam_Data_4");
        let err = validate_openfoam_case(&ir, "CavityIcoFoam").unwrap_err();
        assert!(
            err.contains("Γ_fb") && err.contains("IncompressibleCavityFlow_Gamma_fb"),
            "{err}"
        );
        // the other model still has it
        validate_openfoam_case(&ir, "CavityFvm").unwrap();
    }
}
