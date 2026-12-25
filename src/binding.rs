//! Where a model read from its records becomes what an engine is given (as `binding.rs` of moqui-device-gateway):
//! the `PlanRequest` with the seed's defaults, and the check of the model's engine settings. The engines see the IR
//! and this request only, never the entities nor the conf.

use crate::conf::MathConf;
use math_engines::{MathError, PlanRequest};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::vocab::{Vocabulary, canonical_training_setting, setting_engine, training_setting_alias};
use math_text::text;

/// The request of a run: the model, the outputs asked for and the seed's `ParameterDef` defaults by id (ADR 0007),
/// which engines read instead of a literal of their own. The model's own settings (`with`, Language.md 8.6) are
/// `Parameter`s of the IR, read before these defaults. The limits are the server's, and no model raises them.
pub fn plan_request(model_id: &str, outputs: &[String], vocab: &SeedVocabulary, conf: &MathConf) -> PlanRequest {
    PlanRequest {
        model_id: Some(model_id.to_string()),
        outputs: outputs.to_vec(),
        defaults: vocab.parameter_defaults(),
        choices: vocab.parameter_choices(),
        derivative_coefficients: Some(conf.derivative_coefficients),
    }
}

/// The digest of the defaults a run is given (Language.md 8.0): the numeric defaults and the choices of the
/// vocabulary, by id, in order.
pub fn defaults_hash(vocab: &SeedVocabulary) -> String {
    let defaults: std::collections::BTreeMap<String, String> =
        vocab.parameter_defaults().into_iter().map(|(k, v)| (k, format!("{v:e}"))).collect();
    let choices: std::collections::BTreeMap<String, String> = vocab.parameter_choices().into_iter().collect();
    let text = serde_json::json!({ "defaults": defaults, "choices": choices }).to_string();
    math_lang::lower::source_hash(&text)
}

/// E022: a setting of the model (`with`, Language.md 8.6) of a `PcEngine<E>` class whose engine is not the run's,
/// or a conflict between a shared `Engine*` setting and its historical `LibTorch*` alias.
pub fn check_settings(ir: &MathIr, model_id: &str, engine: &str, vocab: &SeedVocabulary) -> Result<(), MathError> {
    let method_trains = ir
        .entities
        .get("moqui.math.MathModel")
        .and_then(|m| m.get(model_id))
        .and_then(|m| m.get("solvingMethodEnumId"))
        .and_then(|method| vocab.enum_info(method))
        .is_some_and(|e| e.option_value.as_deref() == Some("training"));
    let mut params: Vec<_> = ir
        .entities
        .get("moqui.math.Parameter")
        .into_iter()
        .flat_map(|m| m.iter())
        .collect();
    params.sort_by(|a, b| a.0.cmp(b.0));
    let model_defs: std::collections::HashSet<&str> = params
        .iter()
        .filter(|(_, p)| p.get("mathModelId").map(String::as_str) == Some(model_id) && !p.contains_key("parameterAlias"))
        .filter_map(|(_, p)| p.get("parameterDefId").map(String::as_str))
        .collect();
    for (id, p) in params {
        if p.get("mathModelId").map(String::as_str) != Some(model_id) || p.contains_key("parameterAlias") {
            continue;
        }
        let Some(def_id) = p.get("parameterDefId") else {
            continue;
        };
        if let Some(alias) = training_setting_alias(def_id)
            && model_defs.contains(alias)
        {
            return Err(MathError::coded(
                "E022",
                text!(
                    "`${name}` and its alias `${alias}` cannot both be set on the same model",
                    name = def_id.clone(),
                    alias
                ),
                id,
            ));
        }
        let Some(def) = vocab.parameter_def(def_id) else {
            continue;
        };
        let is_training_alias = canonical_training_setting(def_id).is_some()
            && (method_trains || matches!(engine, "MmsmCandle" | "MmsmLibTorch"));
        if let Some(Some(owner)) = setting_engine(vocab, def)
            && owner != engine
            && !is_training_alias
        {
            return Err(MathError::coded(
                "E022",
                text!(
                    "${setting} is a setting of ${owner}, the model runs on ${engine}",
                    setting = def_id.clone(),
                    owner,
                    engine = engine.to_string()
                ),
                id,
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use math_lang::{Options, translate};

    #[test]
    fn a_setting_of_another_engine_than_the_runs_is_e022() {
        let vocab = SeedVocabulary::load_from_component_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        let src = "definition Q : Nlp, Optimisation\n\n  min_{x ∈ ℝ}  (x − 1)²\n\n\
                   model q ≔ Q solved by QuasiNewton with ArgminMaxIters = 50, EngineSeed = 7\n";
        let ir = MathIr::from_seed_xml(&translate(src, "q.math", &vocab, &Options::default()).unwrap().xml).unwrap();
        assert!(
            check_settings(&ir, "q", "MmsmArgmin", &vocab).is_ok(),
            "the engine's setting and one of any engine"
        );
        let e = check_settings(&ir, "q", "MmsmClarabel", &vocab).unwrap_err();
        assert_eq!((e.code, e.record.as_deref()), (Some("E022"), Some("q.ArgminMaxIters")));
        assert_eq!(
            e.text.to_string(),
            "ArgminMaxIters is a setting of MmsmArgmin, the model runs on MmsmClarabel"
        );
        let conf = MathConf {
            derivative_coefficients: 64,
            ..MathConf::parse_table("<moqui-conf/>").unwrap()
        };
        let request = plan_request("q", &[], &vocab, &conf);
        assert_eq!(request.derivative_coefficients, Some(64), "the server's limit");
        assert_eq!(
            request.defaults.get("ArgminMaxIters"),
            Some(&10000.0),
            "the seed's default"
        );
        assert_eq!(
            request.choices.get("ArgminLineSearch").map(String::as_str),
            Some("AlsMoreThuente"),
            "the seed's default choice"
        );
    }

    /// A choice setting (Language.md 8.6) is the `Parameter` with the `enumId` of the choice.
    #[test]
    fn a_choice_setting_is_a_parameter_with_its_enum() {
        let vocab = SeedVocabulary::load_from_component_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        let src = "definition Q : Nlp, Optimisation\n\n  min_{x ∈ ℝ}  (x − 1)²\n\n\
                   model q ≔ Q solved by QuasiNewton with ArgminQuasiNewton = Bfgs, ArgminLineSearch = HagerZhang\n";
        let xml = translate(src, "q.math", &vocab, &Options::default()).unwrap().xml;
        for (def, choice) in [("ArgminQuasiNewton", "AqnBfgs"), ("ArgminLineSearch", "AlsHagerZhang")] {
            assert!(
                xml.contains(&format!(
                    "parameterId=\"q.{def}\" parameterDefId=\"{def}\" mathModelId=\"q\" parameterEnumId=\"{choice}\""
                )),
                "{xml}"
            );
        }
        let ir = MathIr::from_seed_xml(&xml).unwrap();
        assert!(check_settings(&ir, "q", "MmsmArgmin", &vocab).is_ok());
    }
}
