//! A record of Moqui as an input (Language.md 11.17): a role, its object in the model, a projection read at the run.
//! The records are checked one by one; the run itself is in test/MathObjectInput.spec.js.

use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).expect("seed")
}

fn record<'a>(t: &'a math_lang::Translation, entity: &str, id: &str) -> Option<&'a math_lang::emit::Record> {
    // the key of a record: its own id field, or the transformation and the index of an operand
    let key = |r: &math_lang::emit::Record| match r.entity.as_str() {
        "moqui.math.TransformationOperand" => format!("{}|{}", attr(r, "transformationId")?, attr(r, "operandIndex")?).into(),
        e => {
            let short = e.rsplit('.').next()?;
            attr(r, &format!("{}{}Id", short[..1].to_lowercase(), &short[1..])).map(str::to_string)
        }
    };
    t.records.iter().find(|r| r.entity == entity && key(r).as_deref() == Some(id))
}

fn attr<'a>(r: &'a math_lang::emit::Record, key: &str) -> Option<&'a str> {
    r.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn codes(src: &str) -> Vec<String> {
    match translate(src, "objects.math", &vocab(), &Options::default()) {
        Ok(_) => Vec::new(),
        Err(d) => d.into_iter().map(|d| d.code.to_string()).collect(),
    }
}

const ORDER: &str = "definition Order : LinearAlgebra
  let a, b be objects
  t ≔ Title(a)
  d ≔ Factor(a) − Factor(b)

model ab ≔ Order
  where a = \"A1\", b = \"B1\"
";

#[test]
fn a_projection_is_a_transformation_of_its_role_and_names_its_parameter_def() {
    let t = translate(ORDER, "objects.math", &vocab(), &Options::default()).expect("translates");
    // the role: a Parameter without value, of a ParameterDef of type PtCategoryObject
    let role_def = record(&t, "moqui.math.ParameterDef", "Order_a").expect("role def");
    assert_eq!(attr(role_def, "parameterTypeEnumId"), Some("PtCategoryObject"));
    let role = record(&t, "moqui.math.Parameter", "Order_a").expect("role");
    assert_eq!(attr(role, "numericValue"), None);
    // the object: a Parameter of the model with categoryObjectId
    let object = record(&t, "moqui.math.Parameter", "ab.b").expect("object");
    assert_eq!(attr(object, "categoryObjectId"), Some("B1"));
    assert_eq!(attr(object, "parameterDefId"), Some("Order_b"));
    // d: the left operand reads a, the right one b, each through Factor
    for (index, role) in [(0, "Order_a"), (1, "Order_b")] {
        let projection = format!("Order_d_Op_{index}");
        let p = record(&t, "moqui.math.Transformation", &projection).expect("projection");
        assert_eq!(attr(p, "transformationTypeEnumId"), Some("TtObjectProjection"));
        let of_role = record(&t, "moqui.math.TransformationOperand", &format!("{projection}|0")).expect("operand 0");
        assert_eq!(attr(of_role, "operandParameterId"), Some(role));
        let named = record(&t, "moqui.math.Parameter", &format!("{projection}_Op_1")).expect("named");
        assert_eq!(attr(named, "parameterDefId"), Some("Factor"));
    }
    // a text: the whole right side of t, whose ParameterDef is a text
    assert_eq!(attr(record(&t, "moqui.math.ParameterDef", "Order_t").expect("t"), "parameterTypeEnumId"), Some("PtTextLong"));
    assert_eq!(attr(record(&t, "moqui.math.Parameter", "Order_t_Op_1").expect("Title"), "parameterDefId"), Some("Title"));
}

#[test]
fn a_role_a_text_or_a_number_in_the_wrong_place_is_m043() {
    let def = |body: &str| format!("definition Bad : LinearAlgebra\n  let c be an object\n  let x ∈ ℝ\n{body}");
    assert_eq!(codes(&def("  y ≔ c x\n")), ["M043"]);
    assert_eq!(codes(&def("  y ≔ Body(c) + 1\n")), ["M043"]);
    assert_eq!(codes(&def("  y ≔ Factor(x)\n")), ["M043"]);
    assert_eq!(codes(&def("  t ≔ Body(c)\n  y ≔ t + 1\n")), ["M043"]);
    assert_eq!(codes(&def("  y ≔ Factor(c, c)\n")), ["M043"]);
    assert_eq!(codes(&format!("{}\nmodel m ≔ Bad\n  where c = 3\n", def("  y ≔ Factor(c)\n"))), ["M043"]);
    // a name declared in the definition is the definition's, not a projection
    assert!(codes("definition Own : LinearAlgebra\n  let Factor, x ∈ ℝ\n  y ≔ Factor x\n").is_empty());
}
