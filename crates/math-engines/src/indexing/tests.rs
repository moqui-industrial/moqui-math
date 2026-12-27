//! CoordinateSystemAxisPlan.md A3: the indexing systems as records, read back from seed XML with no text, no label
//! and no id parsing (AX07–AX15, CS01–CS05).

use super::{Domain, axes, members, system_axes};
use math_ir::MathIr;

/// Two sets I = (a, b), K = (c, d) with their groups, under any ids; the ids sort against the order of the members,
/// so that only `sequenceNum` gives it.
fn sets(i: &str, k: &str, gi: &str, gk: &str) -> String {
    format!(
        r#"<moqui.basic.EnumerationType enumTypeId="{i}" description="I"/>
<moqui.basic.EnumerationType enumTypeId="{k}" description="K"/>
<moqui.basic.Enumeration enumId="{i}_1" enumTypeId="{i}" enumCode="b"/>
<moqui.basic.Enumeration enumId="{i}_2" enumTypeId="{i}" enumCode="a"/>
<moqui.basic.Enumeration enumId="{k}_1" enumTypeId="{k}" enumCode="d"/>
<moqui.basic.Enumeration enumId="{k}_2" enumTypeId="{k}" enumCode="c"/>
<moqui.basic.Enumeration enumId="{gi}" enumTypeId="EnumGroup" relatedEnumTypeId="{i}"/>
<moqui.basic.EnumGroupMember enumGroupEnumId="{gi}" enumId="{i}_1" sequenceNum="2"/>
<moqui.basic.EnumGroupMember enumGroupEnumId="{gi}" enumId="{i}_2" sequenceNum="1"/>
<moqui.basic.Enumeration enumId="{gk}" enumTypeId="EnumGroup" relatedEnumTypeId="{k}"/>
<moqui.basic.EnumGroupMember enumGroupEnumId="{gk}" enumId="{k}_1" sequenceNum="2"/>
<moqui.basic.EnumGroupMember enumGroupEnumId="{gk}" enumId="{k}_2" sequenceNum="1"/>
"#
    )
}

fn system(id: &str, axes: &[&str]) -> String {
    let mut s = format!(r#"<moqui.math.CoordinateSystem coordinateSystemId="{id}" coordinateSystemTypeEnumId="CstIndexed" name="axes"/>"#);
    for (k, a) in axes.iter().enumerate() {
        s += &format!("\n<moqui.math.CoordinateSystemAxis coordinateSystemId=\"{id}\" axisIndex=\"{k}\" {a}/>");
    }
    s
}

fn set(t: &str, g: &str) -> String {
    format!(r#"axisTypeEnumId="CsatSet" indexEnumTypeId="{t}" indexEnumGroupId="{g}""#)
}

fn matrix(id: &str, cs: &str) -> String {
    format!(
        r#"<moqui.math.Tensor tensorId="{id}" rank="2" shape="[2,2]" coordinateSystemId="{cs}"/>
<moqui.math.TensorElement tensorElementId="{id}_0" tensorId="{id}" linearIndex="0" realValue="1"/>
<moqui.math.TensorElement tensorElementId="{id}_1" tensorId="{id}" linearIndex="1" realValue="2"/>
<moqui.math.TensorElement tensorElementId="{id}_2" tensorId="{id}" linearIndex="2" realValue="3"/>
<moqui.math.TensorElement tensorElementId="{id}_3" tensorId="{id}" linearIndex="4" realValue="4"/>"#
    )
}

fn ir(body: &str) -> MathIr {
    MathIr::from_seed_xml(&format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<entity-facade-xml type=\"seed\">\n{body}\n</entity-facade-xml>\n"))
        .unwrap()
}

/// The member pair of each of the four places of a 2 × 2 array, row-major.
fn pairs(ir: &MathIr, id: &str) -> Vec<(String, String)> {
    let d = axes(ir, id).unwrap().expect("an indexing system");
    let (r, c) = (members(ir, &d[0]).unwrap(), members(ir, &d[1]).unwrap());
    (0..2).flat_map(|i| (0..2).map(move |j| (i, j))).map(|(i, j)| (r[i].clone(), c[j].clone())).collect()
}

fn p(a: &str, b: &str) -> (String, String) {
    (a.into(), b.into())
}

fn err(ir: &MathIr, id: &str) -> String {
    let e = axes(ir, id).unwrap_err();
    format!("{} {}", e.code.unwrap_or("-"), e.message)
}

/// AX08: the same numbers over I × K and over K × I are two arrays with two systems; every place has its own pair,
/// after a read from records alone (the oracle of the plan, by hand).
#[test]
fn the_same_numbers_over_i_by_k_and_k_by_i_name_their_places() {
    let x = ir(&[
        sets("S_I", "S_K", "G_I", "G_K"),
        system("CS_IK", &[&set("S_I", "G_I"), &set("S_K", "G_K")]),
        system("CS_KI", &[&set("S_K", "G_K"), &set("S_I", "G_I")]),
        matrix("A_IK", "CS_IK"),
        matrix("A_KI", "CS_KI"),
    ]
    .join("\n"));
    assert_eq!(pairs(&x, "A_IK"), [p("a", "c"), p("a", "d"), p("b", "c"), p("b", "d")]);
    assert_eq!(pairs(&x, "A_KI"), [p("c", "a"), p("c", "b"), p("d", "a"), p("d", "b")]);
}

/// AX10, AX13: other ids, other record order, no label anywhere: the same members at the same places.
#[test]
fn the_ids_and_the_order_of_the_records_do_not_change_the_places() {
    let x = ir(&[
        matrix("zz9", "q1"),
        system("q1", &[&set("t7", "g3"), &set("t2", "g8")]),
        sets("t7", "t2", "g3", "g8"),
    ]
    .join("\n"));
    assert_eq!(pairs(&x, "zz9"), [p("a", "c"), p("a", "d"), p("b", "c"), p("b", "d")]);
}

/// AX09: a set repeated (I × I) and a positional axis between two sets (I × 3 × J) keep their places.
#[test]
fn a_repeated_set_and_a_positional_axis_between_two_sets_keep_their_places() {
    let x = ir(&[
        sets("S_I", "S_K", "G_I", "G_K"),
        system("CS_II", &[&set("S_I", "G_I"), &set("S_I", "G_I")]),
        system("CS_I3K", &[&set("S_I", "G_I"), r#"axisTypeEnumId="CsatPositional""#, &set("S_K", "G_K")]),
        r#"<moqui.math.Tensor tensorId="II" rank="2" shape="[2,2]" coordinateSystemId="CS_II"/>"#.into(),
        r#"<moqui.math.Tensor tensorId="W" rank="3" shape="[2,3,2]" coordinateSystemId="CS_I3K"/>"#.into(),
    ]
    .join("\n"));
    let ii = axes(&x, "II").unwrap().unwrap();
    assert_eq!(ii[0], ii[1]);
    let w = axes(&x, "W").unwrap().unwrap();
    assert_eq!(w[1], Domain::Positional);
    assert_eq!(members(&x, &w[0]).unwrap(), ["a", "b"]);
    assert_eq!(members(&x, &w[2]).unwrap(), ["c", "d"]);
}

/// AX07, AX14, AX15: a set of a definition (type only), a size by a scalar, a tuple set.
#[test]
fn every_kind_of_axis_is_read_as_its_kind() {
    let x = ir(&[
        sets("S_I", "S_K", "G_I", "G_K"),
        r#"<moqui.math.Parameter parameterId="n" symbol="n"/>"#.into(),
        r#"<moqui.math.Tensor tensorId="E" rank="2" shape="[3,2]" purposeEnumId="TpTupleSet"/>"#.into(),
        system("CS", &[r#"axisTypeEnumId="CsatSet" indexEnumTypeId="S_I""#, r#"axisTypeEnumId="CsatParameter" parameterId="n""#, r#"axisTypeEnumId="CsatTuples" tupleTensorId="E""#]),
        r#"<moqui.math.Tensor tensorId="X" rank="3" shape="[I,n,E]" coordinateSystemId="CS"/>"#.into(),
    ]
    .join("\n"));
    let d = axes(&x, "X").unwrap().unwrap();
    assert_eq!(
        d,
        [
            Domain::Set { type_id: Some("S_I".into()), group: None },
            Domain::Parameter("n".into()),
            Domain::Tuples("E".into())
        ]
    );
    assert_eq!(members(&x, &d[0]), None, "a set of a definition has no members yet");
}

/// CS02: an array that names no system has positional axes only and needs no system.
#[test]
fn an_array_without_a_system_is_positional() {
    let x = ir(r#"<moqui.math.Tensor tensorId="N" rank="2" shape="[2,2]"/>"#);
    assert_eq!(axes(&x, "N").unwrap(), None);
}

/// CS05: one system named by two arrays: each reads the same axes; the system is not the model's.
#[test]
fn one_system_is_read_alike_by_two_arrays() {
    let x = ir(&[sets("S_I", "S_K", "G_I", "G_K"), system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_K")]), matrix("A", "CS"), matrix("B", "CS")].join("\n"));
    assert_eq!(pairs(&x, "A"), pairs(&x, "B"));
}

/// CS01, CS02, CS03: what breaks a rule of 8.3 is E045, read from the records, whatever the entity rules did.
#[test]
fn a_system_that_breaks_a_rule_is_refused() {
    let base = sets("S_I", "S_K", "G_I", "G_K");
    let case = |extra: &str| ir(&format!("{base}\n{extra}\n<moqui.math.Tensor tensorId=\"A\" rank=\"2\" shape=\"[2,2]\" coordinateSystemId=\"CS\"/>"));
    let frame = ir(r#"<moqui.math.CoordinateSystem coordinateSystemId="CS" coordinateSystemTypeEnumId="CstCartesian" name="f"/>
<moqui.math.Tensor tensorId="A" rank="2" shape="[2,2]" coordinateSystemId="CS"/>"#);
    assert!(err(&frame, "A").contains("E045") && err(&frame, "A").contains("names no vectorSpaceEnumId"), "{}", err(&frame, "A"));
    let cases = [
        (system("CS", &[&set("S_I", "G_I")]), "axis 1 is missing; the array A has rank 2"),
        (system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_K"), &set("S_K", "G_K")]), "axis 2 is past the rank 2"),
        (system("CS", &[&set("S_I", "G_I"), r#"axisTypeEnumId="CsatPositional" indexEnumTypeId="S_K""#]), "axis 1 is CsatPositional and has indexEnumTypeId"),
        (system("CS", &[&set("S_I", "G_I"), r#"axisTypeEnumId="CsatSet" indexEnumTypeId="S_K" parameterId="n""#]), "axis 1 is CsatSet and has parameterId"),
        (system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_I")]), "the group G_I of axis 1 is of the set S_I, not of S_K"),
        (system("CS", &[&set("S_I", "G_I"), &set("S_K", "S_K_1")]), "the group S_K_1 of axis 1 is not a group of members"),
        (system("CS", &[&set("S_I", "G_I"), r#"axisTypeEnumId="CsatSet""#]), "axis 1 is a set and names neither"),
        (system("CS", &[&set("S_I", "G_I"), r#"axisTypeEnumId="CsatTuples" tupleTensorId="A""#]), "the tuple set of an axis is the array A itself"),
        (system("CS", &[&set("S_I", "G_I"), r#"axisTypeEnumId="TatDense""#]), "axis 1 is of no kind of axis"),
    ];
    for (records, expected) in cases {
        let x = case(&records);
        let e = err(&x, "A");
        assert!(e.starts_with("E045") && e.contains(expected), "{expected}: {e}");
    }
    let negative = case(&system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_K")]).replace(r#"axisIndex="0""#, r#"axisIndex="-1""#));
    assert!(err(&negative, "A").contains("axis -1 is past the rank"), "{}", err(&negative, "A"));
    let gone = case(&system("CS", &[&set("S_I", "G_I"), &set("S_X", "G_K")]));
    assert!(err(&gone, "A").starts_with("E011"), "{}", err(&gone, "A"));
    let spaced = case(&system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_K")]).replace(r#"name="axes""#, r#"name="axes" vectorSpaceEnumId="Eng2DEuclideanSpace""#));
    assert!(err(&spaced, "A").contains("names no vectorSpaceEnumId"));
    assert!(system_axes(&case(""), "nothing", None).unwrap_err().code == Some("E011"));
}
