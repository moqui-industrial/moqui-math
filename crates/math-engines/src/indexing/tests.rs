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
    let d = axes(ir, "moqui.math.Tensor", id).unwrap().expect("an indexing system");
    let (r, c) = (members(ir, &d[0]).unwrap().unwrap(), members(ir, &d[1]).unwrap().unwrap());
    (0..2).flat_map(|i| (0..2).map(move |j| (i, j))).map(|(i, j)| (r[i].clone(), c[j].clone())).collect()
}

fn p(a: &str, b: &str) -> (String, String) {
    (a.into(), b.into())
}

fn err(ir: &MathIr, id: &str) -> String {
    let e = axes(ir, "moqui.math.Tensor", id).unwrap_err();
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
    let ii = axes(&x, "moqui.math.Tensor", "II").unwrap().unwrap();
    assert_eq!(ii[0], ii[1]);
    let w = axes(&x, "moqui.math.Tensor", "W").unwrap().unwrap();
    assert_eq!(w[1], Domain::Positional);
    assert_eq!(members(&x, &w[0]).unwrap().unwrap(), ["a", "b"]);
    assert_eq!(members(&x, &w[2]).unwrap().unwrap(), ["c", "d"]);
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
    let d = axes(&x, "moqui.math.Tensor", "X").unwrap().unwrap();
    assert_eq!(
        d,
        [
            Domain::Set { type_id: Some("S_I".into()), group: None },
            Domain::Parameter("n".into()),
            Domain::Tuples("E".into())
        ]
    );
    assert_eq!(members(&x, &d[0]).unwrap(), None, "a set of a definition has no members yet");
}

/// CS02: an array that names no system has positional axes only and needs no system.
#[test]
fn an_array_without_a_system_is_positional() {
    let x = ir(r#"<moqui.math.Tensor tensorId="N" rank="2" shape="[2,2]"/>"#);
    assert_eq!(axes(&x, "moqui.math.Tensor", "N").unwrap(), None);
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

/// The review of 9009df8, P0.1: the order of a group is its `sequenceNum`, and a member without one, with one that
/// is not a whole number, two members at one place, or one name under two ids is `E006` (R014–R015), never a place
/// made up by a default or by the names.
#[test]
fn a_group_whose_order_is_not_one_order_is_refused() {
    let grp = |rows: &str| {
        ir(&format!(
            r#"<moqui.basic.EnumerationType enumTypeId="S"/>
<moqui.basic.Enumeration enumId="S_1" enumTypeId="S" enumCode="a"/>
<moqui.basic.Enumeration enumId="S_2" enumTypeId="S" enumCode="b"/>
<moqui.basic.Enumeration enumId="S_3" enumTypeId="S" enumCode="a"/>
<moqui.basic.Enumeration enumId="G" enumTypeId="EnumGroup" relatedEnumTypeId="S"/>
{rows}"#
        ))
    };
    let dom = Domain::Set { type_id: Some("S".into()), group: Some("G".into()) };
    let member = |e: &str, seq: &str| format!(r#"<moqui.basic.EnumGroupMember enumGroupEnumId="G" enumId="{e}" {seq}/>"#);
    let cases = [
        (member("S_1", r#"sequenceNum="1""#) + &member("S_2", ""), "b has no place"),
        (member("S_1", r#"sequenceNum="1""#) + &member("S_2", r#"sequenceNum="x""#), "b has no place"),
        (member("S_1", r#"sequenceNum="1""#) + &member("S_2", r#"sequenceNum="1""#), "a and b are both at place 1"),
        (member("S_1", r#"sequenceNum="1""#) + &member("S_3", r#"sequenceNum="2""#), "a repeated, as S_1 and S_3"),
    ];
    for (rows, expected) in cases {
        let e = members(&grp(&rows), &dom).unwrap_err();
        assert!(e.code == Some("E006") && e.message.contains(expected), "{expected}: {e}");
    }
    let ok = grp(&(member("S_2", r#"sequenceNum="2""#) + &member("S_1", r#"sequenceNum="1""#)));
    assert_eq!(members(&ok, &dom).unwrap().unwrap(), ["a", "b"]);
}

/// P0.2: a Vector, a Matrix and a Tensor may share an id; the array is named by its entity and id.
#[test]
fn an_array_is_named_by_its_entity_and_its_id() {
    let x = ir(&[
        sets("S_I", "S_K", "G_I", "G_K"),
        system("CS_V", &[&set("S_K", "G_K")]),
        system("CS_T", &[&set("S_I", "G_I"), &set("S_K", "G_K")]),
        r#"<moqui.math.Vector vectorId="A" dimension="2" coordinateSystemId="CS_V"/>"#.into(),
        r#"<moqui.math.Matrix matrixId="A" rows="2" cols="2"/>"#.into(),
        r#"<moqui.math.Tensor tensorId="A" rank="2" shape="[2,2]" coordinateSystemId="CS_T"/>"#.into(),
    ]
    .join("\n"));
    assert_eq!(axes(&x, "moqui.math.Vector", "A").unwrap().unwrap().len(), 1);
    assert_eq!(axes(&x, "moqui.math.Matrix", "A").unwrap(), None);
    assert_eq!(axes(&x, "moqui.math.Tensor", "A").unwrap().unwrap().len(), 2);
}

/// P0.3: a Tensor's rank is read, never defaulted: missing, not a whole number, negative, or not the number of its
/// structural axes or of its shape is `E045`, before anything is sized by it.
#[test]
fn a_rank_that_is_not_read_is_refused() {
    let base = [sets("S_I", "S_K", "G_I", "G_K"), system("CS", &[&set("S_I", "G_I"), &set("S_K", "G_K")])].join("\n");
    let axis = |k: usize| format!(r#"<moqui.math.TensorAxis tensorId="A" axisIndex="{k}" axisSize="2" axisStride="1" axisTypeEnumId="TatDense" purposeEnumId="TapIndexSet"/>"#);
    let cases = [
        (r#"shape="[2,2]""#.to_string(), String::new(), "has no rank"),
        (r#"rank="two" shape="[2,2]""#.into(), String::new(), "has no rank"),
        (r#"rank="-2" shape="[2,2]""#.into(), String::new(), "has no rank"),
        (r#"rank="99999999999" shape="[2,2]""#.into(), String::new(), "has no rank"),
        (r#"rank="2" shape="[2,2,2]""#.into(), String::new(), "its shape has 3 sizes"),
        (r#"rank="2" shape="[2,2]""#.into(), axis(0), "1 TensorAxis"),
    ];
    for (attrs, extra, expected) in cases {
        let x = ir(&format!(r#"{base}
<moqui.math.Tensor tensorId="A" {attrs} coordinateSystemId="CS"/>
{extra}"#));
        let e = err(&x, "A");
        assert!(e.starts_with("E045") && e.contains(expected), "{expected}: {e}");
    }
}

/// CS06: the oriented incidence of G, vertices in the order (v3, v1, v2), edges (e2, e1), e2 from v2 to v3 and e1 from
/// v1 to v2, −1 where an edge leaves and +1 where it enters: B = [[1,0],[0,−1],[−1,1]] (by hand), B·(5, 2) =
/// (5, −2, −3), each column sums to 0. The axes name the graph's vertices and edges by role; the order is the one
/// given here, since no stored order of them exists (CS07).
#[test]
fn the_incidence_of_a_graph_in_a_given_order_is_the_one_by_hand() {
    use crate::graph::{Edge, MatrixKind, Network};
    let edge = |id: &str, from, to| Edge { id: id.into(), from, to, directed: true, weight: 1.0 };
    let g = Network::new(vec!["v3".into(), "v1".into(), "v2".into()], vec![edge("e2", 2, 0), edge("e1", 1, 2)]).unwrap();
    let b = g.matrix(MatrixKind::Incidence).unwrap();
    assert_eq!(b.shape, [3, 2]);
    assert_eq!(b.data, [1.0, 0.0, 0.0, -1.0, -1.0, 1.0]);
    let bf: Vec<f64> = (0..3).map(|i| b.data[2 * i] * 5.0 + b.data[2 * i + 1] * 2.0).collect();
    assert_eq!(bf, [5.0, -2.0, -3.0]);
    assert!((0..2).all(|j| (0..3).map(|i| b.data[2 * i + j]).sum::<f64>() == 0.0));

    let records = |role: &str| format!(r#"axisTypeEnumId="CsatRecords" refEntityName="moqui.math.Graph" refPkPrimaryValue="G" purposeEnumId="{role}""#);
    let x = ir(&[
        system("CS_B", &[&records("CsapGraphVertices"), &records("CsapGraphEdges")]),
        r#"<moqui.math.Matrix matrixId="B" rows="3" cols="2" coordinateSystemId="CS_B"/>"#.into(),
    ]
    .join("\n"));
    let d = axes(&x, "moqui.math.Matrix", "B").unwrap().unwrap();
    assert!(matches!(&d[0], Domain::Records { role: Some(r), .. } if r == "CsapGraphVertices"));
    assert!(matches!(&d[1], Domain::Records { role: Some(r), .. } if r == "CsapGraphEdges"));
    // CS07: no stored order of the vertices: an axis over them is refused before any number is read
    let e = members(&x, &d[0]).unwrap_err();
    assert!(e.code == Some("E045") && e.message.contains("is not stored"), "{e}");
}

/// CS09: a role the server does not read, or records with no role, are refused when the system is read.
#[test]
fn records_of_a_collection_the_server_does_not_read_are_refused() {
    for attrs in [
        r#"axisTypeEnumId="CsatRecords" refEntityName="moqui.math.Graph" refPkPrimaryValue="G" purposeEnumId="CsapMeshCells""#,
        r#"axisTypeEnumId="CsatRecords" refEntityName="mantle.product.Product" refPkPrimaryValue="P" purposeEnumId="CsapGraphVertices""#,
        r#"axisTypeEnumId="CsatRecords" refEntityName="moqui.math.Graph" refPkPrimaryValue="G""#,
    ] {
        let x = ir(&[system("CS", &[attrs]), r#"<moqui.math.Vector vectorId="v" dimension="3" coordinateSystemId="CS"/>"#.into()].join("\n"));
        let e = axes(&x, "moqui.math.Vector", "v").unwrap_err();
        assert!(e.code == Some("E045") && e.message.contains("no collection the server reads"), "{e}");
    }
}

/// CS11, the counterexample: a trajectory P ∈ ℝ^{T×3} sampled in time and written in a rotated Cartesian frame. The
/// array has one `coordinateSystemId`: naming the frame leaves the time axis with no set; naming an indexing system
/// leaves the frame unreachable, since no axis kind names a frame and an indexing system names no space (two frames of
/// one space are not the same frame anyway). Blocked until the delta of Audit.md is decided.
#[test]
fn a_trajectory_in_a_frame_has_no_place_for_both_its_time_and_its_frame() {
    let frame = r#"<moqui.math.CoordinateSystem coordinateSystemId="Robot" coordinateSystemTypeEnumId="CstCartesian" vectorSpaceEnumId="Eng3DEuclideanSpace" name="rotated" parentSystemId="World"/>
<moqui.math.CoordinateSystem coordinateSystemId="World" coordinateSystemTypeEnumId="CstCartesian" vectorSpaceEnumId="Eng3DEuclideanSpace" name="world"/>"#;
    let t = r#"<moqui.basic.EnumerationType enumTypeId="T"/>
<moqui.basic.Enumeration enumId="T_0" enumTypeId="T" enumCode="t0"/>
<moqui.basic.Enumeration enumId="GT" enumTypeId="EnumGroup" relatedEnumTypeId="T"/>
<moqui.basic.EnumGroupMember enumGroupEnumId="GT" enumId="T_0" sequenceNum="1"/>"#;
    let in_frame = ir(&format!(r#"{frame}{t}
<moqui.math.Tensor tensorId="P" rank="2" shape="[1,3]" coordinateSystemId="Robot"/>"#));
    assert_eq!(axes(&in_frame, "moqui.math.Tensor", "P").unwrap(), None, "the frame gives no time axis");
    let indexed = ir(&format!(
        "{frame}{t}\n{}\n<moqui.math.Tensor tensorId=\"P\" rank=\"2\" shape=\"[1,3]\" coordinateSystemId=\"CS\"/>",
        system("CS", &[&set("T", "GT"), r#"axisTypeEnumId="CsatPositional""#])
    ));
    let d = axes(&indexed, "moqui.math.Tensor", "P").unwrap().unwrap();
    assert_eq!(d[1], Domain::Positional, "the three coordinates are positions, the frame Robot is not reached");
}
