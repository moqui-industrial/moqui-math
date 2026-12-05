//! Lowering `.math` AST to deterministic Moqui entity records (`IrFile`).
//!
//! All 1-based to 0-based index conversions happen exclusively in `lower::index_base`.

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::ids::{IdRegistry, transliterate_ascii};
use crate::vocab::Vocabulary;
use std::collections::BTreeMap;

/// Single point of 1-based -> 0-based index conversion (D12).
pub mod index_base {
    /// Converts a 1-based index from `.math` surface syntax into a 0-based Moqui index.
    #[inline]
    pub const fn one_to_zero(one_based: i64) -> i64 {
        one_based - 1
    }
}

#[derive(Debug, Clone)]
pub struct IrRecord {
    pub entity: String,
    pub attrs: BTreeMap<String, String>,
    pub id: String,
    pub span: Span,
}

#[derive(Debug, Default)]
pub struct IrFile {
    pub records: Vec<IrRecord>,
    pub defs: Vec<String>,
    pub models: Vec<String>,
}

pub fn lower_file(
    ast: &FileAst,
    file: &str,
    vocab: &dyn Vocabulary,
) -> Result<IrFile, Vec<Diagnostic>> {
    let mut ir = IrFile::default();
    let mut ids = IdRegistry::default();
    let mut diags = Vec::new();

    for item in &ast.items {
        match item {
            TopItem::Definition(def) => {
                lower_definition(def, file, vocab, &mut ids, &mut ir, &mut diags);
            }
            TopItem::Model(m) => {
                lower_model(m, file, &mut ids, &mut ir, &mut diags);
            }
            TopItem::Graph(g) => {
                lower_graph(g, file, &mut ids, &mut ir, &mut diags);
            }
            TopItem::Category(c) => {
                lower_category(c, file, &mut ids, &mut ir, &mut diags);
            }
        }
    }

    if diags.is_empty() {
        Ok(ir)
    } else {
        Err(diags)
    }
}

fn lower_definition(
    def: &DefinitionAst,
    file: &str,
    vocab: &dyn Vocabulary,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    let def_id = match ids.register(&def.name, file, def.span) {
        Ok(id) => id,
        Err(d) => {
            diags.push(d);
            return;
        }
    };
    ir.defs.push(def_id.clone());

    let mut attrs = BTreeMap::new();
    attrs.insert("mathModelDefId".into(), def_id.clone());
    if let Some(label) = &def.label {
        attrs.insert("modelName".into(), label.clone());
    }
    let mt_enum = if vocab.enum_exists("MathModelType", &def.model_type) {
        def.model_type.clone()
    } else {
        format!("Mmt{}", def.model_type)
    };
    let uc_enum = if vocab.enum_exists("UsageContext", &def.usage_context) {
        def.usage_context.clone()
    } else {
        format!("Uc{}", def.usage_context)
    };
    attrs.insert("modelTypeEnumId".into(), mt_enum);
    attrs.insert("usageContextEnumId".into(), uc_enum);

    ir.records.push(IrRecord {
        entity: "moqui.math.MathModelDef".into(),
        attrs,
        id: def_id.clone(),
        span: def.span,
    });

    for body_item in &def.body {
        match body_item {
            DefBodyItem::Section { stmts, .. } => {
                for st in stmts {
                    lower_stmt(&def_id, st, file, vocab, ids, ir, diags);
                }
            }
            DefBodyItem::Stmt(st) => {
                lower_stmt(&def_id, st, file, vocab, ids, ir, diags);
            }
        }
    }
}

fn lower_stmt(
    def_id: &str,
    stmt: &StmtAst,
    file: &str,
    vocab: &dyn Vocabulary,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    match stmt {
        StmtAst::Let { decls, .. } => {
            for d in decls {
                match d {
                    DeclAst::Domain { names, domain, .. } => {
                        for n in names {
                            lower_symbol_decl(def_id, n, domain, file, ids, ir, diags);
                        }
                    }
                    DeclAst::Value { name, expr, span } => {
                        if let ExprAst::MatrixLit { rows, .. } = expr {
                            let mat_id = register_sym_id(def_id, name, file, *span, ids, diags);
                            let r = rows.len();
                            let c = rows.first().map(|row| row.len()).unwrap_or(0);
                            let mut attrs = BTreeMap::new();
                            attrs.insert("matrixId".into(), mat_id.clone());
                            attrs.insert("symbol".into(), name.clone());
                            attrs.insert("rows".into(), r.to_string());
                            attrs.insert("cols".into(), c.to_string());
                            attrs.insert("domainSpaceEnumId".into(), "DimX".into());
                            attrs.insert("codomainSpaceEnumId".into(), "DimY".into());
                            attrs.insert("purposeEnumId".into(), "MpOriginal".into());
                            ir.records.push(IrRecord {
                                entity: "moqui.math.Matrix".into(),
                                attrs,
                                id: mat_id.clone(),
                                span: *span,
                            });
                            for (ri, row) in rows.iter().enumerate() {
                                for (ci, cell) in row.iter().enumerate() {
                                    if let ExprAst::Number { value, .. } = cell {
                                        let cid = register_sym_id(
                                            &mat_id,
                                            &format!("{ri}_{ci}"),
                                            file,
                                            *span,
                                            ids,
                                            diags,
                                        );
                                        let mut cattrs = BTreeMap::new();
                                        cattrs.insert("matrixComponentId".into(), cid.clone());
                                        cattrs.insert("matrixId".into(), mat_id.clone());
                                        cattrs.insert("rowIndex".into(), ri.to_string());
                                        cattrs.insert("colIndex".into(), ci.to_string());
                                        cattrs.insert(
                                            "componentTypeEnumId".into(),
                                            "MctCanonical".into(),
                                        );
                                        cattrs.insert("realValue".into(), value.to_string());
                                        ir.records.push(IrRecord {
                                            entity: "moqui.math.MatrixComponent".into(),
                                            attrs: cattrs,
                                            id: cid,
                                            span: *span,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        StmtAst::Define {
            lhs,
            expr,
            label,
            span,
        } => {
            let sym = match lhs {
                DefineLhs::Single(s) => s.clone(),
                DefineLhs::Function { name, .. } => name.clone(),
                DefineLhs::Multi(v) => v.first().cloned().unwrap_or_else(|| "multi".into()),
                DefineLhs::Tucker { core, .. } => core.clone(),
            };
            let tf_id = register_sym_id(def_id, &format!("{sym}_tf"), file, *span, ids, diags);
            // Canonical pattern recognition: x W + b -> TtAffine
            let tt_id = if is_affine_pattern(expr) {
                "TtAffine".to_string()
            } else {
                infer_transformation_type(expr, vocab)
            };
            let mut attrs = BTreeMap::new();
            attrs.insert("transformationId".into(), tf_id.clone());
            attrs.insert("symbol".into(), sym);
            attrs.insert("transformationTypeEnumId".into(), tt_id);
            if let Some(lbl) = label {
                attrs.insert("name".into(), lbl.clone());
            }
            ir.records.push(IrRecord {
                entity: "moqui.math.Transformation".into(),
                attrs,
                id: tf_id,
                span: *span,
            });
        }
        StmtAst::Objective {
            maximize,
            span,
            ..
        } => {
            let tf_id = register_sym_id(def_id, "objective", file, *span, ids, diags);
            let mut attrs = BTreeMap::new();
            attrs.insert("transformationId".into(), tf_id.clone());
            attrs.insert(
                "transformationTypeEnumId".into(),
                if *maximize {
                    "TtMaximize"
                } else {
                    "TtMinimize"
                }
                .into(),
            );
            ir.records.push(IrRecord {
                entity: "moqui.math.Transformation".into(),
                attrs,
                id: tf_id,
                span: *span,
            });
        }
        StmtAst::Constraints { items, .. } => {
            for (idx, c) in items.iter().enumerate() {
                let sym = c
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("c_{}", idx + 1));
                let tf_id = register_sym_id(def_id, &sym, file, c.span, ids, diags);
                let mut attrs = BTreeMap::new();
                attrs.insert("transformationId".into(), tf_id.clone());
                attrs.insert("symbol".into(), sym);
                attrs.insert("transformationTypeEnumId".into(), "TtLessEqual".into());
                attrs.insert("purposeEnumId".into(), "TpConstraint".into());
                ir.records.push(IrRecord {
                    entity: "moqui.math.Transformation".into(),
                    attrs,
                    id: tf_id,
                    span: c.span,
                });
            }
        }
        _ => {}
    }
}

fn lower_symbol_decl(
    def_id: &str,
    name: &str,
    domain: &DomainAst,
    file: &str,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    let id = register_sym_id(def_id, name, file, domain.span, ids, diags);
    if domain.shape.len() == 2 {
        let mut attrs = BTreeMap::new();
        attrs.insert("matrixId".into(), id.clone());
        attrs.insert("symbol".into(), name.to_string());
        attrs.insert(
            "rows".into(),
            domain.shape[0].parse::<usize>().unwrap_or(1).to_string(),
        );
        attrs.insert(
            "cols".into(),
            domain.shape[1].parse::<usize>().unwrap_or(1).to_string(),
        );
        attrs.insert("domainSpaceEnumId".into(), "DimX".into());
        attrs.insert("codomainSpaceEnumId".into(), "DimY".into());
        attrs.insert("purposeEnumId".into(), "MpOriginal".into());
        ir.records.push(IrRecord {
            entity: "moqui.math.Matrix".into(),
            attrs,
            id,
            span: domain.span,
        });
    } else if domain.shape.len() == 1 {
        let mut attrs = BTreeMap::new();
        attrs.insert("vectorId".into(), id.clone());
        attrs.insert("symbol".into(), name.to_string());
        attrs.insert(
            "dimensions".into(),
            domain.shape[0].parse::<usize>().unwrap_or(1).to_string(),
        );
        ir.records.push(IrRecord {
            entity: "moqui.math.Vector".into(),
            attrs,
            id,
            span: domain.span,
        });
    }
}

fn lower_model(
    m: &ModelAst,
    file: &str,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    let model_id = match ids.register(&m.name, file, m.span) {
        Ok(id) => id,
        Err(d) => {
            diags.push(d);
            return;
        }
    };
    ir.models.push(model_id.clone());
    let mut attrs = BTreeMap::new();
    attrs.insert("mathModelId".into(), model_id.clone());
    attrs.insert("mathModelDefId".into(), m.target.clone());
    if let Some(sm) = &m.solving_method {
        attrs.insert("solvingMethodEnumId".into(), format!("Mmsm{sm}"));
    }
    attrs.insert("statusId".into(), "MmStatusDraft".into());
    attrs.insert("sourceEnumId".into(), "MmsManual".into());
    ir.records.push(IrRecord {
        entity: "moqui.math.MathModel".into(),
        attrs,
        id: model_id,
        span: m.span,
    });
}

fn lower_graph(
    g: &GraphAst,
    file: &str,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    let gid = match ids.register(&g.name, file, g.span) {
        Ok(id) => id,
        Err(d) => {
            diags.push(d);
            return;
        }
    };
    let mut attrs = BTreeMap::new();
    attrs.insert("graphId".into(), gid.clone());
    attrs.insert("graphName".into(), g.label.clone().unwrap_or_else(|| g.name.clone()));
    ir.records.push(IrRecord {
        entity: "moqui.math.Graph".into(),
        attrs,
        id: gid.clone(),
        span: g.span,
    });
    for (v, lbl, sp) in &g.vertices {
        let vid = register_sym_id(&gid, v, file, *sp, ids, diags);
        let mut va = BTreeMap::new();
        va.insert("graphVertexId".into(), vid.clone());
        va.insert("graphId".into(), gid.clone());
        va.insert("label".into(), lbl.clone().unwrap_or_else(|| v.clone()));
        ir.records.push(IrRecord {
            entity: "moqui.math.GraphVertex".into(),
            attrs: va,
            id: vid,
            span: *sp,
        });
    }
}

fn lower_category(
    c: &CategoryAst,
    file: &str,
    ids: &mut IdRegistry,
    ir: &mut IrFile,
    diags: &mut Vec<Diagnostic>,
) {
    let cid = match ids.register(&c.name, file, c.span) {
        Ok(id) => id,
        Err(d) => {
            diags.push(d);
            return;
        }
    };
    let mut attrs = BTreeMap::new();
    attrs.insert("categoryId".into(), cid.clone());
    attrs.insert("categoryName".into(), c.label.clone().unwrap_or_else(|| c.name.clone()));
    ir.records.push(IrRecord {
        entity: "moqui.math.ct.Category".into(),
        attrs,
        id: cid,
        span: c.span,
    });
}

fn register_sym_id(
    prefix: &str,
    sym: &str,
    file: &str,
    span: Span,
    ids: &mut IdRegistry,
    diags: &mut Vec<Diagnostic>,
) -> String {
    let full = format!("{prefix}_{}", transliterate_ascii(sym));
    match ids.register(&full, file, span) {
        Ok(id) => id,
        Err(d) => {
            diags.push(d);
            full
        }
    }
}

/// Recognizes `x W + b` as `TtAffine` (T3.4).
pub fn is_affine_pattern(expr: &ExprAst) -> bool {
    matches!(
        expr,
        ExprAst::Binary {
            op: BinOp::Add,
            left,
            ..
        } if matches!(left.as_ref(), ExprAst::Binary { op: BinOp::Mul, .. })
    )
}

fn infer_transformation_type(expr: &ExprAst, vocab: &dyn Vocabulary) -> String {
    match expr {
        ExprAst::Binary {
            op: BinOp::Mul, ..
        } => "TtMatrixProduct".into(),
        ExprAst::Binary {
            op: BinOp::Add, ..
        } => "TtTensorAdd".into(),
        ExprAst::Binary {
            op: BinOp::Sub, ..
        } => "TtTensorSub".into(),
        ExprAst::Binary {
            op: BinOp::Conv, ..
        } => "TtFilter2D".into(),
        ExprAst::Call { callee, .. } => vocab
            .transformation(callee)
            .map(|t| t.enum_id.clone())
            .unwrap_or_else(|| "TtMeta".into()),
        ExprAst::Norm { .. } => "TtNorm".into(),
        _ => "TtMeta".into(),
    }
}
