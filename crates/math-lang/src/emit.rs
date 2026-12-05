//! Deterministic `entity-facade-xml` (`type="seed"`) emission + SourceMap.

use crate::diag::{Diagnostic, Span};
use crate::ids::{IdRegistry, fit_moqui_id};
use crate::lower::IrFile;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceMap {
    /// Emitted record ID -> `file:line:col`
    pub entries: BTreeMap<String, String>,
}

impl SourceMap {
    pub fn insert(&mut self, id: String, file: &str, span: Span) {
        self.entries.insert(id, format!("{file}:{}:{}", span.line, span.col));
    }
}

/// Writes the records; every `*Id` value is shortened as ADR 0008 says (the full id is kept until
/// here, so the children of a shortened record stay distinct). Two different full ids that shorten to
/// the same id are the error `M015`.
pub fn emit_xml(ir: &IrFile, file: &str) -> Result<(String, SourceMap), Vec<Diagnostic>> {
    let mut xml = String::with_capacity(ir.records.len() * 128);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<entity-facade-xml type=\"seed\">\n");

    let mut source_map = SourceMap::default();
    let mut registries: std::collections::HashMap<&str, IdRegistry> = Default::default();
    let mut diags = Vec::new();
    for rec in &ir.records {
        if !rec.id.contains('#')
            && let Err(d) = registries
                .entry(rec.entity.as_str())
                .or_default()
                .register(&rec.id, file, rec.span)
        {
            diags.push(d);
        }
        source_map.insert(fit_moqui_id(&rec.id), file, rec.span);
        xml.push_str("    <");
        xml.push_str(&rec.entity);
        for (k, v) in &rec.attrs {
            xml.push(' ');
            xml.push_str(k);
            xml.push_str("=\"");
            if k.ends_with("Id") {
                push_escaped(&mut xml, &fit_moqui_id(v));
            } else {
                push_escaped(&mut xml, v);
            }
            xml.push('"');
        }
        xml.push_str("/>\n");
    }

    xml.push_str("</entity-facade-xml>\n");
    if diags.is_empty() {
        Ok((xml, source_map))
    } else {
        Err(diags)
    }
}

fn push_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
}
