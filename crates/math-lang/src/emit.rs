//! Deterministic `entity-facade-xml` (`type="seed"`) emission + SourceMap.

use crate::diag::Span;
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
        self.entries
            .insert(id, format!("{file}:{}:{}", span.line, span.col));
    }
}

pub fn emit_xml(ir: &IrFile, file: &str) -> (String, SourceMap) {
    let mut xml = String::with_capacity(ir.records.len() * 128);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<entity-facade-xml type=\"seed\">\n");

    let mut source_map = SourceMap::default();
    for rec in &ir.records {
        source_map.insert(rec.id.clone(), file, rec.span);
        xml.push_str("    <");
        xml.push_str(&rec.entity);
        for (k, v) in &rec.attrs {
            xml.push(' ');
            xml.push_str(k);
            xml.push_str("=\"");
            push_escaped(&mut xml, v);
            xml.push('"');
        }
        xml.push_str("/>\n");
    }

    xml.push_str("</entity-facade-xml>\n");
    (xml, source_map)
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
