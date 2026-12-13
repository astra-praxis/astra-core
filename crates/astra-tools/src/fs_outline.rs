//! Structural outline for `read_file`'s outline mode (Tree-sitter based).
//!
//! Layered per review: this module is the code-structure extraction layer
//! only — it parses the bytes it is handed and never touches the
//! filesystem, permission or baseline cache; those stay in the existing
//! read_file chain. Parsing happens on demand (no index, no background
//! scan); grammars ship in-process for a frozen set of languages (see
//! `LANGS`). Remote grammar download / user-defined rules / WASM are
//! explicitly out of scope (backlog).
//!
//! Registry-driven: language differences live entirely in `LangSpec`
//! tables. Adding a language = one grammar dependency + one `LangSpec`
//! entry + real-code tests; the generic extraction flow (`walk`) never
//! changes per language.
//!
//! Output contract: signatures + 1-based inclusive line ranges only
//! (L5-L7 covers lines 5..=7) — never function bodies. Trees with syntax
//! errors still yield a usable partial tree (Tree-sitter error recovery);
//! the header flags `partial=true` so the model knows ranges near the
//! error may be off. Unsupported extensions return an error — never a
//! fabricated outline.

use tree_sitter::Node;
use tree_sitter_language::LanguageFn;

/// Cap on outlined symbols (low-token index, not a dump).
const MAX_SYMBOLS: usize = 300;
/// Cap on one signature line's length.
const MAX_TEXT_CHARS: usize = 96;

/// Parents that wrap the real declaration (python decorators, C++
/// templates): the symbol's start line is widened to the wrapper's so the
/// range includes the decorator / template line.
const WRAPPER_PARENTS: &[&str] = &["decorated_definition", "template_declaration"];

/// Static per-language configuration. The extraction flow is identical
/// for every language; only these tables differ. Lists may share kinds
/// across grammars — a kind that never occurs in some grammar is simply
/// never matched there.
struct LangSpec {
    label: &'static str,
    lang: LanguageFn,
    /// File extensions mapped to this grammar.
    exts: &'static [&'static str],
    /// Node kinds recorded with their full line range (classes, fns,
    /// methods, structs, enums, type aliases…).
    symbols: &'static [&'static str],
    /// Node kinds recorded only when they contain a function value
    /// (class fields with arrow/function bodies; plain fields stay out).
    conditional: &'static [&'static str],
    /// Node kinds recorded as single lines (imports, package, #include).
    one_liners: &'static [&'static str],
    /// Node kinds whose named children are all walked at the same depth
    /// (go's grouped type/var/const declarations).
    groups: &'static [&'static str],
    /// Node kinds walked through without recording (roots, statements,
    /// comments, decorator/template wrappers).
    neutral: &'static [&'static str],
    /// (parent kind, body child kind) pairs descended into at depth+1
    /// (class bodies, interface bodies, impl/mod/namespace lists).
    bodies: &'static [(&'static str, &'static str)],
    /// Markdown-style self-nesting containers (section → section): the
    /// kind is recorded and its children walked at depth+1 directly,
    /// with no wrapper body node.
    self_nesting: &'static [&'static str],
}

// ===== JavaScript / TypeScript / TSX (kind lists shared; TS-only kinds
// never occur in the JS grammar, so sharing is safe) =====

const JS_TS_SYMBOLS: &[&str] = &[
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "enum_declaration",
    "type_alias_declaration",
    "function_declaration",
    "generator_function_declaration",
    "lexical_declaration",
    "variable_declaration",
    "method_definition",
    "method_signature",
];
const JS_TS_CONDITIONAL: &[&str] = &["public_field_definition", "field_definition"];
const JS_TS_ONE_LINERS: &[&str] = &["import_statement"];
const JS_TS_NEUTRAL: &[&str] = &["program", "expression_statement", "comment"];
const JS_TS_BODIES: &[(&str, &str)] = &[
    ("class_declaration", "class_body"),
    ("abstract_class_declaration", "class_body"),
    ("interface_declaration", "interface_body"),
];

// ===== Rust =====

const RUST_SYMBOLS: &[&str] = &[
    "function_item",
    "struct_item",
    "enum_item",
    "union_item",
    "trait_item",
    "impl_item",
    "mod_item",
];
const RUST_ONE_LINERS: &[&str] = &["use_statement"];
const RUST_NEUTRAL: &[&str] = &["source_file", "expression_statement", "comment"];
const RUST_BODIES: &[(&str, &str)] = &[
    ("impl_item", "declaration_list"),
    ("trait_item", "declaration_list"),
    ("mod_item", "declaration_list"),
];

// ===== Python =====

const PYTHON_SYMBOLS: &[&str] = &["function_definition", "class_definition"];
const PYTHON_ONE_LINERS: &[&str] = &["import_statement", "import_from_statement"];
const PYTHON_NEUTRAL: &[&str] = &[
    "module",
    "expression_statement",
    "comment",
    "decorated_definition",
];
const PYTHON_BODIES: &[(&str, &str)] = &[("class_definition", "block")];

// ===== Go =====

const GO_SYMBOLS: &[&str] = &[
    "function_declaration",
    "method_declaration",
    "type_spec",
    "var_spec",
    "const_spec",
];
const GO_ONE_LINERS: &[&str] = &["import_declaration", "package_clause"];
const GO_GROUPS: &[&str] = &["type_declaration", "var_declaration", "const_declaration"];
const GO_NEUTRAL: &[&str] = &["source_file", "comment"];

// ===== Java =====

const JAVA_SYMBOLS: &[&str] = &[
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "method_declaration",
    "constructor_declaration",
];
const JAVA_CONDITIONAL: &[&str] = &["field_declaration"];
const JAVA_ONE_LINERS: &[&str] = &["import_declaration", "package_declaration"];
const JAVA_NEUTRAL: &[&str] = &["program", "line_comment", "block_comment"];
const JAVA_BODIES: &[(&str, &str)] = &[
    ("class_declaration", "class_body"),
    ("interface_declaration", "interface_body"),
    ("record_declaration", "class_body"),
];

// ===== C =====

const C_SYMBOLS: &[&str] = &[
    "function_definition",
    "type_definition",
    "struct_specifier",
    "enum_specifier",
    "union_specifier",
];
const C_ONE_LINERS: &[&str] = &["preproc_include"];
const C_NEUTRAL: &[&str] = &["translation_unit", "comment"];

// ===== C++ =====

const CPP_SYMBOLS: &[&str] = &[
    "function_definition",
    "type_definition",
    "class_specifier",
    "struct_specifier",
    "enum_specifier",
    "union_specifier",
    "alias_declaration",
    "namespace_definition",
];
const CPP_CONDITIONAL: &[&str] = &["field_declaration"];
const CPP_ONE_LINERS: &[&str] = &["preproc_include", "using_declaration"];
const CPP_NEUTRAL: &[&str] = &["translation_unit", "comment", "template_declaration"];
const CPP_BODIES: &[(&str, &str)] = &[
    ("class_specifier", "field_declaration_list"),
    ("struct_specifier", "field_declaration_list"),
    ("namespace_definition", "declaration_list"),
];

// ===== C# =====
// Class members are wrapped in a supertype `declaration` node (at every
// level, incl. top-level namespaces); it is walked through neutrally.

const CS_SYMBOLS: &[&str] = &[
    "class_declaration",
    "interface_declaration",
    "struct_declaration",
    "record_declaration",
    "enum_declaration",
    "namespace_declaration",
    "file_scoped_namespace_declaration",
    "method_declaration",
    "constructor_declaration",
    "delegate_declaration",
];
const CS_ONE_LINERS: &[&str] = &["using_directive"];
const CS_NEUTRAL: &[&str] = &["compilation_unit", "declaration", "comment"];
const CS_BODIES: &[(&str, &str)] = &[
    ("class_declaration", "declaration_list"),
    ("interface_declaration", "declaration_list"),
    ("struct_declaration", "declaration_list"),
    ("record_declaration", "declaration_list"),
    ("namespace_declaration", "declaration_list"),
];

// ===== Markdown (block grammar) =====
// Sections nest directly inside sections (no wrapper body node), so the
// engine's self_nesting support is used. Heading text is the signature.

const MD_SYMBOLS: &[&str] = &["section"];
const MD_NEUTRAL: &[&str] = &["document"];
const MD_SELF_NESTING: &[&str] = &["section"];

/// The frozen built-in language set. Order is irrelevant; extension
/// lookup is by `exts`.
const LANGS: &[LangSpec] = &[
    LangSpec {
        label: "javascript",
        lang: tree_sitter_javascript::LANGUAGE,
        exts: &["js", "jsx", "mjs", "cjs"],
        symbols: JS_TS_SYMBOLS,
        conditional: JS_TS_CONDITIONAL,
        one_liners: JS_TS_ONE_LINERS,
        groups: &[],
        neutral: JS_TS_NEUTRAL,
        bodies: JS_TS_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "typescript",
        lang: tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
        exts: &["ts", "mts", "cts"],
        symbols: JS_TS_SYMBOLS,
        conditional: JS_TS_CONDITIONAL,
        one_liners: JS_TS_ONE_LINERS,
        groups: &[],
        neutral: JS_TS_NEUTRAL,
        bodies: JS_TS_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "tsx",
        lang: tree_sitter_typescript::LANGUAGE_TSX,
        exts: &["tsx"],
        symbols: JS_TS_SYMBOLS,
        conditional: JS_TS_CONDITIONAL,
        one_liners: JS_TS_ONE_LINERS,
        groups: &[],
        neutral: JS_TS_NEUTRAL,
        bodies: JS_TS_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "rust",
        lang: tree_sitter_rust::LANGUAGE,
        exts: &["rs"],
        symbols: RUST_SYMBOLS,
        conditional: &[],
        one_liners: RUST_ONE_LINERS,
        groups: &[],
        neutral: RUST_NEUTRAL,
        bodies: RUST_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "python",
        lang: tree_sitter_python::LANGUAGE,
        exts: &["py", "pyi"],
        symbols: PYTHON_SYMBOLS,
        conditional: &[],
        one_liners: PYTHON_ONE_LINERS,
        groups: &[],
        neutral: PYTHON_NEUTRAL,
        bodies: PYTHON_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "go",
        lang: tree_sitter_go::LANGUAGE,
        exts: &["go"],
        symbols: GO_SYMBOLS,
        conditional: &[],
        one_liners: GO_ONE_LINERS,
        groups: GO_GROUPS,
        neutral: GO_NEUTRAL,
        bodies: &[],
        self_nesting: &[],
    },
    LangSpec {
        label: "java",
        lang: tree_sitter_java::LANGUAGE,
        exts: &["java"],
        symbols: JAVA_SYMBOLS,
        conditional: JAVA_CONDITIONAL,
        one_liners: JAVA_ONE_LINERS,
        groups: &[],
        neutral: JAVA_NEUTRAL,
        bodies: JAVA_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "c",
        lang: tree_sitter_c::LANGUAGE,
        exts: &["c", "h"],
        symbols: C_SYMBOLS,
        conditional: &[],
        one_liners: C_ONE_LINERS,
        groups: &[],
        neutral: C_NEUTRAL,
        bodies: &[],
        self_nesting: &[],
    },
    LangSpec {
        label: "cpp",
        lang: tree_sitter_cpp::LANGUAGE,
        exts: &["cpp", "cc", "cxx", "hpp", "hh", "hxx"],
        symbols: CPP_SYMBOLS,
        conditional: CPP_CONDITIONAL,
        one_liners: CPP_ONE_LINERS,
        groups: &[],
        neutral: CPP_NEUTRAL,
        bodies: CPP_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "csharp",
        lang: tree_sitter_c_sharp::LANGUAGE,
        exts: &["cs"],
        symbols: CS_SYMBOLS,
        conditional: &[],
        one_liners: CS_ONE_LINERS,
        groups: &[],
        neutral: CS_NEUTRAL,
        bodies: CS_BODIES,
        self_nesting: &[],
    },
    LangSpec {
        label: "markdown",
        lang: tree_sitter_md::LANGUAGE,
        exts: &["md", "markdown"],
        symbols: MD_SYMBOLS,
        conditional: &[],
        one_liners: &[],
        groups: &[],
        neutral: MD_NEUTRAL,
        bodies: &[],
        self_nesting: MD_SELF_NESTING,
    },
];

/// One outlined symbol: indentation depth, 1-based inclusive line range
/// (range suppressed when start == end) and the signature line.
struct Symbol {
    depth: usize,
    start: usize,
    end: usize,
    text: String,
}

/// Render the outline for `content` (the file is named for the header and
/// language detection only). `Err` carries a model-actionable message.
pub(crate) fn render(path: &str, content: &str) -> Result<String, String> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let Some(spec) = LANGS.iter().find(|s| s.exts.contains(&ext.as_str())) else {
        return Err(format!(
            "outline mode does not support .{ext} files (supported: \
             js/jsx/mjs/cjs/ts/mts/cts/tsx/rs/py/pyi/go/java/c/h/cpp/cc/cxx/hpp/hh/hxx/cs/md/markdown); \
             read without mode to fetch the content"
        ));
    };

    let mut parser = tree_sitter::Parser::new();
    let language: tree_sitter::Language = spec.lang.into();
    parser
        .set_language(&language)
        .map_err(|e| format!("outline parser unavailable for {}: {e}", spec.label))?;
    let Some(tree) = parser.parse(content, None) else {
        return Err(format!(
            "outline parsing produced no tree for {}",
            spec.label
        ));
    };

    let bytes = content.as_bytes();
    let total_lines = content.lines().count();
    let mut symbols = Vec::new();
    let root = tree.root_node();
    let partial = root.has_error();
    walk(root, spec, bytes, 0, &mut symbols);

    let mut out = format!(
        "outline: {} ({}, {total_lines} lines, {} symbols{}\n",
        std::path::Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        spec.label,
        symbols.len(),
        if partial {
            ", partial=true: syntax errors present, ranges near them may be off"
        } else {
            ""
        },
    );
    if symbols.is_empty() {
        out.push_str("  (no recognizable top-level symbols)");
        return Ok(out);
    }
    for s in symbols.iter().take(MAX_SYMBOLS) {
        let pad = MAX_SYMBOLS.to_string().len().max(3);
        out.push_str(&format!(
            "L{:width$} {}{}\n",
            s.start,
            "  ".repeat(s.depth),
            s.text,
            width = pad
        ));
        if s.end > s.start {
            out.push_str(&format!("    └ L{}-L{}\n", s.start, s.end));
        }
    }
    if symbols.len() > MAX_SYMBOLS {
        out.push_str(&format!("  (outline truncated at {MAX_SYMBOLS} symbols)\n"));
    }
    Ok(out)
}

/// Generic extraction flow — identical for every language; all language
/// differences live in the `LangSpec` tables. Recursion is deliberately
/// narrow: only registered body containers (class bodies, impl/mod
/// declaration lists…) are descended into; function bodies are never
/// scanned, keeping the index shallow and predictable.
fn walk(node: Node, spec: &LangSpec, src: &[u8], depth: usize, out: &mut Vec<Symbol>) {
    let kind = node.kind();

    // JS/TS: `export [default] <declaration>` — record one merged entry
    // using the export line (keeps the `export`/`export default`
    // keywords), then descend into the declaration's body for members.
    // This kind never occurs in non-JS grammars.
    if kind == "export_statement" {
        let declared = [
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "enum_declaration",
            "type_alias_declaration",
            "function_declaration",
            "generator_function_declaration",
            "lexical_declaration",
            "variable_declaration",
        ]
        .iter()
        .find_map(|k| named_child_of_kind(node, k));
        match declared {
            Some(inner) => {
                out.push(Symbol {
                    depth,
                    start: inner.start_position().row + 1,
                    end: inner.end_position().row + 1,
                    text: signature(node, src),
                });
                descend_bodies(inner, spec, src, depth, out);
            }
            None => push_one_liner(node, src, depth, out),
        }
        return;
    }

    if spec.one_liners.contains(&kind) {
        push_one_liner(node, src, depth, out);
        return;
    }
    if spec.groups.contains(&kind) {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            walk(child, spec, src, depth, out);
        }
        return;
    }
    if spec.symbols.contains(&kind) || (spec.conditional.contains(&kind) && contains_function(node))
    {
        push_body_symbol(node, src, depth, out);
        descend_bodies(node, spec, src, depth, out);
        // Markdown-style self-nesting containers: children walked at
        // depth+1 directly (section → section, no wrapper body node).
        if spec.self_nesting.contains(&kind) {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                walk(child, spec, src, depth + 1, out);
            }
        }
        return;
    }
    if spec.neutral.contains(&kind) {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            walk(child, spec, src, depth, out);
        }
    }
}

/// Descend into the registered body containers of `node` (if any),
/// walking their children at depth+1.
fn descend_bodies(node: Node, spec: &LangSpec, src: &[u8], depth: usize, out: &mut Vec<Symbol>) {
    for (parent_kind, body_kind) in spec.bodies {
        if *parent_kind != node.kind() {
            continue;
        }
        if let Some(body) = named_child_of_kind(node, body_kind) {
            let mut cursor = body.walk();
            for child in body.children(&mut cursor) {
                walk(child, spec, src, depth + 1, out);
            }
        }
    }
}

fn named_child_of_kind<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    let found = node.children(&mut cursor).find(|c| c.kind() == kind);
    found
}

fn contains_function(node: Node) -> bool {
    let mut cursor = node.walk();
    // 3 levels is enough: declarator → arrow/function.
    let found = node.children(&mut cursor).any(|c| {
        matches!(
            c.kind(),
            "arrow_function" | "function" | "function_expression" | "generator_function"
        ) || contains_function_shallow(c)
    });
    found
}

fn contains_function_shallow(node: Node) -> bool {
    let mut cursor = node.walk();
    let found = node.children(&mut cursor).any(|c| {
        matches!(
            c.kind(),
            "arrow_function" | "function" | "function_expression" | "generator_function"
        )
    });
    found
}

/// Record a symbol whose meaningful range is the whole node (classes,
/// functions, impls…): signature = first meaningful line of its text.
/// Wrapped declarations (python decorated functions, C++ templates) get
/// their start widened to the wrapper's first line.
fn push_body_symbol(node: Node, src: &[u8], depth: usize, out: &mut Vec<Symbol>) {
    let mut start = node.start_position().row + 1;
    if let Some(parent) = node.parent() {
        if WRAPPER_PARENTS.contains(&parent.kind()) {
            start = parent.start_position().row + 1;
        }
    }
    // A node ending at column 0 terminates at the *end of the previous
    // line* (e.g. markdown sections ending at the next heading); the
    // usual +1 would overshoot into the next line.
    let end_pos = node.end_position();
    let end = if end_pos.column == 0 {
        end_pos.row
    } else {
        end_pos.row + 1
    };
    out.push(Symbol {
        depth,
        start,
        end,
        text: signature(node, src),
    });
}

/// Record a statement that has no meaningful body range (imports, use
/// declarations, package clauses): range suppressed by start == end.
fn push_one_liner(node: Node, src: &[u8], depth: usize, out: &mut Vec<Symbol>) {
    let start = node.start_position().row + 1;
    out.push(Symbol {
        depth,
        start,
        end: start,
        text: signature(node, src),
    });
}

/// First meaningful line of the node's source text: leading annotation
/// lines (`@Override`, …) are skipped, trailing `{` stripped, capped.
fn signature(node: Node, src: &[u8]) -> String {
    let text = node.utf8_text(src).unwrap_or("");
    let first = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('@') && !(l.starts_with('[') && l.ends_with(']')))
        .unwrap_or("");
    let first = first.strip_suffix('{').unwrap_or(first).trim_end();
    let mut owned = first.to_string();
    if text.contains('\n') {
        // Multi-line signature (e.g. long parameter list): mark the cut.
        owned.push_str(" …");
    }
    truncate_chars(&owned, MAX_TEXT_CHARS)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_outline_lists_impl_methods_with_ranges() {
        let src = "mod engine {\n\
                   impl World {\n\
                       pub fn new() -> Self { Self }\n\n\
                       async fn step(&mut self) {\n\
                           if true { let _ = 1; }\n\
                       }\n\
                   }\n\
                   }\n\
                   struct Point { x: i32 }\n";
        let out = render("world.rs", src).unwrap();
        assert!(out.contains("mod engine"), "{out}");
        assert!(out.contains("impl World"), "{out}");
        assert!(out.contains("pub fn new"), "{out}");
        assert!(out.contains("async fn step"), "{out}");
        assert!(out.contains("struct Point"), "{out}");
        // Control-flow braces never leak in as symbols.
        assert!(!out.contains("if true"), "{out}");
        // Method body range covers the multi-line fn (L5-L7).
        assert!(out.contains("L5-L7"), "{out}");
        assert!(
            out.contains("partial=false") || !out.contains("partial=true"),
            "{out}"
        );
    }

    #[test]
    fn js_outline_lists_class_methods_imports_and_exports() {
        let src = "\
import * as THREE from 'three';
const brace = \"}\"; // fake brace in a string must not shift ranges
/* comment with { a brace */
class EarthScene {
  constructor(container) {
    this.container = container;
  }

  animate = () => {
    requestAnimationFrame(this.tick);
  };

  dispose() {
    this.container = null;
  }
}
export default EarthScene;
";
        let out = render("EarthScene.js", src).unwrap();
        assert!(out.contains("import * as THREE"), "{out}");
        assert!(out.contains("class EarthScene"), "{out}");
        assert!(out.contains("constructor(container)"), "{out}");
        assert!(out.contains("animate = () =>"), "{out}");
        assert!(out.contains("dispose()"), "{out}");
        assert!(out.contains("export default EarthScene"), "{out}");
        // String/comment braces did not corrupt depth: constructor body L5-L7.
        assert!(out.contains("L5-L7"), "{out}");
    }

    #[test]
    fn tsx_outline_uses_tsx_grammar() {
        let src = "\
export default function Badge({ label }: { label: string }) {
  return <span className=\"b\">{label}</span>;
}
";
        let out = render("Badge.tsx", src).unwrap();
        assert!(out.contains("tsx"), "{out}");
        assert!(out.contains("export default function Badge"), "{out}");
    }

    #[test]
    fn ts_outline_lists_interfaces_enums_and_type_aliases() {
        let src = "\
export interface Shape {
  area(): number;
}

export enum Kind {
  Circle,
  Square,
}

export type Alias = Shape | Kind;

export function draw(s: Shape): number {
  return s.area();
}
";
        let out = render("shape.ts", src).unwrap();
        assert!(out.contains("typescript"), "{out}");
        assert!(out.contains("export interface Shape"), "{out}");
        assert!(out.contains("area()"), "{out}");
        assert!(out.contains("export enum Kind"), "{out}");
        assert!(out.contains("export type Alias"), "{out}");
        assert!(out.contains("export function draw"), "{out}");
    }

    #[test]
    fn python_outline_lists_decorated_functions_and_class_methods() {
        let src = "\
import os
from typing import Optional

@dataclass
class Engine:
    size: int

    def start(self) -> None:
        if True:
            pass

    def stop(self):
        pass

@cache
def run(name: str) -> Optional[int]:
    return None

def plain():
    pass
";
        let out = render("engine.py", src).unwrap();
        assert!(out.contains("python"), "{out}");
        assert!(out.contains("import os"), "{out}");
        assert!(out.contains("from typing import Optional"), "{out}");
        assert!(out.contains("class Engine"), "{out}");
        assert!(out.contains("def start"), "{out}");
        assert!(out.contains("def stop"), "{out}");
        assert!(out.contains("def run"), "{out}");
        assert!(out.contains("def plain"), "{out}");
        // decorated_definition widens the range to the decorator line:
        // @cache is L15, def run spans L15-L17.
        assert!(out.contains("L15-L17"), "{out}");
        // Function bodies are not scanned: no `if True` symbol.
        assert!(!out.contains("if True"), "{out}");
    }

    #[test]
    fn go_outline_lists_functions_methods_and_type_specs() {
        let src = "\
package engine

import \"fmt\"

type World struct {
    Name string
}

type (
    A struct{}
    B struct{}
)

func New(name string) *World {
    return &World{Name: name}
}

func (w *World) Greet() string {
    return fmt.Sprintf(\"hi %s\", w.Name)
}
";
        let out = render("world.go", src).unwrap();
        assert!(out.contains("go,"), "{out}");
        assert!(out.contains("package engine"), "{out}");
        assert!(out.contains("import \"fmt\""), "{out}");
        // type_spec text starts at the type name (the `type` keyword
        // belongs to the grouped type_declaration wrapper).
        assert!(out.contains("World struct"), "{out}");
        assert!(out.contains("A struct"), "{out}");
        assert!(out.contains("B struct"), "{out}");
        assert!(out.contains("func New"), "{out}");
        assert!(out.contains("(w *World) Greet"), "{out}");
    }

    #[test]
    fn csharp_outline_lists_namespaces_classes_and_members() {
        let src = "\
using System;

namespace Engine.Core
{
    public class World
    {
        private int size;

        [Fact]
        public void Grow(int n)
        {
            size += n;
        }

        public int Size { get; set; }
    }

    public interface IRunner
    {
        void Run();
    }
}
";
        let out = render("World.cs", src).unwrap();
        assert!(out.contains("csharp"), "{out}");
        assert!(out.contains("using System"), "{out}");
        assert!(out.contains("namespace Engine.Core"), "{out}");
        assert!(out.contains("class World"), "{out}");
        // Attribute line is skipped in the signature, method kept.
        assert!(out.contains("public void Grow(int n)"), "{out}");
        assert!(!out.contains("[Fact]"), "{out}");
        // Fields and auto-properties stay out (noise).
        assert!(!out.contains("private int size"), "{out}");
        assert!(!out.contains("get; set;"), "{out}");
        assert!(out.contains("interface IRunner"), "{out}");
        assert!(out.contains("void Run()"), "{out}");
    }

    #[test]
    fn markdown_outline_lists_nested_sections_with_ranges() {
        let src = "\
# Title

Intro paragraph.

## Setup

Install steps.

### Config

Edit the file.

## Usage

Run it.
";
        let out = render("guide.md", src).unwrap();
        assert!(out.contains("markdown"), "{out}");
        assert!(out.contains("# Title"), "{out}");
        assert!(out.contains("## Setup"), "{out}");
        assert!(out.contains("### Config"), "{out}");
        assert!(out.contains("## Usage"), "{out}");
        // Section ranges span to the last line before the next same-level
        // heading (trailing blank line included by the grammar).
        assert!(out.contains("L5-L12"), "{out}");
        assert!(out.contains("L9-L12"), "{out}");
        // Prose paragraphs are not symbols.
        assert!(!out.contains("Intro paragraph"), "{out}");
        // Nesting: h2 at depth 1, h3 deeper.
        assert!(out.contains("  ## Setup"), "{out}");
        assert!(out.contains("    ### Config"), "{out}");
    }

    #[test]
    fn java_outline_skips_annotation_lines_and_lists_members() {
        let src = "\
package com.example;

import java.util.List;

public class Repo {
    private int size;

    @Override
    public String toString() {
        return \"repo\";
    }

    public int getSize() {
        return size;
    }
}
";
        let out = render("Repo.java", src).unwrap();
        assert!(out.contains("java"), "{out}");
        assert!(out.contains("package com.example"), "{out}");
        assert!(out.contains("import java.util.List"), "{out}");
        assert!(out.contains("class Repo"), "{out}");
        assert!(out.contains("public String toString"), "{out}");
        assert!(out.contains("public int getSize"), "{out}");
    }

    #[test]
    fn c_outline_lists_functions_structs_and_typedefs() {
        let src = "\
#include <stdio.h>

struct Point {
    int x;
    int y;
};

typedef struct Point Point;

int main(void) {
    Point p = {1, 2};
    return p.x;
}
";
        let out = render("main.c", src).unwrap();
        assert!(out.contains("(c,"), "{out}");
        assert!(out.contains("#include <stdio.h>"), "{out}");
        assert!(out.contains("struct Point"), "{out}");
        assert!(out.contains("typedef struct Point Point"), "{out}");
        assert!(out.contains("int main(void)"), "{out}");
    }

    #[test]
    fn cpp_outline_lists_namespaces_classes_and_widens_templates() {
        let src = "\
#include <vector>

namespace engine {

template <typename T>
class Buffer {
public:
    Buffer(size_t n) : data_(n) {}

    size_t size() const { return data_.size(); }

private:
    std::vector<T> data_;
};

} // namespace engine

using IntBuffer = engine::Buffer<int>;

template <typename T>
T pick(std::vector<T> v) {
    return v.empty() ? T{} : v[0];
}
";
        let out = render("buffer.cpp", src).unwrap();
        assert!(out.contains("cpp"), "{out}");
        assert!(out.contains("namespace engine"), "{out}");
        assert!(out.contains("class Buffer"), "{out}");
        assert!(out.contains("Buffer(size_t n)"), "{out}");
        assert!(out.contains("size_t size() const"), "{out}");
        assert!(out.contains("using IntBuffer"), "{out}");
        assert!(out.contains("T pick"), "{out}");
        // template_declaration widens the function's range to include the
        // `template <typename T>` line: L20-L23.
        assert!(out.contains("L20-L23"), "{out}");
    }

    #[test]
    fn syntax_errors_yield_partial_outline_with_flag() {
        let src = "class Ok {\n  method() { return 1; }\n}\nfunction broken( {\n";
        let out = render("broken.js", src).unwrap();
        assert!(out.contains("partial=true"), "{out}");
        assert!(out.contains("class Ok"), "{out}");
    }

    #[test]
    fn python_syntax_errors_yield_partial_outline() {
        let src = "def ok():\n    return 1\n\ndef broken(:\n    pass\n";
        let out = render("broken.py", src).unwrap();
        assert!(out.contains("partial=true"), "{out}");
        assert!(out.contains("def ok"), "{out}");
    }

    #[test]
    fn unsupported_extension_is_an_error_never_a_fake_outline() {
        let err = render("notes.xyz", "hello").unwrap_err();
        assert!(err.contains("does not support .xyz"), "{err}");
    }

    #[test]
    fn empty_file_yields_empty_outline_not_an_error() {
        let out = render("empty.py", "").unwrap();
        assert!(out.contains("0 lines, 0 symbols"), "{out}");
        assert!(out.contains("no recognizable top-level symbols"), "{out}");
    }

    #[test]
    fn symbol_output_is_capped() {
        let src: String = (0..400)
            .map(|i| format!("function f{i}() {{ return {i}; }}\n"))
            .collect();
        let out = render("many.js", &src).unwrap();
        assert!(out.contains("truncated at 300"), "{out}");
    }
}
