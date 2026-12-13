//! `config.toml` 定点编辑（toml_edit）：AST 级局部修改，100% 保留用户注释、
//! 空行与段落顺序。
//!
//! 背景：配置文件是 UI 与手写编辑共同的单一事实源。
//! 用 `toml::to_string` 整份重写会把用户手写的注释与排版全部抹平，所以写回
//! 一律走 toml_edit；且**校验通过才落盘**、落盘用「临时文件 + rename」的
//! 原子替换，避免写到一半崩溃留下半份配置。

use std::path::{Path, PathBuf};

use astra_error::{Error, Result};
use toml_edit::{DocumentMut, Item, Table};

/// 读取文档；文件不存在 = 空文档（首次安装无需预置）。
pub fn load_document(path: &Path) -> Result<DocumentMut> {
    match std::fs::read_to_string(path) {
        Ok(text) => text
            .parse::<DocumentMut>()
            .map_err(|e| Error::Config(format!("{} 解析失败: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(DocumentMut::new()),
        Err(e) => Err(Error::Config(format!("读取 {} 失败: {e}", path.display()))),
    }
}

/// 取（或创建）路径上的表。中间层标 `implicit`，避免渲染出空的
/// `[providers]` / `[providers.x]` 头。`toml_edit` 的 `Index` 对缺失键会
/// panic，所以统一走 get/get_mut。
pub fn table_mut<'a>(doc: &'a mut DocumentMut, path: &[&str]) -> &'a mut Table {
    let mut current = doc.as_table_mut();
    for key in path {
        let missing_or_scalar = current
            .get(key)
            .map(|item| !item.is_table())
            .unwrap_or(true);
        if missing_or_scalar {
            let mut table = Table::new();
            table.set_implicit(true);
            current.insert(key, Item::Table(table));
        }
        current = current
            .get_mut(key)
            .and_then(Item::as_table_mut)
            .expect("just inserted a table");
    }
    current
}

/// 写入任意 item（路径末段为键，前面是表路径）。空路径是 no-op。
///
/// 写入标量时把父表标为显式，保证渲染出 `[providers.x]` 这类真实表头，
/// 而不是 `a.b.c = 1` 的点号键。
pub fn set_item(doc: &mut DocumentMut, path: &[&str], item: Item) {
    let (parents, leaf) = path.split_at(path.len().saturating_sub(1));
    let Some(key) = leaf.first() else {
        return;
    };
    let table = table_mut(doc, parents);
    if item.is_value() {
        table.set_implicit(false);
    }
    table.insert(key, item);
}

pub fn set_string(doc: &mut DocumentMut, path: &[&str], value: &str) {
    set_item(doc, path, toml_edit::value(value));
}

pub fn set_bool(doc: &mut DocumentMut, path: &[&str], value: bool) {
    set_item(doc, path, toml_edit::value(value));
}

pub fn set_integer(doc: &mut DocumentMut, path: &[&str], value: i64) {
    set_item(doc, path, toml_edit::value(value));
}

pub fn set_string_array<S: AsRef<str>>(doc: &mut DocumentMut, path: &[&str], items: &[S]) {
    let mut array = toml_edit::Array::new();
    for item in items {
        array.push(item.as_ref());
    }
    set_item(doc, path, toml_edit::value(array));
}

/// 删除路径上的键；返回是否真的删掉了。父表不存在时不创建任何东西
/// （避免留下一个空的 `[model]` 头导致 schema 校验失败）。
pub fn remove(doc: &mut DocumentMut, path: &[&str]) -> bool {
    let (parents, leaf) = path.split_at(path.len().saturating_sub(1));
    let Some(key) = leaf.first() else {
        return false;
    };
    let mut current = doc.as_table_mut();
    for parent in parents {
        match current.get_mut(parent).and_then(Item::as_table_mut) {
            Some(table) => current = table,
            None => return false,
        }
    }
    current.remove(key).is_some()
}

/// 渲染为 TOML 文本（保留注释与排版）。
pub fn render(doc: &DocumentMut) -> String {
    doc.to_string()
}

/// 原子写：同目录临时文件 + rename（崩溃不留半份配置）。
pub fn save_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::Config(format!("创建 {} 失败: {e}", parent.display())))?;
    }
    let tmp = path.with_extension(format!("toml.tmp-{}", std::process::id()));
    std::fs::write(&tmp, text)
        .map_err(|e| Error::Config(format!("写入 {} 失败: {e}", tmp.display())))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::Config(format!("替换 {} 失败: {e}", path.display()))
    })
}

/// 写前整份校验（schema + 语法），失败即拒绝落盘。
pub fn validate_text(text: &str, astra_home: PathBuf) -> Result<()> {
    crate::parse_str(text, astra_home).map(|_| ())
}

/// 读-改-写闭环：编辑 → 整份 schema 校验 → 原子落盘。任一步失败都不改文件。
pub fn update<F>(path: &Path, astra_home: PathBuf, edit: F) -> Result<()>
where
    F: FnOnce(&mut DocumentMut) -> Result<()>,
{
    let mut doc = load_document(path)?;
    edit(&mut doc)?;
    let text = render(&doc);
    validate_text(&text, astra_home)?;
    save_atomic(path, &text)
}
