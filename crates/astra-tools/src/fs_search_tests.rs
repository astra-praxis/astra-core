use super::*;
use astra_permission::{AutoBridge, Decision};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

struct Fixture(PathBuf);
impl Fixture {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("astra-search-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, path: &str, text: &str) {
        std::fs::write(self.0.join(path), text).unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn ctx() -> ToolContext {
    ToolContext {
        project_root: None,
        bridge: Arc::new(AutoBridge(Decision::Deny)),
        cancelled: CancellationToken::new(),

        deadline: None,
        run_id: None,
        tool_call_id: None,
    }
}
fn rows(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| !line.starts_with("[search_meta"))
        .collect()
}

#[test]
fn entry_budget_discards_unsorted_directory_prefix() {
    let root = Fixture::new("entries");
    root.write("z.txt", "x");
    root.write("a.txt", "x");
    let mut scan = Scan {
        entries: MAX_ENTRIES - 1,
        ..Scan::default()
    };
    let files = collect_files(
        &root.0,
        &CancellationToken::new(),
        "find_path",
        &mut scan,
        "cancelled",
    )
    .unwrap();
    assert!(files.is_empty());
    assert!(scan.entry_budget);
    assert_eq!(scan.entries, MAX_ENTRIES);
}

#[tokio::test]
async fn exactly_full_page_does_not_claim_more() {
    let root = Fixture::new("exact");
    root.write("a.txt", &"hit\n".repeat(200));
    let tool = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = tool
        .call(json!({"pattern":"hit", "limit":200}), &ctx())
        .await
        .unwrap()
        .content;
    assert_eq!(rows(&text).len(), 200);
    assert!(text.contains("has_more=false next_offset=none"));
}

#[tokio::test]
async fn global_path_order_is_not_directory_traversal_order() {
    let root = Fixture::new("order");
    std::fs::create_dir_all(root.0.join("a")).unwrap();
    root.write("a/z.txt", "hit");
    root.write("a.txt", "hit");
    let tool = FindPath {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = tool
        .call(json!({"pattern":"*", "limit":1}), &ctx())
        .await
        .unwrap()
        .content;
    assert_eq!(rows(&text), ["a.txt"]);
    assert!(text.contains("has_more=true next_offset=1"));
}

#[tokio::test]
async fn search_pages_beyond_old_cap_and_reports_exact_end() {
    let root = Fixture::new("pages");
    root.write("a.txt", &"hit\n".repeat(401));
    let tool = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    for (offset, count, more, next) in [
        (0, 200, "true", "200"),
        (200, 200, "true", "400"),
        (400, 1, "false", "none"),
    ] {
        let text = tool
            .call(json!({"pattern":"hit", "offset":offset}), &ctx())
            .await
            .unwrap()
            .content;
        assert_eq!(rows(&text).len(), count);
        assert!(text.starts_with(&format!("a.txt:{}: hit", offset + 1)));
        assert!(text.contains(&format!("has_more={more} next_offset={next}")));
        assert!(text.contains("scan_budget_truncated=false"));
    }
    let text = tool
        .call(json!({"pattern":"hit", "offset":999}), &ctx())
        .await
        .unwrap()
        .content;
    assert!(text.contains("returned=0 has_more=false next_offset=none"));
}

#[tokio::test]
async fn find_pages_are_sorted_and_not_capped_at_200_candidates() {
    let root = Fixture::new("find-pages");
    for n in (0..405).rev() {
        root.write(&format!("{n:04}.txt"), "x");
    }
    let tool = FindPath {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = tool
        .call(
            json!({"pattern":"*.txt", "offset":200, "limit":200}),
            &ctx(),
        )
        .await
        .unwrap()
        .content;
    assert_eq!(rows(&text).len(), 200);
    assert!(text.starts_with("0200.txt\n0201.txt"));
    assert!(text.contains("has_more=true next_offset=400"));
    let text = tool
        .call(json!({"pattern":"*.txt", "offset":400}), &ctx())
        .await
        .unwrap()
        .content;
    assert_eq!(
        rows(&text),
        ["0400.txt", "0401.txt", "0402.txt", "0403.txt", "0404.txt"]
    );
    assert!(text.contains("has_more=false"));
}

#[tokio::test]
async fn case_control_preserves_regex_flags_and_rejects_invalid_paging() {
    let root = Fixture::new("case");
    root.write("a.txt", "Hello\nhello\nHELLO");
    let search = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    assert_eq!(
        search
            .call(json!({"pattern":"^hello$"}), &ctx())
            .await
            .unwrap()
            .content,
        "a.txt:2: hello"
    );
    assert_eq!(
        rows(
            &search
                .call(json!({"pattern":"^hello$", "case_sensitive":false}), &ctx())
                .await
                .unwrap()
                .content
        )
        .len(),
        3
    );
    assert_eq!(
        rows(
            &search
                .call(json!({"pattern":"(?i)^hello$"}), &ctx())
                .await
                .unwrap()
                .content
        )
        .len(),
        3
    );
    let find = FindPath {
        root: root.0.clone(),
        texts: test_texts(),
    };
    for extra in [
        json!({"offset":-1}),
        json!({"offset":1000001}),
        json!({"limit":0}),
        json!({"limit":201}),
        json!({"limit":1.5}),
        json!({"offset":"1"}),
    ] {
        let mut args = extra;
        args["pattern"] = json!("hello");
        assert!(search.call(args.clone(), &ctx()).await.is_err());
        assert!(find.call(args, &ctx()).await.is_err());
    }
    assert!(search
        .call(json!({"pattern":"hello", "case_sensitive":"false"}), &ctx())
        .await
        .is_err());
}

#[tokio::test]
async fn budgets_are_not_disguised_as_end_of_results() {
    let root = Fixture::new("budget");
    for n in 0..=MAX_FILES {
        root.write(&format!("{n:04}.txt"), "x");
    }
    let find = FindPath {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = find
        .call(json!({"pattern":"*.missing"}), &ctx())
        .await
        .unwrap()
        .content;
    assert!(text.contains("has_more=unknown next_offset=none"));
    assert!(text.contains("scan_budget_truncated=true"));
    assert!(text.contains("file_budget=true"));
    // A filtered search must still charge every visited file against the budget.
    let search = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = search
        .call(json!({"pattern":"x", "include":"*.missing"}), &ctx())
        .await
        .unwrap()
        .content;
    assert!(text.contains("file_budget=true"));
    assert!(text.contains("has_more=unknown"));
}

#[tokio::test]
async fn large_file_and_depth_skips_are_explicit() {
    let root = Fixture::new("skips");
    let file = std::fs::File::create(root.0.join("large.txt")).unwrap();
    file.set_len(MAX_FILE_BYTES as u64 + 1).unwrap();
    let search = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = search
        .call(json!({"pattern":"x"}), &ctx())
        .await
        .unwrap()
        .content;
    assert!(text.contains("skipped_large_files=1"));
    assert!(text.contains("has_more=unknown"));
    assert!(text.contains("read_bytes=0"));
    let mut deep = root.0.clone();
    for _ in 0..MAX_DEPTH {
        deep.push("d");
    }
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(deep.join("hit.txt"), "x").unwrap();
    let find = FindPath {
        root: root.0.clone(),
        texts: test_texts(),
    };
    let text = find
        .call(json!({"pattern":"**/hit.txt"}), &ctx())
        .await
        .unwrap()
        .content;
    assert!(text.contains("depth_budget=true"));
    assert!(text.contains("has_more=unknown"));
}

#[test]
fn read_budget_never_reads_or_searches_a_partial_file() {
    let root = Fixture::new("bytes");
    root.write("a.txt", "hit\nmore");
    let mut scan = Scan {
        bytes: MAX_READ_BYTES - 2,
        ..Scan::default()
    };
    assert!(read_search_file(
        &root.0.join("a.txt"),
        &CancellationToken::new(),
        &mut scan,
        "cancelled",
    )
    .unwrap()
    .is_none());
    assert_eq!(scan.bytes, MAX_READ_BYTES);
    assert!(scan.byte_budget);
}

#[tokio::test]
async fn cancelled_searches_return_errors_not_partial_success() {
    let root = Fixture::new("cancel");
    root.write("a.txt", "hit");
    let context = ctx();
    context.cancelled.cancel();
    assert!(SearchFiles {
        root: root.0.clone(),
        texts: test_texts()
    }
    .call(json!({"pattern":"hit"}), &context)
    .await
    .is_err());
    assert!(FindPath {
        root: root.0.clone(),
        texts: test_texts()
    }
    .call(json!({"pattern":"*"}), &context)
    .await
    .is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn search_does_not_follow_external_symlinks() {
    let root = Fixture::new("links");
    let outside = Fixture::new("outside");
    outside.write("secret.txt", "secret");
    std::os::unix::fs::symlink(outside.0.join("secret.txt"), root.0.join("link.txt")).unwrap();
    let search = SearchFiles {
        root: root.0.clone(),
        texts: test_texts(),
    };
    assert_eq!(
        search
            .call(json!({"pattern":"secret"}), &ctx())
            .await
            .unwrap()
            .content,
        "No matches found"
    );
    assert!(search
        .call(json!({"pattern":"secret", "path":"link.txt"}), &ctx())
        .await
        .is_err());
    assert!(FindPath {
        root: root.0.clone(),
        texts: test_texts()
    }
    .call(json!({"pattern":"*", "path":"link.txt"}), &ctx())
    .await
    .is_err());
}
