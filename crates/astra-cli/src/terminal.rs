use std::io::{self, IsTerminal, Write};
use std::sync::Arc;

use astra_permission::{Decision, PermissionBridge, PermissionRequest};
use astra_tools::ask_tool::UserQuestionBridge;
use tokio::sync::{oneshot, Mutex};

use crate::texts;

pub struct Terminal {
    interactive: bool,
    input: Arc<Mutex<()>>,
}

impl Terminal {
    pub fn new() -> Self {
        Self {
            interactive: io::stdin().is_terminal() && io::stderr().is_terminal(),
            input: Arc::new(Mutex::new(())),
        }
    }

    pub async fn line(&self, prompt: String) -> io::Result<Option<String>> {
        let guard = self.input.clone().lock_owned().await;
        let (tx, rx) = oneshot::channel();
        // Keep ownership with the actual OS read, even when its future is dropped.
        // A detached std thread cannot hold Tokio runtime shutdown hostage.
        std::thread::Builder::new()
            .name("astra-stdin".into())
            .spawn(move || {
                let _guard = guard;
                let result = (|| {
                    let mut stderr = io::stderr().lock();
                    stderr.write_all(prompt.as_bytes())?;
                    stderr.flush()?;
                    drop(stderr);
                    let mut line = String::new();
                    if io::stdin().read_line(&mut line)? == 0 {
                        return Ok(None);
                    }
                    while line.ends_with(['\n', '\r']) {
                        line.pop();
                    }
                    Ok(Some(line))
                })();
                let _ = tx.send(result);
            })?;
        rx.await
            .map_err(|_| io::Error::other(texts::INPUT_CLOSED))?
    }
}

fn approval(answer: Option<&str>) -> Decision {
    match answer.map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("y") || value.eq_ignore_ascii_case("yes") => {
            Decision::Allow
        }
        _ => Decision::Deny,
    }
}

#[async_trait::async_trait]
impl PermissionBridge for Terminal {
    async fn request(&self, req: PermissionRequest) -> Decision {
        if !self.interactive {
            let _ = writeln!(
                io::stderr(),
                "{}: {}",
                texts::DENIED,
                texts::safe(&req.tool_name)
            );
            return Decision::Deny;
        }
        let prompt = format!(
            "\n{}: {}\n{}\n{}\n{}",
            texts::TOOL,
            texts::safe(&req.tool_name),
            texts::safe(&req.summary),
            texts::safe(&req.arguments.to_string()),
            texts::CONFIRM_PROMPT
        );
        approval(self.line(prompt).await.ok().flatten().as_deref())
    }
}

fn answer(
    line: Option<String>,
    options: &[String],
    allow_free_text: bool,
) -> Result<String, String> {
    let line = line
        .filter(|s| !s.trim().is_empty())
        .ok_or(texts::INVALID_ANSWER)?;
    if let Ok(index) = line.trim().parse::<usize>() {
        if let Some(option) = index.checked_sub(1).and_then(|i| options.get(i)) {
            return Ok(option.clone());
        }
    }
    if allow_free_text {
        Ok(line)
    } else {
        Err(texts::INVALID_ANSWER.into())
    }
}

#[async_trait::async_trait]
impl UserQuestionBridge for Terminal {
    async fn ask(
        &self,
        question: String,
        options: Vec<String>,
        allow_free_text: bool,
    ) -> Result<String, String> {
        if !self.interactive {
            return Err(texts::QUESTION_REFUSED.into());
        }
        let mut prompt = format!("\n{}\n", texts::safe(&question));
        for (index, option) in options.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", index + 1, texts::safe(option)));
        }
        prompt.push_str(texts::QUESTION_PROMPT);
        let line = self.line(prompt).await.map_err(|_| texts::INPUT_CLOSED)?;
        answer(line, &options, allow_free_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn noninteractive_bridges_refuse_without_acquiring_stdin() {
        let terminal = Terminal {
            interactive: false,
            input: Arc::new(Mutex::new(())),
        };
        let _guard = terminal.input.lock().await;
        let request = PermissionRequest {
            tool_call_id: "1".into(),
            tool_name: "write_file".into(),
            summary: "test".into(),
            arguments: serde_json::json!({}),
            origin: astra_permission::PermissionOrigin::TopLevelRun,
            correlation: astra_permission::PermissionCorrelation::default(),
        };
        let decision = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            terminal.request(request),
        )
        .await
        .unwrap();
        assert_eq!(decision, Decision::Deny);
        assert!(terminal.ask("?".into(), vec![], true).await.is_err());
    }

    #[test]
    fn only_explicit_yes_allows() {
        for value in [None, Some(""), Some("no"), Some("true"), Some("yes please")] {
            assert_eq!(approval(value), Decision::Deny);
        }
        assert_eq!(approval(Some(" YES ")), Decision::Allow);
    }

    #[test]
    fn validates_question_selection_and_preserves_free_text() {
        let options = vec!["first".into(), "second".into()];
        assert_eq!(answer(Some("2".into()), &options, false).unwrap(), "second");
        assert!(answer(Some("0".into()), &options, false).is_err());
        assert_eq!(
            answer(Some(" original ".into()), &options, true).unwrap(),
            " original "
        );
    }
}
