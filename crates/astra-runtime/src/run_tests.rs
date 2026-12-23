use super::*;

#[test]
fn summarize_args_flat_object() {
    let args = serde_json::json!({"path": "docs/report.md", "n": 3});
    let s = summarize_args(&args);
    assert!(s.contains("path=docs/report.md"));
    assert!(s.contains("n=3"));
}

#[test]
fn summarize_text_truncates() {
    let long = "a".repeat(300);
    let s = summarize_text(&long, 100);
    assert!(s.ends_with('…'));
    assert!(s.chars().count() <= 101);
}

// ===== Run loop integration tests (MockBackend, no network) =====
mod loop_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_model::{Delta, DeltaStream};
    use astra_tools::tool::ToolRegistry as R;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn policy_all_deny() -> ToolPolicy {
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        }
    }

    // ===== Phase 2: RuleProvider decision chain =====

    /// Test provider with a fixed rule table
    struct StaticProvider(Vec<astra_permission::PermissionRule>);

    #[async_trait]
    impl astra_permission::RuleProvider for StaticProvider {
        async fn rules(
            &self,
            _ctx: &astra_permission::PolicyContext,
        ) -> Vec<astra_permission::PermissionRule> {
            self.0.clone()
        }
    }

    fn tool_call_args(id: &str, name: &str, args: serde_json::Value) -> Delta {
        Delta::ToolCalls {
            calls: vec![ToolCall {
                id: id.to_string(),
                call_id: None,
                name: name.to_string(),
                arguments: args,
            }],
        }
    }

    #[tokio::test]
    async fn provider_path_deny_rule_blocks_without_confirm() {
        // write_file defaults to Confirm and the bridge would allow, but the
        // provider's path Deny rule hits → rejected outright, no
        // PermissionRequested emitted, tool not executed
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_args(
                "t1",
                "write_file",
                serde_json::json!({"path": "secret/key.txt"}),
            )],
            text_turn("已改用其他路径"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.rule_provider = Some(Arc::new(StaticProvider(vec![
            astra_permission::PermissionRule::for_path("write_file", "secret/**", Decision::Deny),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("写")],
        )
        .await;
        assert!(result.is_ok());
        assert!(
            !events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
            "命中 Deny 规则不应发确认请求"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_call_id, tool_name, .. }
                if tool_call_id == "t1" && tool_name == "write_file"
        )));
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "工具不应被执行"
        );
    }

    #[tokio::test]
    async fn provider_rules_cannot_loosen_policy() {
        // write_file defaults to Confirm; a provider Allow rule cannot loosen it →
        // the confirmation dialog still applies, and execution proceeds after approval
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.rule_provider = Some(Arc::new(StaticProvider(vec![
            astra_permission::PermissionRule::for_tool("write_file", Decision::Allow),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("写")],
        )
        .await;
        assert!(result.is_ok());
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1")),
            "provider Allow 不能放宽 Confirm，仍应发确认请求"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
        )));
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn security_veto_blocks_before_approval_request() {
        // The host puts shell_execute in allowed_readonly (theoretically a direct
        // Allow), but the hardcoded safety rule veto takes precedence → Deny,
        // and no confirmation request is emitted; the rejection reason is the
        // veto's specific copy, not the generic policy copy
        let log = Arc::new(Mutex::new(Vec::new()));
        let policy = ToolPolicy {
            allowed_readonly: vec!["shell_execute".into()],
            confirm_tools: vec![],
        };
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_args(
                "t1",
                "shell_execute",
                serde_json::json!({"command": "rm -rf /"}),
            )],
            text_turn("已处理"),
        ]));
        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
            text_config("s1", "", policy),
            None,
            allow_bridge(),
            vec![user_msg("清理")],
        )
        .await;
        assert!(result.is_ok());
        assert!(
            !events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
            "veto 命中不应发确认请求"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { error, .. } if error.contains("Blocked by a built-in safety rule")
        )));
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "工具不应被执行"
        );
    }

    struct FixedPrecheck(Decision);

    #[async_trait]
    impl astra_permission::PermissionPrecheck for FixedPrecheck {
        async fn precheck(
            &self,
            _tool_name: &str,
            _arguments: &serde_json::Value,
            _project_root: Option<&std::path::Path>,
        ) -> Option<Decision> {
            Some(self.0)
        }
    }

    #[tokio::test]
    async fn precheck_allow_executes_without_permission_event() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_args(
                "t1",
                "shell_execute",
                serde_json::json!({"command": "git status", "path": "."}),
            )],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", policy_all_deny());
        config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Allow)));

        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
            config,
            None,
            deny_bridge(),
            vec![user_msg("查看状态")],
        )
        .await;

        assert!(result.is_ok());
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "precheck Allow 应直接执行"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
            "precheck 放行不应发确认请求"
        );
    }

    #[tokio::test]
    async fn precheck_deny_blocks_without_permission_event() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "shell_execute")],
            text_turn("已跳过"),
        ]));
        let mut config = text_config("s1", "", policy_all_deny());
        config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Deny)));

        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
        )
        .await;

        assert!(result.is_ok());
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "precheck Deny 不应执行工具"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
            "precheck 拒绝不应发确认请求"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_call_id, .. } if tool_call_id == "t1"
        )));
    }

    #[tokio::test]
    async fn hardcoded_veto_wins_over_precheck_allow() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_args(
                "t1",
                "shell_execute",
                serde_json::json!({"command": "rm -rf /"}),
            )],
            text_turn("已拒绝"),
        ]));
        let mut config = text_config("s1", "", policy_all_deny());
        config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Allow)));

        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("清理")],
        )
        .await;

        assert!(result.is_ok());
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "veto 必须优先于 precheck"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { error, .. } if error.contains("Blocked by a built-in safety rule")
        )));
    }

    #[tokio::test]
    async fn provider_no_match_falls_back_to_policy() {
        // The provider rules only cover read_file; write_file matches no rule →
        // falls back to the ToolPolicy default (Confirm) → confirmation request
        // emitted, executed after approval
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.rule_provider = Some(Arc::new(StaticProvider(vec![
            astra_permission::PermissionRule::for_path("read_file", "docs/**", Decision::Deny),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("写")],
        )
        .await;
        assert!(result.is_ok());
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1")),
            "未命中 provider 规则应回退 ToolPolicy 默认（Confirm）"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
        )));
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn sequence_starts_at_one_and_monotonically_increases() {
        // Contract: sequence is 1-based, strictly increasing, no gaps,
        // and event_id matches the derived format.
        let backend = Arc::new(MockBackend::new(vec![text_turn("ok")]));
        let (result, events) = run_execute(
            backend,
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(result.is_ok());
        assert!(!events.is_empty());
        for (i, env) in events.iter().enumerate() {
            assert_eq!(env.sequence, (i + 1) as u64, "sequence 必须 1 起严格递增");
            assert_eq!(env.event_id, format!("evt_{}_{}", env.run_id, env.sequence));
        }
        let ids: std::collections::HashSet<_> = events.iter().map(|e| e.event_id.clone()).collect();
        assert_eq!(ids.len(), events.len(), "event_id 不得重复");
    }

    #[tokio::test]
    async fn text_only_run_completes_with_events() {
        let backend = Arc::new(MockBackend::new(vec![text_turn("你好，世界")]));
        let (result, events) = run_execute(
            backend,
            R::new(),
            text_config("s1", "系统提示", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("打个招呼")],
        )
        .await;

        let messages = result.expect("应成功");
        assert_eq!(messages.len(), 2);
        assert!(matches!(&messages[0].role, Role::User));
        assert!(matches!(&messages[1].role, Role::Assistant));
        assert_eq!(messages[1].content.len(), 1);
        match &messages[1].content[0] {
            MessageContent::Text { text } => assert_eq!(text, "你好，世界"),
            other => panic!("预期文本块，实际: {other:?}"),
        }

        // Event order: status → text delta → completion
        assert_sequence_contiguous(&events);
        assert!(
            matches!(
                events[0].event,
                RunEvent::StatusChanged {
                    status: RunStatus::Analyzing
                }
            ),
            "首个事件应为 Analyzing，实际: {:?}",
            events[0].event
        );
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::MessageDelta { text } if text == "你好，世界")));
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunCompleted { final_text } if final_text == "你好，世界"
        )));
    }

    // ===== Truncation auto-continue (finish_reason=length / cut-off tool args) =====

    fn truncated_text_turn(partial: &str) -> Vec<Delta> {
        vec![
            Delta::Text {
                text: partial.to_string(),
            },
            Delta::Truncated {
                incomplete_tool_calls: 0,
            },
            Delta::TurnEnd,
        ]
    }

    #[tokio::test]
    async fn truncated_text_response_auto_continues_to_completion() {
        // Turn 1: text cut off by the output cap; turn 2: the model
        // finishes after the continuation notice. The Run must complete
        // normally instead of silently ending as a truncated success.
        let backend = Arc::new(MockBackend::new(vec![
            truncated_text_turn("写到一半"),
            text_turn("后半段补完了"),
        ]));
        let (result, events) = run_execute(
            backend.clone(),
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("写文档")],
        )
        .await;
        let messages = result.expect("run should complete after auto-continue");
        assert_eq!(
            backend.call_count.load(Ordering::SeqCst),
            2,
            "exactly one continuation request"
        );
        // messages: user → assistant(partial) → user(notice) → assistant(final)
        assert_eq!(messages.len(), 4);
        assert!(matches!(&messages[2].role, Role::User));
        let notice = match &messages[2].content[0] {
            MessageContent::Text { text } => text.clone(),
            other => panic!("expected notice text block, got {other:?}"),
        };
        assert!(
            notice.contains("0"),
            "notice carries the dropped-call count"
        );
        assert!(
            events.iter().all(
                |e| !matches!(&e.event, RunEvent::RunCompleted { final_text } if final_text == "写到一半"),
            ),
            "the truncated partial text must not be the final output"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunCompleted { final_text } if final_text == "后半段补完了"
        )));
    }

    #[tokio::test]
    async fn truncated_tool_call_args_continue_then_tool_executes() {
        // Turn 1: a write_file call cut off mid-arguments (never surfaces
        // as ToolCalls, only Truncated with the dropped count); turn 2: the
        // model re-issues it complete; turn 3: final text.
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                Delta::ToolCallStart {
                    id: "t1".into(),
                    name: "read_file".into(),
                },
                Delta::ToolCallArgsDelta {
                    id: "t1".into(),
                    name: "read_file".into(),
                    fragment: "{\"path\":".into(),
                },
                Delta::Truncated {
                    incomplete_tool_calls: 1,
                },
                Delta::TurnEnd,
            ],
            vec![tool_call_delta("t2", "read_file")],
            text_turn("拆开写完了"),
        ]));
        let (result, events) = run_execute(
            backend.clone(),
            R::new().register(EchoTool::ok("read_file", "内容", log.clone())),
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("读")],
        )
        .await;
        result.expect("run should complete after auto-continue");
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "re-issued tool call must execute"
        );
        assert_eq!(backend.call_count.load(Ordering::SeqCst), 3);
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t2"
        )));
    }

    #[tokio::test]
    async fn truncation_continuation_budget_ends_run() {
        // MAX_TRUNCATION_CONTINUATIONS continuations, then the Run ends
        // instead of looping forever. 1 + N turns total, last one still
        // truncated → RunCompleted with the partial text.
        let turns = (0..=crate::run::MAX_TRUNCATION_CONTINUATIONS)
            .map(|_| truncated_text_turn("截断"))
            .collect::<Vec<_>>();
        let backend = Arc::new(MockBackend::new(turns));
        let (result, events) = run_execute(
            backend.clone(),
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("写")],
        )
        .await;
        result.expect("budget-exhausted run must still end as completed, not hang");
        assert_eq!(
            backend.call_count.load(Ordering::SeqCst),
            (crate::run::MAX_TRUNCATION_CONTINUATIONS + 1) as usize,
            "one request per continuation plus the final truncated turn"
        );
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
    }

    #[tokio::test]
    async fn tool_loop_executes_and_returns_final_text() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "文件内容", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("搞定了"),
        ]));
        let registry = R::new().register(tool);

        let (result, events) = run_execute(
            backend,
            registry,
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("读取")],
        )
        .await;

        let messages = result.expect("应成功");
        assert_eq!(
            messages.len(),
            4,
            "user → assistant(tool_use) → user(tool_result) → assistant(text)"
        );
        assert!(matches!(
            &messages[1].content[0],
            MessageContent::ToolUse { .. }
        ));
        match &messages[2].content[0] {
            MessageContent::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                assert_eq!(call_id, "t1");
                assert_eq!(content, "文件内容");
                assert!(!*is_error);
            }
            other => panic!("预期 tool_result，实际: {other:?}"),
        }
        assert!(matches!(
            &messages[3].content[0],
            MessageContent::Text { text } if text == "搞定了"
        ));

        // The tool did execute
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1
        );

        // Event order: started before completed, final RunCompleted
        assert_sequence_contiguous(&events);
        let started_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::ToolCallStarted { tool_call_id, .. } if tool_call_id == "t1"))
            .expect("应有 ToolCallStarted");
        let completed_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"))
            .expect("应有 ToolCallCompleted");
        assert!(started_idx < completed_idx);
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunCompleted { final_text } if final_text == "搞定了"
        )));
    }

    // ===== Dual view: model sees capped output, UI event carries the full raw text =====

    #[tokio::test]
    async fn tool_output_dual_view_truncates_for_model_keeps_raw_for_ui() {
        let long = "x".repeat(crate::run::MODEL_TOOL_OUTPUT_CAP + 500);
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("done"),
        ]));
        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok(
                "read_file",
                &long,
                Arc::new(Mutex::new(vec![])),
            )),
            text_config("s1", "", ToolPolicy::default()),
            None,
            allow_bridge(),
            vec![user_msg("read")],
        )
        .await;
        let messages = result.expect("run ok");

        // Model view: capped content with the truncation notice
        match &messages[2].content[0] {
            MessageContent::ToolResult {
                content,
                is_error: false,
                ..
            } => {
                let total = content.chars().count();
                assert!(
                    total < long.chars().count(),
                    "model view must be shorter than raw"
                );
                assert!(
                    content.contains("已截断") || content.contains("truncated"),
                    "model view should carry the truncation notice"
                );
            }
            other => panic!("预期 tool_result，实际: {other:?}"),
        }

        // UI view: ToolCallCompleted carries the full raw output
        let completed = events
            .iter()
            .find_map(|e| match &e.event {
                RunEvent::ToolCallCompleted {
                    raw_output,
                    tool_call_id,
                    ..
                } if tool_call_id == "t1" => raw_output.clone(),
                _ => None,
            })
            .expect("completed event should carry raw_output");
        assert_eq!(completed.chars().count(), long.chars().count());
        assert_eq!(completed, long);
    }

    #[tokio::test]
    async fn short_tool_output_has_no_raw_output_field() {
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("done"),
        ]));
        let (_, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok(
                "read_file",
                "短输出",
                Arc::new(Mutex::new(vec![])),
            )),
            text_config("s1", "", ToolPolicy::default()),
            None,
            allow_bridge(),
            vec![user_msg("read")],
        )
        .await;
        let json = serde_json::to_string(&events).unwrap();
        assert!(
            !json.contains("raw_output"),
            "未截断的输出不应携带 raw_output 字段"
        );
    }

    // ===== 1.5 Plan wiring =====

    fn update_plan_call(id: &str, steps: serde_json::Value) -> Delta {
        Delta::ToolCalls {
            calls: vec![astra_model::ToolCall {
                id: id.to_string(),
                call_id: None,
                name: "update_plan".into(),
                arguments: serde_json::json!({ "steps": steps }),
            }],
        }
    }

    #[tokio::test]
    async fn plan_updates_are_emitted_on_update_plan_tool_call() {
        let tracker = std::sync::Arc::new(astra_tools::plan_tools::PlanTracker::new());
        let plan_tool = astra_tools::plan_tools::UpdatePlanTool::new(tracker.clone());
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry =
            R::new()
                .register(plan_tool)
                .register(EchoTool::ok("read_file", "内容", log.clone()));

        let backend = Arc::new(MockBackend::new(vec![
            vec![update_plan_call(
                "t1",
                serde_json::json!([
                    {"id": "s1", "title": "解析需求", "state": "in_progress"},
                    {"id": "s2", "title": "生成文档", "state": "pending"}
                ]),
            )],
            vec![tool_call_delta("t2", "read_file")],
            vec![Delta::Text {
                text: "完成".into(),
            }],
        ]));

        let mut config = text_config("s1", "", ToolPolicy::default());
        config.plan_tracker = Some(tracker.clone());

        let (result, events) = run_execute(
            backend,
            registry,
            config,
            None,
            allow_bridge(),
            vec![user_msg("做计划然后读文件")],
        )
        .await;
        result.expect("应成功");

        // read_file does not touch the tracker → exactly 1 PlanUpdated, with the right content
        let plans: Vec<&astra_events::Plan> = events
            .iter()
            .filter_map(|e| match &e.event {
                RunEvent::PlanUpdated { plan } => Some(plan),
                _ => None,
            })
            .collect();
        assert_eq!(plans.len(), 1, "只有 update_plan 触发广播");
        assert_eq!(plans[0].steps.len(), 2);
        assert_eq!(
            plans[0].state_of("s1"),
            Some(astra_events::PlanStepState::InProgress)
        );

        // plan_updated comes before the subsequent work tool's started (the user sees progress before the tool)
        let plan_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::PlanUpdated { .. }))
            .unwrap();
        let work_started_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::ToolCallStarted { tool_call_id, .. } if tool_call_id == "t2"))
            .unwrap();
        assert!(
            plan_idx < work_started_idx,
            "plan_updated 应先于后续工具的 tool_call_started"
        );

        assert_sequence_contiguous(&events);
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
    }

    #[tokio::test]
    async fn plan_invalid_transition_returns_error_to_model_and_run_continues() {
        let tracker = std::sync::Arc::new(astra_tools::plan_tools::PlanTracker::new());
        let plan_tool = astra_tools::plan_tools::UpdatePlanTool::new(tracker.clone());
        let registry = R::new().register(plan_tool);

        let backend = Arc::new(MockBackend::new(vec![
            // First establish a legal state (new steps can only be pending/in_progress) and advance to completed
            vec![update_plan_call(
                "t1",
                serde_json::json!([{"id": "s1", "title": "A", "state": "in_progress"}]),
            )],
            vec![update_plan_call(
                "t1b",
                serde_json::json!([{"id": "s1", "title": "A", "state": "completed"}]),
            )],
            // completed → pending: rejected as forward-only
            vec![update_plan_call(
                "t2",
                serde_json::json!([{"id": "s1", "title": "A", "state": "pending"}]),
            )],
            vec![Delta::Text {
                text: "收到，继续".into(),
            }],
        ]));

        let mut config = text_config("s1", "", ToolPolicy::default());
        config.plan_tracker = Some(tracker.clone());

        let (result, events) = run_execute(
            backend,
            registry,
            config,
            None,
            allow_bridge(),
            vec![user_msg("推进计划")],
        )
        .await;
        result.expect("工具错误不中断 Run");

        // The invalid transition comes back to the model as a tool error
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_name, error, .. }
                if tool_name == "update_plan" && error.contains("forward-only")
        )));
        // Failed validations do not broadcast; the two legal submissions each produce one PlanUpdated
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(&e.event, RunEvent::PlanUpdated { .. }))
                .count(),
            2
        );
        assert_eq!(tracker.version(), 2, "失败提交不递增版本");
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
    }

    // ===== Skill v1 injection =====

    fn test_skill(id: &str, name: &str, required_tools: &[&str]) -> astra_skill::Skill {
        astra_skill::Skill {
            id: id.to_string(),
            version: "1".into(),
            name: name.to_string(),
            description: "测试技能描述".into(),
            instructions: "你是标书专家。先分析招标要求。".into(),
            triggers: vec![],
            required_tools: required_tools.iter().map(|s| s.to_string()).collect(),
            resources: vec![],
        }
    }

    // ===== Memory wiring (recall injection into the system prompt) =====

    /// Fake provider: records every (query, limit) pair and answers from a
    /// fixed script; `fail = true` turns every search into an error.
    struct FakeMemory {
        hits: Vec<String>,
        fail: bool,
        queries: std::sync::Mutex<Vec<(String, Option<crate::memory::MemoryScope>, usize)>>,
    }

    impl FakeMemory {
        fn new(hits: Vec<String>) -> Self {
            Self {
                hits,
                fail: false,
                queries: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn failing() -> Self {
            Self::new(Vec::new()).with_fail()
        }

        fn with_fail(mut self) -> Self {
            self.fail = true;
            self
        }

        fn queries(&self) -> Vec<(String, Option<crate::memory::MemoryScope>, usize)> {
            self.queries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }
    }

    #[async_trait]
    impl crate::memory::MemoryProvider for FakeMemory {
        async fn store(
            &self,
            mut entry: crate::memory::MemoryEntry,
        ) -> Result<crate::memory::MemoryEntry> {
            entry.id = "stored".into();
            Ok(entry)
        }

        async fn search(
            &self,
            query: &str,
            scope: Option<crate::memory::MemoryScope>,
            limit: usize,
        ) -> Result<Vec<crate::memory::MemoryEntry>> {
            self.queries
                .lock()
                .unwrap()
                .push((query.to_owned(), scope, limit));
            if self.fail {
                return Err(Error::Storage("recall backend down".into()));
            }
            Ok(self
                .hits
                .iter()
                .take(limit)
                .map(|content| crate::memory::MemoryEntry {
                    id: format!("m-{}", content.len()),
                    scope: crate::memory::MemoryScope::User,
                    content: content.clone(),
                    created_at: 0,
                    metadata: serde_json::Map::new(),
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn memory_hits_are_injected_into_system_prompt() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        let memory = Arc::new(FakeMemory::new(vec![
            "用户偏好深色主题".to_string(),
            "项目使用 Tauri".to_string(),
        ]));
        config.memory = Some(memory.clone());

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("帮我配一下主题")],
        )
        .await;
        result.expect("run ok");

        // Search keyed on the latest user input, scope-less, default limit.
        let queries = memory.queries();
        assert_eq!(queries.len(), 1);
        assert_eq!(queries[0].0, "帮我配一下主题");
        assert_eq!(queries[0].1, None);
        assert_eq!(queries[0].2, DEFAULT_MEMORY_RECALL_LIMIT);

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("你是通用助手"), "原 system prompt 在前");
            assert!(system.contains("REMEMBERED CONTEXT"));
            assert!(system.contains("- 用户偏好深色主题"));
            assert!(system.contains("- 项目使用 Tauri"));
        }
    }

    #[tokio::test]
    async fn memory_recall_limit_is_respected() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        let memory = Arc::new(FakeMemory::new(vec![
            "一".into(),
            "二".into(),
            "三".into(),
            "四".into(),
        ]));
        config.memory = Some(memory.clone());
        config.memory_recall_limit = 2;

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");

        assert_eq!(memory.queries()[0].2, 2);
        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        for system in &systems {
            assert!(system.contains("- 一"));
            assert!(system.contains("- 二"));
            assert!(!system.contains("- 三"), "limit 2 → 只注入两条");
        }
    }

    #[tokio::test]
    async fn no_memory_hits_keep_prompt_byte_identical() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        let expected = config.system_prompt.clone();
        config.memory = Some(Arc::new(FakeMemory::new(vec![])));

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert_eq!(*system, expected, "无命中 → 不加 section，逐字节一致");
        }
    }

    #[tokio::test]
    async fn memory_recall_failure_degrades_to_no_memory() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        let expected = config.system_prompt.clone();
        config.memory = Some(Arc::new(FakeMemory::failing()));

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        // Degrade path: the Run completes normally without memory.
        result.expect("run ok despite recall failure");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        for system in &systems {
            assert_eq!(*system, expected, "recall 失败 → 降级无记忆");
        }
    }

    #[tokio::test]
    async fn skill_and_memory_sections_coexist_in_order() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        config.active_skill = Some(test_skill("bid-writer", "投标文件助手", &[]));
        config.memory = Some(Arc::new(FakeMemory::new(vec![
            "用户偏好深色主题".to_string()
        ])));

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("写标书")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        for system in &systems {
            let skill = system.find("ACTIVE SKILL").expect("skill section");
            let memory = system.find("REMEMBERED CONTEXT").expect("memory section");
            assert!(skill < memory, "skill 在前，memory 追加在后");
        }
    }

    // ===== Skill v1 injection =====

    #[tokio::test]
    async fn active_skill_is_appended_to_system_prompt() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        config.active_skill = Some(test_skill("bid-writer", "投标文件助手", &[]));

        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("写标书")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("你是通用助手"), "原 system prompt 在前");
            assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
            assert!(system.contains("你是标书专家。先分析招标要求。"));
        }
    }

    #[tokio::test]
    async fn skill_with_missing_tools_is_not_activated() {
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", policy_all_deny());
        config.active_skill = Some(test_skill("pdf-only", "PDF 技能", &["pdf_reader"]));
        let expected = config.system_prompt.clone();

        let (result, _) = run_execute(
            backend.clone(),
            R::new(), // empty registry: pdf_reader not registered
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert_eq!(
                *system, expected,
                "依赖不满足 → 本次 Run 无技能，逐字节一致"
            );
        }
    }

    #[tokio::test]
    async fn skill_with_all_requirements_met_is_activated() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "内容", log);
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "", policy_all_deny());
        config.active_skill = Some(test_skill("r", "R", &["read_file"]));

        let (result, _) = run_execute(
            backend.clone(),
            R::new().register(tool),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(
            systems.iter().all(|s| s.contains("ACTIVE SKILL: R")),
            "依赖齐全 → 技能激活"
        );
    }

    #[tokio::test]
    async fn skill_e2e_load_resolve_inject() {
        // Capability closure: real directory → SkillRegistry::load →
        // resolve(keyword) → RunConfig.active_skill → system prompt
        let dir =
            std::env::temp_dir().join(format!("astra-runtime-skill-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let skill_dir = dir.join("bid-writer");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: 投标文件助手\ndescription: 自动生成投标文件\n---\n\n你是标书专家。先分析招标要求。",
        )
        .unwrap();
        std::fs::write(
            skill_dir.join("skill.yaml"),
            "id: bid-writer\nversion: \"1\"\ntriggers:\n  keywords:\n    - 招标\n    - 投标\nrequirements:\n  tools:\n    - read_file\n",
        )
        .unwrap();

        let out = astra_skill::SkillRegistry::load(&dir);
        assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
        let hit = out
            .registry
            .resolve("帮我制作一个投标文件")
            .expect("关键词应命中")
            .clone();

        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "内容", log);
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
        let mut config = text_config("s1", "你是通用助手", ToolPolicy::default());
        config.active_skill = Some(hit);

        let (result, _) = run_execute(
            backend.clone(),
            R::new().register(tool),
            config,
            None,
            deny_bridge(),
            vec![user_msg("帮我制作一个投标文件")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("你是通用助手"));
            assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
            assert!(system.contains("你是标书专家。先分析招标要求。"));
        }

        // No-hit input → resolve returns None, the caller does not set active_skill
        assert!(out.registry.resolve("今天天气怎么样").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ===== G-2: panic isolation + bad-args path =====

    #[tokio::test]
    async fn tool_panic_is_isolated_and_error_returned_to_model() {
        // bomb is not in the default whitelist; it needs an explicit allow to reach the panic point
        let policy = ToolPolicy {
            allowed_readonly: vec!["bomb".into()],
            confirm_tools: vec![],
        };
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "bomb")],
            text_turn("已处理错误，继续"),
        ]));
        let registry = R::new().register(PanicTool::new("bomb"));

        let (result, events) = run_execute(
            backend,
            registry,
            text_config("s1", "", policy),
            None,
            deny_bridge(),
            vec![user_msg("触发 panic")],
        )
        .await;

        // The Run is not punched through: the second turn completes normally
        let messages = result.expect("panic 不应击穿 Run");
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_name, error, .. }
                if tool_name == "bomb" && error.contains("boom: bomb")
        )));
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));

        // The panic message goes back to the model as a tool error (the last tool result is_error)
        let tool_result = messages
            .iter()
            .find_map(|m| match &m.content[0] {
                MessageContent::ToolResult {
                    content, is_error, ..
                } if *is_error => Some(content.clone()),
                _ => None,
            })
            .expect("应有 is_error 工具结果");
        assert!(tool_result.contains("boom: bomb"), "{tool_result}");
    }

    /// The schema does not constrain the inner structure (no required): bad
    /// arguments reach the tool interior, where the tool must fail gracefully
    /// instead of panicking (G-2 bad-JSON path)
    struct LooseSchemaTool;

    #[async_trait]
    impl astra_tools::tool::AgentTool for LooseSchemaTool {
        fn name(&self) -> &str {
            "read_file"
        }
        fn description(&self) -> &str {
            "宽松 schema 测试工具"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } }
            }) // no required: type errors/missing args both pass schema validation
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::Low
        }
        async fn call(
            &self,
            args: serde_json::Value,
            _ctx: &ToolContext,
        ) -> astra_error::Result<astra_tools::tool::ToolOutput> {
            // A real tool's internal defense: bad args → Err back to the model, no panic
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| astra_error::Error::tool("read_file", "缺少 path 参数"))?;
            Ok(astra_tools::tool::ToolOutput::from(format!("内容 {path}")))
        }
    }

    #[tokio::test]
    async fn tool_bad_json_args_fail_but_run_continues() {
        // Bad JSON reaches the tool directly: validate_args only checks required presence,
        // {"path":123} (type error) passes schema validation into the tool interior,
        // the tool returns Err → error back to the model → Run continues (no crash)
        let bad_call = Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "t1".into(),
                call_id: None,
                name: "read_file".into(),
                arguments: serde_json::json!({ "path": 123 }),
            }],
        };
        let backend = Arc::new(MockBackend::new(vec![
            vec![bad_call],
            text_turn("已处理坏参数，继续"),
        ]));
        let registry = R::new().register(LooseSchemaTool);

        let (result, events) = run_execute(
            backend,
            registry,
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("读取")],
        )
        .await;

        let messages = result.expect("坏参数不应击穿 Run");
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_name, error, .. }
                if tool_name == "read_file" && error.contains("缺少 path 参数")
        )));
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));

        let tool_result = messages
            .iter()
            .find_map(|m| match &m.content[0] {
                MessageContent::ToolResult {
                    content, is_error, ..
                } if *is_error => Some(content.clone()),
                _ => None,
            })
            .expect("应有 is_error 工具结果");
        assert!(tool_result.contains("缺少 path 参数"), "{tool_result}");
    }

    // ===== 1.6 ModelCapability guard =====

    /// Backend with default capability declaration (tool_call=false): a counter verifies it is never called
    struct NoToolBackend {
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl ModelBackend for NoToolBackend {
        async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::pin(futures::stream::empty::<Result<Delta>>()))
        }
    }

    #[tokio::test]
    async fn run_rejects_tools_when_backend_lacks_tool_call_capability() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry = R::new().register(EchoTool::ok("read_file", "x", log));
        let backend = Arc::new(NoToolBackend {
            calls: std::sync::atomic::AtomicUsize::new(0),
        });

        let (tx, mut rx) = tokio::sync::mpsc::channel(4096);
        let result = execute(
            backend.clone(),
            registry,
            text_config("s1", "", ToolPolicy::default()),
            None,
            allow_bridge(),
            vec![user_msg("读文件")],
            tx,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;

        assert!(result.is_err(), "无 tool_call 能力应拒绝启动");
        assert_eq!(
            backend.calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "守卫应快速失败，不发起模型请求"
        );
        let mut events = Vec::new();
        while let Some(env) = rx.recv().await {
            events.push(env);
        }
        assert!(
            events.iter().any(|e| matches!(&e.event, RunEvent::RunFailed { error } if error.contains("does not support tool calling"))),
            "应有 RunFailed 事件且错误可读"
        );
    }

    #[tokio::test]
    async fn unregistered_tool_fails_but_run_continues() {
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "不存在工具")],
            text_turn("收到错误"),
        ]));
        let registry = R::new(); // empty: no call is registered

        let (result, events) = run_execute(
            backend,
            registry,
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("调用")],
        )
        .await;

        let messages = result.expect("Run 不应中断");
        assert_eq!(messages.len(), 4);
        match &messages[2].content[0] {
            MessageContent::ToolResult {
                is_error, content, ..
            } => {
                assert!(*is_error);
                assert!(content.contains("Unregistered tool"));
            }
            other => panic!("预期 tool_result，实际: {other:?}"),
        }
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_name, .. } if tool_name == "不存在工具"
        )));
    }

    #[tokio::test]
    async fn tool_error_is_returned_to_model_not_abort_run() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::failing("read_file", "磁盘故障", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("已处理错误"),
        ]));

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("读取")],
        )
        .await;

        assert!(result.is_ok(), "工具失败不中断 Run");
        let messages = result.unwrap();
        match &messages[2].content[0] {
            MessageContent::ToolResult {
                content, is_error, ..
            } => {
                assert!(*is_error);
                assert!(content.contains("磁盘故障"), "错误文本应回传模型");
            }
            other => panic!("预期 tool_result，实际: {other:?}"),
        }
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { error, .. } if error.contains("磁盘故障")
        )));
    }

    #[tokio::test]
    async fn deny_policy_blocks_execution_without_confirm() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("write_file", "不应执行", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("好"),
        ]));

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("写")],
        )
        .await;

        assert!(result.is_ok());
        // The tool never executed
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "Deny 策略下不应执行"
        );
        // The failure event carries the policy-denial copy, and no PermissionRequested was emitted
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { error, .. } if error.contains("denied by the safety policy")
        )));
        assert!(!events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })));
    }

    #[tokio::test]
    async fn confirm_allow_executes_tool() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("write_file", "已写入", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("完成"),
        ]));

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", ToolPolicy::default()), // write_file = Confirm
            None,
            allow_bridge(),
            vec![user_msg("写")],
        )
        .await;

        assert!(result.is_ok());
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "批准后应执行"
        );
        // The confirmation flow events are complete: requested → decided(allow) → completed
        let requested_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1"))
            .expect("应有 PermissionRequested");
        let decided_idx = events
            .iter()
            .position(|e| {
                matches!(
                    &e.event,
                    RunEvent::PermissionDecided {
                        decision: Decision::Allow,
                        ..
                    }
                )
            })
            .expect("应有 PermissionDecided(Allow)");
        let completed_idx = events
            .iter()
            .position(|e| matches!(&e.event, RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"))
            .expect("应有 ToolCallCompleted");
        assert!(requested_idx < decided_idx && decided_idx < completed_idx);
    }

    #[tokio::test]
    async fn confirm_deny_blocks_execution() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("write_file", "不应执行", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("好"),
        ]));

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("写")],
        )
        .await;

        assert!(result.is_ok());
        assert!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "用户拒绝后不应执行"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { error, .. } if error.contains("user denied authorization")
        )));
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::PermissionDecided {
                decision: Decision::Deny,
                ..
            }
        )));
    }

    #[tokio::test]
    async fn cancelled_before_start_never_calls_backend() {
        let backend = Arc::new(MockBackend::new(vec![text_turn("不应到达")]));
        let token = tokio_util::sync::CancellationToken::new();
        token.cancel();

        let (result, events) = run_execute_with_cancel(
            backend,
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("你好")],
            token,
        )
        .await;

        assert!(matches!(result, Err(Error::Cancelled)));
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCancelled)),
            "应有 RunCancelled 事件"
        );
    }

    #[tokio::test]
    async fn cancel_mid_stream_stops_and_emits_event() {
        let backend: Arc<dyn ModelBackend> = Arc::new(HangingBackend);
        let token = tokio_util::sync::CancellationToken::new();
        let config = text_config("s1", "", policy_all_deny());
        let messages = vec![user_msg("写长文")];

        let (tx, mut rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            messages,
            tx,
            token.clone(),
        ));

        // Wait for the first delta event (HangingBackend emits 1 text delta then hangs)
        wait_until(
            || {
                rx.try_recv()
                    .ok()
                    .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                    .unwrap_or(false)
            },
            "等待首个文本增量",
        )
        .await;
        token.cancel();

        let result = runner.await.unwrap();
        assert!(matches!(result, Err(Error::Cancelled)));
        // Drain remaining events to confirm RunCancelled
        let mut cancelled = false;
        while let Some(e) = rx.recv().await {
            if matches!(e.event, RunEvent::RunCancelled) {
                cancelled = true;
            }
        }
        assert!(cancelled, "取消后应有 RunCancelled 终态事件");
    }

    #[tokio::test]
    async fn budget_exceeded_after_max_turns() {
        // Every turn returns a tool call → MaxTurnsExceeded after max_turns (explicit config, not the default)
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "ok", log.clone());
        let turn = vec![tool_call_delta("t", "read_file")];
        let backend = Arc::new(MockBackend::new(vec![turn; 30]));

        let mut cfg = text_config("s1", "", ToolPolicy::default());
        cfg.max_turns = 20;

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            cfg,
            None,
            deny_bridge(),
            vec![user_msg("循环")],
        )
        .await;

        match &result {
            Err(Error::MaxTurnsExceeded { max_turns }) => {
                assert_eq!(*max_turns, 20);
            }
            other => panic!("预期 MaxTurnsExceeded，实际: {other:?}"),
        }
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            20,
            "应恰好跑满 max_turns 轮"
        );
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunFailed { .. })));
    }

    #[tokio::test]
    async fn envelopes_carry_session_and_run_ids() {
        let backend = Arc::new(MockBackend::new(vec![text_turn("ok")]));
        let (result, events) = run_execute(
            backend,
            R::new(),
            text_config("sess-x", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(result.is_ok());
        for env in &events {
            assert_eq!(env.session_id, "sess-x");
            assert!(
                env.run_id.starts_with("run_"),
                "run_id 形如 run_*: {}",
                env.run_id
            );
        }
        // run_id is consistent within one Run
        let run_ids: std::collections::HashSet<_> =
            events.iter().map(|e| e.run_id.clone()).collect();
        assert_eq!(run_ids.len(), 1);
    }

    // ===== Image budget acceptance (MULTIMODAL.md §4/D8) =====

    /// Stub tool returning `images` inline pixel.png images.
    struct ImageTool {
        images: usize,
    }

    #[async_trait]
    impl AgentTool for ImageTool {
        fn name(&self) -> &str {
            "img_tool"
        }
        fn category(&self) -> astra_tools::manifest::ToolCategory {
            astra_tools::manifest::ToolCategory::Shell
        }
        fn risk(&self) -> astra_tools::manifest::ToolRisk {
            astra_tools::manifest::ToolRisk::Low
        }
        fn description(&self) -> &str {
            "test tool returning inline images"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }
        async fn call(&self, _args: serde_json::Value, _ctx: &ToolContext) -> Result<ToolOutput> {
            let pixel = astra_model::ImageContent::from_png(
                include_bytes!("../../../tests/fixtures/pixel.png"),
                1,
                1,
            )
            .unwrap();
            Ok(ToolOutput {
                content: "images ready".into(),
                artifacts: vec![],
                images: vec![pixel; self.images],
            })
        }
    }

    /// MockBackend with vision declared (image tests need it).
    struct VisionBackend(MockBackend);

    #[async_trait]
    impl ModelBackend for VisionBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability {
                tool_call: true,
                vision: true,
                ..Default::default()
            }
        }
        async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
            self.0.stream_completion(req).await
        }
    }

    fn user_images_msg(text: &str, images: usize) -> ChatMessage {
        let pixel = astra_model::ImageContent::from_png(
            include_bytes!("../../../tests/fixtures/pixel.png"),
            1,
            1,
        )
        .unwrap();
        ChatMessage {
            role: Role::User,
            content: std::iter::once(MessageContent::text(text))
                .chain((0..images).map(|_| MessageContent::Image {
                    image: pixel.clone(),
                }))
                .collect(),
        }
    }

    fn tool_image_count(messages: &[ChatMessage]) -> usize {
        messages
            .iter()
            .map(|m| {
                m.content
                    .iter()
                    .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
                    .count()
            })
            .sum()
    }

    fn image_policy() -> ToolPolicy {
        let mut policy = ToolPolicy::default();
        policy.allowed_readonly.push("img_tool".into());
        policy
    }

    #[tokio::test]
    async fn overbudget_tool_images_never_fail_the_tool_and_stay_reported() {
        // User already carries 4 images (whole budget): the tool's images
        // are not attached, the tool result stays successful, and the text
        // reports the rejection explicitly. Artifacts are unaffected.
        let backend = Arc::new(VisionBackend(MockBackend::new(vec![
            vec![tool_call_delta("t1", "img_tool")],
            text_turn("收到"),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(ImageTool { images: 4 }),
            text_config("s1", "", image_policy()),
            None,
            allow_bridge(),
            vec![user_images_msg("看看这些", 4)],
        )
        .await;

        let messages = result.expect("run must succeed: over-budget inline must not fail the tool");
        let tool_message = &messages[2];
        let attached = tool_message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        assert_eq!(attached, 0, "nothing fits the budget; nothing attached");
        let notice = tool_message
            .content
            .iter()
            .find_map(|p| match p {
                MessageContent::ToolResult { content, .. } => Some(content.clone()),
                _ => None,
            })
            .expect("tool result present");
        assert!(
            notice.contains("not attached to this reply"),
            "explicit rejection notice: {notice}"
        );
        assert!(notice.contains("user-provided images keep priority"));
        // The turn completes normally with a final answer.
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_name, .. } if tool_name == "img_tool"
        )));
        assert!(!events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::ToolCallFailed { .. })));
    }

    #[tokio::test]
    async fn fresh_on_demand_images_enter_context_despite_full_history_budget() {
        // Turn 1 attaches 4 images. Turn 2's on-demand tool call returns 4
        // more: history keeps every persisted ToolImage (R7), while each
        // request view stays within budget — the oldest history images
        // yield in the view only (select_image_view), never in storage.
        let backend = Arc::new(VisionBackend(MockBackend::new(vec![
            vec![tool_call_delta("t1", "img_tool")],
            vec![tool_call_delta("t2", "img_tool")],
            text_turn("按需加载完成"),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(ImageTool { images: 4 }),
            text_config("s1", "", image_policy()),
            None,
            allow_bridge(),
            vec![user_msg("生成")],
        )
        .await;

        let messages = result.expect("run succeeds");
        assert_eq!(
            tool_image_count(&messages),
            8,
            "history keeps every persisted ToolImage (4 + 4 on demand)"
        );
        assert!(events
            .iter()
            .all(|e| !matches!(&e.event, RunEvent::ToolCallFailed { .. })));
    }

    #[tokio::test]
    async fn tool_images_within_budget_are_attached_and_persisted() {
        // Happy path: 2 images fit → both attached to the tool result
        // message and persisted as first-class chat content.
        let backend = Arc::new(VisionBackend(MockBackend::new(vec![
            vec![tool_call_delta("t1", "img_tool")],
            text_turn("完成"),
        ])));
        let (result, events) = run_execute(
            backend,
            R::new().register(ImageTool { images: 2 }),
            text_config("s1", "", image_policy()),
            None,
            allow_bridge(),
            vec![user_msg("生成两张")],
        )
        .await;

        let messages = result.expect("run succeeds");
        let attached = messages[2]
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        assert_eq!(attached, 2, "both images attached");
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_name, .. } if tool_name == "img_tool"
        )));
    }

    #[tokio::test]
    async fn multiple_tool_calls_in_one_turn_execute_sequentially() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "ok", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "read_file"),
                tool_call_delta("t2", "read_file"),
            ],
            text_turn("都完成了"),
        ]));

        let (result, events) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("两次读取")],
        )
        .await;

        let messages = result.expect("应成功");
        // assistant(2 tool_use) → user(result t1) → user(result t2) → assistant(text)
        assert_eq!(messages.len(), 5);
        assert_eq!(
            messages[1].content.len(),
            2,
            "两个 tool_use 同属一条助手消息"
        );
        match &messages[2].content[0] {
            MessageContent::ToolResult { call_id, .. } => assert_eq!(call_id, "t1"),
            other => panic!("预期 tool_result，实际: {other:?}"),
        }
        match &messages[3].content[0] {
            MessageContent::ToolResult { call_id, .. } => assert_eq!(call_id, "t2"),
            other => panic!("预期 tool_result，实际: {other:?}"),
        }
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            2
        );
        // Both started events exist
        let started: Vec<_> = events
            .iter()
            .filter_map(|e| match &e.event {
                RunEvent::ToolCallStarted { tool_call_id, .. } => Some(tool_call_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(started, vec!["t1".to_string(), "t2".to_string()]);
    }

    #[tokio::test]
    async fn assistant_turn_text_before_tool_use_is_preserved() {
        // The model speaks first, then calls a tool: the text block and tool_use share the assistant message
        let log = Arc::new(Mutex::new(Vec::new()));
        let tool = EchoTool::ok("read_file", "ok", log.clone());
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                Delta::Text {
                    text: "让我先看看文件".into(),
                },
                tool_call_delta("t1", "read_file"),
            ],
            text_turn("完成"),
        ]));

        let (result, _) = run_execute(
            backend,
            R::new().register(tool),
            text_config("s1", "", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("读")],
        )
        .await;

        let messages = result.expect("应成功");
        assert_eq!(messages[1].content.len(), 2);
        assert!(
            matches!(&messages[1].content[0], MessageContent::Text { text } if text == "让我先看看文件")
        );
        assert!(matches!(
            &messages[1].content[1],
            MessageContent::ToolUse { .. }
        ));
    }

    #[tokio::test]
    async fn backend_error_propagates_as_run_failed() {
        struct FailingBackend;
        #[async_trait]
        impl ModelBackend for FailingBackend {
            async fn stream_completion(
                &self,
                _req: ModelRequest,
            ) -> astra_error::Result<DeltaStream> {
                Err(Error::Model("网关 502".into()))
            }
        }

        let (result, events) = run_execute(
            Arc::new(FailingBackend),
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;

        match &result {
            Err(Error::Model(m)) => assert!(m.contains("502")),
            other => panic!("预期 Model 错误，实际: {other:?}"),
        }
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("502")
        )));
    }

    #[tokio::test]
    async fn mid_stream_error_yields_run_failed() {
        struct ErrMidStream;
        #[async_trait]
        impl ModelBackend for ErrMidStream {
            async fn stream_completion(
                &self,
                _req: ModelRequest,
            ) -> astra_error::Result<DeltaStream> {
                let stream = futures::stream::iter(vec![
                    Ok(Delta::Text {
                        text: "开头".into(),
                    }),
                    Err(Error::Model("流中断".into())),
                ]);
                Ok(Box::pin(stream))
            }
        }

        let (result, events) = run_execute(
            Arc::new(ErrMidStream),
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;

        match &result {
            Err(Error::Model(m)) => assert!(m.contains("流中断"), "实际错误: {m}"),
            other => panic!("期望 Err(Error::Model(\"流中断\"))，实际为 {other:?}"),
        }
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunFailed { .. })));
    }

    // ===== usage_updated (Feature: usage event) =====

    #[tokio::test]
    async fn usage_event_emitted_when_backend_reports_usage() {
        let usage = astra_model::TokenUsage {
            prompt_tokens: Some(100),
            completion_tokens: Some(20),
            total_tokens: Some(120),
            ..Default::default()
        };
        let backend = Arc::new(MockBackend::new(vec![vec![
            Delta::Usage { usage },
            Delta::Text {
                text: "你好".into(),
            },
        ]]));
        let mut config = text_config("s1", "", policy_all_deny());
        config.auto_compact_tokens = Some(60_000);

        let (_result, events) = run_execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;

        let env = events
            .iter()
            .find(|e| matches!(e.event, RunEvent::UsageUpdated { .. }))
            .expect("后端回传 usage 时必须发出 usage_updated");
        // JSON shape (consumer contract): usage data passed through as-is + max_tokens = budget
        let v = serde_json::to_value(env).unwrap();
        assert_eq!(v["type"], "usage_updated");
        assert_eq!(v["input_tokens"], 100);
        assert_eq!(v["output_tokens"], 20);
        assert_eq!(v["total_tokens"], 120);
        assert_eq!(v["max_tokens"], 60_000);
    }

    #[tokio::test]
    async fn no_usage_event_when_backend_reports_none() {
        // The gateway did not report usage (include_usage unsupported/ignored) → no event emitted
        let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
        let (_result, events) = run_execute(
            backend,
            R::new(),
            text_config("s1", "", policy_all_deny()),
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(
            !events
                .iter()
                .any(|e| matches!(e.event, RunEvent::UsageUpdated { .. })),
            "无 usage 时不得发事件（不估算不补齐）"
        );
    }

    #[tokio::test]
    async fn usage_event_carries_each_turn_of_tool_loop() {
        // Tool loop: each model request that yields usage emits one event (two turns → two events)
        let usage = |out: u64| astra_model::TokenUsage {
            prompt_tokens: Some(10),
            completion_tokens: Some(out),
            total_tokens: Some(10 + out),
            ..Default::default()
        };
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "echo"),
                Delta::Usage { usage: usage(5) },
            ],
            vec![
                Delta::Usage { usage: usage(7) },
                Delta::Text {
                    text: "完成".into(),
                },
            ],
        ]));
        let log = Arc::new(Mutex::new(vec![]));
        let registry = R::new().register(EchoTool::ok("echo", "ok", log));
        let mut config = text_config("s1", "", policy_all_deny());
        config.policy.allowed_readonly = vec!["echo".into()];
        config.auto_compact_tokens = Some(60_000);

        let (_result, events) = run_execute(
            backend,
            registry,
            config,
            None,
            allow_bridge(),
            vec![user_msg("hi")],
        )
        .await;

        let usages: Vec<_> = events
            .iter()
            .filter_map(|e| match &e.event {
                RunEvent::UsageUpdated { output_tokens, .. } => Some(*output_tokens),
                _ => None,
            })
            .collect();
        assert_eq!(usages, vec![Some(5), Some(7)], "每轮各发一次");
    }

    // ===== Execution Record v1 =====

    use crate::execution_record::{
        ExecutionRecorder, InMemoryExecutionRecorder, RunRecord, RunRecordOutcome,
    };

    fn recorder_with_config(config: &mut RunConfig) -> Arc<InMemoryExecutionRecorder> {
        let recorder = Arc::new(InMemoryExecutionRecorder::default());
        config.execution_recorder = Some(recorder.clone());
        recorder
    }

    #[tokio::test]
    async fn record_basic_run() {
        let mut config = text_config("s1", "", policy_all_deny());
        let recorder = recorder_with_config(&mut config);
        config.thread_id = Some("t-1".to_string());
        let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
        let (result, events) = run_execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(result.is_ok());
        let run_id = events[0].run_id.clone();
        let records = recorder.records();
        assert_eq!(records.len(), 1, "同 run_id 的终态交付应替换 Running 快照");
        let record = &records[0];
        assert_eq!(record.run_id, run_id, "run_id 与事件流一致");
        assert_eq!(record.session_id, "s1");
        assert_eq!(record.thread_id.as_deref(), Some("t-1"));
        assert!(matches!(record.outcome, RunRecordOutcome::Completed));
        assert!(record.complete, "无截断时记录完整");
        let ended = record.ended_at.expect("终态记录有结束时间");
        assert!(ended >= record.started_at);
        assert_eq!(record.model_requests, 1);
        assert!(record.tool_calls.is_empty());
        assert!(record.error_summary.is_none());
    }

    #[tokio::test]
    async fn record_cancelled_run() {
        let mut config = text_config("s1", "", policy_all_deny());
        let recorder = recorder_with_config(&mut config);
        let backend: Arc<dyn ModelBackend> = Arc::new(HangingBackend);
        let token = tokio_util::sync::CancellationToken::new();
        let (tx, mut rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("写长文")],
            tx,
            token.clone(),
        ));
        wait_until(
            || {
                rx.try_recv()
                    .ok()
                    .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                    .unwrap_or(false)
            },
            "等待首个文本增量",
        )
        .await;
        token.cancel();
        let result = runner.await.unwrap();
        assert!(matches!(result, Err(Error::Cancelled)));
        let records = recorder.records();
        assert_eq!(records.len(), 1);
        assert!(matches!(records[0].outcome, RunRecordOutcome::Cancelled));
        assert!(records[0].error_summary.is_none(), "取消不是错误");
        assert!(records[0].ended_at.is_some());
    }

    #[tokio::test]
    async fn record_failed_run() {
        struct FailingBackend;
        #[async_trait]
        impl ModelBackend for FailingBackend {
            async fn stream_completion(
                &self,
                _req: ModelRequest,
            ) -> astra_error::Result<DeltaStream> {
                Err(Error::Model("网关 502".into()))
            }
        }
        let mut config = text_config("s1", "", policy_all_deny());
        let recorder = recorder_with_config(&mut config);
        let (result, _) = run_execute(
            Arc::new(FailingBackend),
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(matches!(result, Err(Error::Model(_))));
        let records = recorder.records();
        assert_eq!(records.len(), 1);
        assert!(matches!(records[0].outcome, RunRecordOutcome::Failed));
        assert!(
            records[0]
                .error_summary
                .as_deref()
                .is_some_and(|e| e.contains("502")),
            "失败原因摘要与 RunFailed 事件同源: {:?}",
            records[0].error_summary
        );
    }

    #[tokio::test]
    async fn record_tool_timing() {
        let mut config = text_config("s1", "", ToolPolicy::default());
        let recorder = recorder_with_config(&mut config);
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("完成"),
        ]));
        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok("read_file", "ok", log)),
            config,
            None,
            allow_bridge(),
            vec![user_msg("读")],
        )
        .await;
        assert!(result.is_ok());
        let record = recorder.latest().expect("终态记录已交付");
        assert!(matches!(record.outcome, RunRecordOutcome::Completed));
        assert_eq!(record.model_requests, 2, "工具循环两轮");
        assert_eq!(record.tool_calls.len(), 1);
        let call = &record.tool_calls[0];
        assert_eq!(call.call_id, "t1");
        assert_eq!(call.tool_name, "read_file");
        assert!(call.success);
        assert_eq!(call.result_summary.as_deref(), Some("ok"));
        assert!(call.error_summary.is_none());
        assert!(call.started_at > 0);
        // MockBackend returns instantly: the duration should be a small millisecond value
        // (non-negative means timing works; we additionally assert it is far below the
        // stream idle timeout to guard against misreading the unit as seconds)
        assert!(call.duration_ms < 120_000);
    }

    #[tokio::test]
    async fn record_tool_failures_recorded() {
        // Both paths — unregistered tool and execution failure — should be recorded as unsuccessful
        let mut config = text_config("s1", "", ToolPolicy::default());
        let recorder = recorder_with_config(&mut config);
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "no_such_tool")],
            vec![tool_call_delta("t2", "read_file")],
            text_turn("完成"),
        ]));
        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::failing("read_file", "boom", log)),
            config,
            None,
            allow_bridge(),
            vec![user_msg("读")],
        )
        .await;
        assert!(result.is_ok(), "工具失败不中断 Run");
        let record = recorder.latest().unwrap();
        assert_eq!(record.tool_calls.len(), 2);
        assert_eq!(record.tool_calls[0].tool_name, "no_such_tool");
        assert!(!record.tool_calls[0].success);
        assert!(record.tool_calls[0].error_summary.is_some());
        assert_eq!(record.tool_calls[1].tool_name, "read_file");
        assert!(!record.tool_calls[1].success);
        assert!(record.tool_calls[1].error_summary.is_some());
    }

    #[tokio::test]
    async fn record_artifact_refs() {
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.confirm_tools = vec!["fake_artifact".into()];
        let recorder = recorder_with_config(&mut config);
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "fake_artifact")],
            text_turn("done"),
        ]));
        let (_, events) = run_execute(
            backend,
            R::new().register(FakeArtifactProducerTool::new("fake_artifact")),
            config,
            None,
            allow_bridge(),
            vec![user_msg("做")],
        )
        .await;
        let artifact_id = events
            .iter()
            .find_map(|e| match &e.event {
                RunEvent::ToolCallCompleted { artifacts, .. } => {
                    artifacts.first().map(|a| a.id.clone())
                }
                _ => None,
            })
            .expect("事件应携带 artifact");
        let record = recorder.latest().unwrap();
        assert_eq!(record.artifact_ids, vec![artifact_id]);
        assert!(record.tool_calls[0].artifact_ids == record.artifact_ids);
        assert!(record.complete);
    }

    #[tokio::test]
    async fn record_usage_accumulated() {
        let usage = |out: u64| astra_model::TokenUsage {
            prompt_tokens: Some(10),
            completion_tokens: Some(out),
            total_tokens: Some(10 + out),
            ..Default::default()
        };
        let mut config = text_config("s1", "", policy_all_deny());
        let recorder = recorder_with_config(&mut config);
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "echo"),
                Delta::Usage { usage: usage(5) },
            ],
            vec![
                Delta::Usage { usage: usage(7) },
                Delta::Text {
                    text: "完成".into(),
                },
            ],
        ]));
        let log = Arc::new(Mutex::new(vec![]));
        let mut policy = policy_all_deny();
        policy.allowed_readonly = vec!["echo".into()];
        config.policy = policy;
        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok("echo", "ok", log)),
            config,
            None,
            allow_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(result.is_ok());
        let record = recorder.latest().unwrap();
        assert_eq!(record.model_requests, 2);
        assert_eq!(record.input_tokens, 20, "两轮 usage 累计");
        assert_eq!(record.output_tokens, 12);
        assert_eq!(record.total_tokens, 32);
        assert!(record.model_duration_ms < 120_000, "模型耗时已计入");
    }

    #[tokio::test]
    async fn record_redacted_no_prompt_content() {
        let mut config = text_config("s1", "绝密系统提示TOPSECRET-SYS", ToolPolicy::default());
        let recorder = recorder_with_config(&mut config);
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_args(
                "t1",
                "read_file",
                serde_json::json!({"path": "绝密路径TOPSECRET-PATH.txt"}),
            )],
            text_turn("完成"),
        ]));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok("read_file", "ok", log)),
            config,
            None,
            allow_bridge(),
            vec![user_msg("绝密用户输入TOPSECRET-USER")],
        )
        .await;
        assert!(result.is_ok());
        let record = recorder.latest().unwrap();
        let json = serde_json::to_string(&record).unwrap();
        assert!(!json.contains("TOPSECRET-USER"), "不保存 prompt 原文");
        assert!(!json.contains("TOPSECRET-PATH"), "不保存工具参数");
        assert!(!json.contains("TOPSECRET-SYS"), "不保存系统提示");
        assert_eq!(
            record.tool_calls[0].result_summary.as_deref(),
            Some("ok"),
            "只保存与事件同源的有界摘要"
        );
    }

    #[tokio::test]
    async fn record_failure_does_not_break_run() {
        struct PanickingRecorder;
        impl ExecutionRecorder for PanickingRecorder {
            fn on_run_record(&self, _record: &RunRecord) {
                panic!("recorder boom");
            }
        }
        let mut config = text_config("s1", "", policy_all_deny());
        config.execution_recorder = Some(Arc::new(PanickingRecorder));
        let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
        let (result, events) = run_execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        assert!(result.is_ok(), "sink panic 不得阻断 Run");
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })),
            "事件流不受记录失败影响"
        );
    }

    // ===== Tool-call budget (RunConfig::max_tool_calls) =====

    #[tokio::test]
    async fn max_tool_calls_allows_exact_limit() {
        let log = Arc::new(Mutex::new(Vec::new()));
        // Turn 1: three tool calls (within limit = 3); turn 2: plain text ends the run
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "echo"),
                tool_call_delta("t2", "echo"),
                tool_call_delta("t3", "echo"),
            ],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("echo".into());
        config.max_tool_calls = Some(3);

        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok("echo", "ok", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
        )
        .await;

        assert!(result.is_ok(), "exactly-at-limit must still succeed");
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            3
        );
    }

    #[tokio::test]
    async fn max_tool_calls_stops_before_next_tool() {
        let log = Arc::new(Mutex::new(Vec::new()));
        // Turn 1: three calls (exhausts limit = 3); turn 2 would call more but the run must fail before executing
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "echo"),
                tool_call_delta("t2", "echo"),
                tool_call_delta("t3", "echo"),
            ],
            vec![tool_call_delta("t4", "echo")],
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("echo".into());
        config.max_tool_calls = Some(3);

        let (result, events) = run_execute(
            backend,
            R::new().register(EchoTool::ok("echo", "ok", log.clone())),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
        )
        .await;

        assert!(
            matches!(
                result,
                Err(Error::MaxToolCallsExceeded { max_tool_calls: 3 })
            ),
            "the 4th execution must fail with the structured limit error"
        );
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            3,
            "only 3 tools actually ran"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("tool-call budget")
        )));
    }

    #[tokio::test]
    async fn permission_denied_does_not_consume_tool_budget() {
        let log = Arc::new(Mutex::new(Vec::new()));
        // Turn 1: one call denied by the bridge (must NOT consume budget); turn 2: one call allowed and executed
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "echo")],
            vec![tool_call_delta("t2", "echo")],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        // confirm-class so every call routes through the bridge: the first
        // is denied there, the second allowed
        config.policy.confirm_tools.push("echo".into());
        config.max_tool_calls = Some(1);

        // First call denied, second allowed: the bridge flips after the first decision
        struct DenyOnceBridge(AtomicUsize);
        #[async_trait]
        impl astra_permission::PermissionBridge for DenyOnceBridge {
            async fn request(
                &self,
                _req: astra_permission::PermissionRequest,
            ) -> astra_permission::Decision {
                if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                    astra_permission::Decision::Deny
                } else {
                    astra_permission::Decision::Allow
                }
            }
        }

        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok("echo", "ok", log.clone())),
            config,
            None,
            Arc::new(DenyOnceBridge(AtomicUsize::new(0))),
            vec![user_msg("执行")],
        )
        .await;

        assert!(result.is_ok());
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "the denied call must not consume the budget; the allowed call executes"
        );
    }

    #[tokio::test]
    async fn cancel_wins_over_tool_limit() {
        let log = Arc::new(Mutex::new(Vec::new()));
        // Limit already exhausted (limit 0) AND the token pre-cancelled:
        // the cancel check runs first, so the outcome is Cancelled, not the limit error
        let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "echo")]]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("echo".into());
        config.max_tool_calls = Some(0);
        let token = tokio_util::sync::CancellationToken::new();
        token.cancel();

        let (result, events) = run_execute_with_cancel(
            backend,
            R::new().register(EchoTool::ok("echo", "ok", log)),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
            token,
        )
        .await;

        assert!(matches!(result, Err(Error::Cancelled)));
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCancelled)),
            "cancel takes precedence over the tool limit"
        );
    }
    // ===== Whole-run deadline (RunConfig::max_runtime) =====

    /// Tool that sleeps before answering; logs each completed call like EchoTool
    struct SlowTool {
        name: String,
        sleep_ms: u64,
        log: Arc<Mutex<Vec<String>>>,
    }
    #[async_trait]
    impl AgentTool for SlowTool {
        fn name(&self) -> &str {
            &self.name
        }
        fn description(&self) -> &str {
            "test slow tool"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object", "properties": {} })
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::Low
        }
        async fn call(&self, _args: serde_json::Value, ctx: &ToolContext) -> Result<ToolOutput> {
            // A well-behaved tool wakes up on cancellation, like the real
            // shell tool does; the runtime timeout is the backstop either way
            tokio::select! {
                _ = ctx.cancelled.cancelled() => Err(Error::Cancelled),
                _ = tokio::time::sleep(std::time::Duration::from_millis(self.sleep_ms)) => {
                    self.log.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push("called".into());
                    Ok(ToolOutput::from("slow done".to_string()))
                }
            }
        }
    }

    #[tokio::test]
    async fn max_runtime_stops_run_at_deadline() {
        // Deadline (200ms) fires while SlowTool (10s) executes; the runtime
        // aborts the tool and fails the run with the structured error
        let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "slow")]]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("slow".into());
        config.max_runtime = Some(std::time::Duration::from_millis(200));

        let started = std::time::Instant::now();
        let (result, events) = run_execute(
            backend,
            R::new().register(SlowTool {
                name: "slow".into(),
                sleep_ms: 10_000,
                log: Arc::new(Mutex::new(Vec::new())),
            }),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
        )
        .await;

        assert!(
            matches!(
                result,
                Err(Error::RunDeadlineExceeded {
                    max_runtime_secs: 0
                })
            ),
            "deadline expiry must produce the structured error"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "the run must not wait for the slow tool to finish"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("deadline exceeded")
        )));
    }

    #[tokio::test]
    async fn expired_deadline_prevents_model_request() {
        // Deadline elapses during turn 1's stream; turn 2 must never start
        struct OneDeltaThenHang;
        #[async_trait]
        impl ModelBackend for OneDeltaThenHang {
            fn capabilities(&self) -> astra_model::ModelCapability {
                astra_model::ModelCapability {
                    tool_call: true,
                    ..Default::default()
                }
            }
            async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
                let stream = futures::stream::once(async {
                    Ok::<Delta, Error>(Delta::Text {
                        text: "slow stream".into(),
                    })
                })
                .chain(futures::stream::pending::<Result<Delta>>());
                Ok(Box::pin(stream))
            }
        }

        let backend = Arc::new(OneDeltaThenHang);
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.max_runtime = Some(std::time::Duration::from_millis(150));

        let (result, events) = run_execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("你好")],
        )
        .await;

        assert!(matches!(result, Err(Error::RunDeadlineExceeded { .. })));
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("deadline exceeded")
        )));
    }

    #[tokio::test]
    async fn expired_deadline_aborts_tool_and_blocks_next() {
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        // Tool 1 (sleep 100ms) completes inside the 150ms deadline (logged);
        // tool 2 starts before the deadline but its execution is aborted by
        // the runtime at the deadline — it never logs — and the next model
        // request is never started
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "slow")],
            vec![tool_call_delta("t2", "slow")],
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("slow".into());
        config.max_runtime = Some(std::time::Duration::from_millis(150));

        let (result, events) = run_execute(
            backend,
            R::new().register(SlowTool {
                name: "slow".into(),
                sleep_ms: 100,
                log: log.clone(),
            }),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
        )
        .await;

        assert!(matches!(result, Err(Error::RunDeadlineExceeded { .. })));
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "tool 1 completes within the budget; tool 2 is aborted before logging"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("deadline exceeded")
        )));
    }

    #[tokio::test]
    async fn cancel_wins_over_timeout() {
        // Deadline fires during a hung stream AND the user cancels at the
        // same moment: cancellation takes precedence (biased select, cancel
        // polled first)
        let backend = Arc::new(HangingBackend);
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.max_runtime = Some(std::time::Duration::from_millis(50));
        let token = tokio_util::sync::CancellationToken::new();

        let (tx, mut rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute(
            backend,
            R::new(),
            config,
            None,
            deny_bridge(),
            vec![user_msg("你好")],
            tx,
            token.clone(),
        ));
        wait_until(
            || {
                rx.try_recv()
                    .ok()
                    .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                    .unwrap_or(false)
            },
            "等待首个文本增量",
        )
        .await;
        token.cancel();

        let result = runner.await.unwrap();
        assert!(matches!(result, Err(Error::Cancelled)));
    }

    #[tokio::test]
    async fn tool_context_exposes_remaining_time() {
        // ToolContext helpers: remaining_time counts down to the deadline;
        // is_expired flips; no deadline → None / false
        let token = tokio_util::sync::CancellationToken::new();
        let mk = |deadline: Option<tokio::time::Instant>| ToolContext {
            project_root: None,
            bridge: Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: token.clone(),
            deadline,
            run_id: None,
            tool_call_id: None,
        };

        let ctx = mk(Some(
            tokio::time::Instant::now() + std::time::Duration::from_secs(10),
        ));
        let remaining = ctx.remaining_time().unwrap();
        assert!(remaining <= std::time::Duration::from_secs(10));
        assert!(remaining > std::time::Duration::from_secs(9));
        assert!(!ctx.is_expired());

        let ctx = mk(Some(
            tokio::time::Instant::now() - std::time::Duration::from_secs(1),
        ));
        assert_eq!(ctx.remaining_time(), None, "expired maps to None");
        assert!(ctx.is_expired());

        let ctx = mk(None);
        assert_eq!(ctx.remaining_time(), None);
        assert!(!ctx.is_expired());
    }

    /// Tool that ignores `ctx.cancelled` entirely and never completes —
    /// proves the runtime aborts it from the outside when the run is
    /// cancelled (mirrors e.g. a pandoc subprocess without its own
    /// cancellation wiring)
    struct HungTool {
        log: Arc<Mutex<Vec<String>>>,
    }
    #[async_trait]
    impl AgentTool for HungTool {
        fn name(&self) -> &str {
            "hung"
        }
        fn description(&self) -> &str {
            "test hung tool"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object", "properties": {} })
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::Low
        }
        async fn call(&self, _args: serde_json::Value, _ctx: &ToolContext) -> Result<ToolOutput> {
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push("started".into());
            std::future::pending::<()>().await;
            unreachable!("pending never resolves")
        }
    }

    #[tokio::test]
    async fn cancel_during_tool_aborts_ignorant_tool() {
        // The tool never checks the token and never returns: the runtime
        // must abort it from the outside and tear the run down as
        // Cancelled (bounded wait — an unbounded hang means the tool
        // task leaked past the cancelled run)
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "hung")]]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("hung".into());
        let token = tokio_util::sync::CancellationToken::new();

        let (tx, _rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute(
            backend,
            R::new().register(HungTool { log: log.clone() }),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
            tx,
            token.clone(),
        ));
        wait_until(
            || {
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .last()
                    .map(String::as_str)
                    == Some("started")
            },
            "等待工具进入挂起",
        )
        .await;
        token.cancel();

        let result = tokio::time::timeout(std::time::Duration::from_secs(5), runner)
            .await
            .expect("run must return after cancellation, not hang on the hung tool")
            .unwrap();
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "the tool never completed; it was aborted"
        );
    }

    #[tokio::test]
    async fn graceful_tool_cancel_is_tool_failure_then_run_cancel() {
        // A well-behaved tool that observes the token and exits on its own
        // surfaces as an ordinary tool failure; the run unwinds at the
        // next checkpoint with RunCancelled (existing semantics preserved)
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "slow")],
            vec![tool_call_delta("t2-never", "slow")],
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("slow".into());
        let token = tokio_util::sync::CancellationToken::new();

        let (tx, mut rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute(
            backend,
            R::new().register(SlowTool {
                name: "slow".into(),
                sleep_ms: 60_000,
                log: log.clone(),
            }),
            config,
            None,
            allow_bridge(),
            vec![user_msg("执行")],
            tx,
            token.clone(),
        ));
        // Cancel while the (graceful) tool is still sleeping
        wait_until(
            || {
                matches!(
                    rx.try_recv().ok().map(|e| e.event),
                    Some(RunEvent::StatusChanged { .. })
                )
            },
            "等待进入工具执行阶段",
        )
        .await;
        token.cancel();

        let result = tokio::time::timeout(std::time::Duration::from_secs(5), runner)
            .await
            .expect("run must unwind after the tool observes cancellation")
            .unwrap();
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            0,
            "tool saw the token, never completed"
        );
    }
}

// ===== Context auto-compaction =====
mod compaction_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_tools::tool::ToolRegistry as R;

    fn msg(role: Role, text: &str) -> ChatMessage {
        ChatMessage {
            role,
            content: vec![MessageContent::text(text)],
        }
    }

    // ----- estimate_tokens -----

    #[test]
    fn estimate_tokens_cjk_counts_one_per_char() {
        // 5 CJK chars + 1 fullwidth punctuation ≈ 6 tokens
        let msgs = vec![msg(Role::User, "你好世界呀！")];
        assert_eq!(estimate_tokens(&msgs), 6);
    }

    #[test]
    fn estimate_tokens_ascii_counts_one_per_four_bytes() {
        let msgs = vec![msg(Role::User, "abcdefgh")]; // 8 bytes → 2 tokens
        assert_eq!(estimate_tokens(&msgs), 2);
    }

    #[test]
    fn estimate_tokens_counts_tool_result_and_tool_use() {
        let call_id = "c1";
        let mut messages = vec![
            msg(Role::User, "读取文件"),
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::ToolUse {
                    call: ToolCall {
                        id: call_id.into(),
                        call_id: None,
                        name: "read_file".into(),
                        arguments: serde_json::json!({"path": "abcdefgh"}), // 18-byte JSON
                    },
                }],
            },
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::ToolResult {
                    call_id: call_id.into(),
                    content: "12345678".into(), // 8 bytes → 2
                    is_error: false,
                }],
            },
        ];
        let _ = &mut messages;
        // user "读取文件"=4; tool_use args JSON ≈ {"path":"abcdefgh"} 18 bytes;
        // JSON serialization counts keys/quotes as bytes → at least 4 (ceil(18/4)=5)
        let est = estimate_tokens(&messages);
        assert!(est >= 4 + 5, "估算应覆盖工具参数与结果，实际 {est}");
    }

    // ----- request_view -----

    #[test]
    fn request_view_without_compaction_point_is_full_copy() {
        let msgs = vec![msg(Role::User, "一"), msg(Role::Assistant, "二")];
        let view = request_view(&msgs);
        assert_eq!(view.len(), 2);
    }

    #[test]
    fn request_view_trims_history_before_compaction_point() {
        let mut msgs = vec![
            msg(Role::User, &"旧".repeat(40_000)), // 120KB, over budget, dropped
            msg(Role::Assistant, "旧回复"),
            msg(Role::User, "近期问题"), // within budget, retained
            msg(Role::Assistant, "近期回复"),
            msg(Role::Compaction, "【摘要】 everything"), // compaction point
            msg(Role::User, "压缩后的问题"),
        ];
        msgs[1].content.clear(); // assistant text does not affect retention
        let view = request_view(&msgs);
        // Retained: the old message truncated to the remaining 79_988-byte budget +
        // recent verbatim user input + summary + everything after the compaction point
        assert_eq!(view.len(), 4);
        match &view[0].content[0] {
            MessageContent::Text { text } => {
                // Truncated at a char boundary within the remaining 79_988-byte budget ("旧"=3 bytes → 79_986)
                assert_eq!(text.len(), 79_986);
            }
            other => panic!("应为文本块，实际 {other:?}"),
        }
        assert!(matches!(view[1].role, Role::User));
        assert!(matches!(view[2].role, Role::Compaction));
        assert!(matches!(view[3].role, Role::User));
        match &view[2].content[0] {
            MessageContent::Text { text } => assert!(text.contains("【摘要】")),
            other => panic!("摘要应为文本块，实际 {other:?}"),
        }
    }

    #[test]
    fn request_view_retains_budget_and_truncates_overflow() {
        // Recent user messages exceed the 80KB budget: the earlier one is dropped, the later one is truncated and retained
        let big1 = "a".repeat(60_000);
        let big2 = "b".repeat(60_000);
        let msgs = vec![
            msg(Role::User, &big1),
            msg(Role::Assistant, "x"),
            msg(Role::User, &big2),
            msg(Role::Compaction, "摘要"),
        ];
        let view = request_view(&msgs);
        // Budget 80_000: after big2 (60_000) fits, 20_000 remains; big1 overflows → truncated to 20_000 and retained
        assert_eq!(view.len(), 3); // big1 truncated + big2 + summary
        match &view[0].content[0] {
            MessageContent::Text { text } => assert_eq!(text.len(), 20_000),
            other => panic!("应为文本块，实际 {other:?}"),
        }
        match &view[1].content[0] {
            MessageContent::Text { text } => assert_eq!(text.len(), 60_000),
            other => panic!("应为文本块，实际 {other:?}"),
        }
    }

    // ----- should_compact -----

    #[test]
    fn should_compact_below_threshold_is_false() {
        let msgs = vec![
            msg(Role::User, "短"),
            msg(Role::Assistant, "答"),
            msg(Role::User, "再问"),
        ];
        assert!(!should_compact(&msgs, 1_000_000));
    }

    #[test]
    fn should_compact_above_threshold_is_true() {
        let msgs = vec![
            msg(Role::User, "长".repeat(100).as_str()),
            msg(Role::Assistant, "答"),
            msg(Role::User, "再问"),
        ];
        assert!(should_compact(&msgs, 10));
    }

    #[test]
    fn should_compact_skips_when_last_is_compaction() {
        let msgs = vec![
            msg(Role::User, "长".repeat(100).as_str()),
            msg(Role::Assistant, "答"),
            msg(Role::Compaction, "摘要"),
        ];
        assert!(!should_compact(&msgs, 10));
    }

    #[test]
    fn should_compact_needs_at_least_three_messages() {
        let msgs = vec![msg(Role::User, "长".repeat(100).as_str())];
        assert!(!should_compact(&msgs, 10));
    }

    // ----- Integration: compaction triggered inside run_loop -----

    #[tokio::test]
    async fn run_loop_compacts_when_threshold_exceeded() {
        // Queue: tool call → compaction summary → final answer
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("【压缩摘要】用户在读文件"),
            text_turn("最终回答"),
        ]));
        let registry = R::new().register(EchoTool::ok(
            "read_file",
            "文件内容",
            Arc::new(std::sync::Mutex::new(Vec::new())),
        ));

        let mut cfg = text_config("s1", "", ToolPolicy::default());
        cfg.auto_compact_tokens = Some(1); // force trigger

        let (result, events) = run_execute(
            backend.clone(),
            registry,
            cfg,
            None,
            deny_bridge(),
            vec![user_msg("读取 a.txt")],
        )
        .await;

        let messages = result.expect("应成功");
        // user → assistant(tool_use) → user(tool_result) → compaction → assistant(final)
        assert_eq!(messages.len(), 5, "实际: {messages:?}");
        assert!(matches!(&messages[3].role, Role::Compaction));
        match &messages[3].content[0] {
            MessageContent::Text { text } => assert!(text.contains("压缩摘要")),
            other => panic!("压缩消息应为文本块，实际 {other:?}"),
        }
        assert!(matches!(&messages[4].role, Role::Assistant));

        // 3 model requests: normal turn + compaction turn + final turn
        assert_eq!(
            backend.call_count.load(std::sync::atomic::Ordering::SeqCst),
            3
        );

        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::StatusChanged {
                status: RunStatus::Compacting
            }
        )));
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { final_text } if final_text == "最终回答")));
        assert_sequence_contiguous(&events);
    }

    #[tokio::test]
    async fn compaction_request_shares_active_skill_section() {
        // Skill v1: the compaction request must carry the same system
        // prompt (incl. ACTIVE SKILL) as normal turns
        let backend = Arc::new(SystemCaptureBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("【压缩摘要】用户在读文件"),
            text_turn("最终回答"),
        ]));
        let registry = R::new().register(EchoTool::ok(
            "read_file",
            "文件内容",
            Arc::new(std::sync::Mutex::new(Vec::new())),
        ));

        let mut cfg = text_config("s1", "你是通用助手", ToolPolicy::default());
        cfg.auto_compact_tokens = Some(1); // force compaction
        cfg.active_skill = Some(astra_skill::Skill {
            id: "bid-writer".into(),
            version: "1".into(),
            name: "投标文件助手".into(),
            description: "测试".into(),
            instructions: "你是标书专家。".into(),
            triggers: vec![],
            required_tools: vec![],
            resources: vec![],
        });

        let (result, _) = run_execute(
            backend.clone(),
            registry,
            cfg,
            None,
            deny_bridge(),
            vec![user_msg("读取 a.txt")],
        )
        .await;
        result.expect("应成功");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(systems.len(), 3, "正常轮 + 压缩轮 + 最终轮");
        for system in &systems {
            assert!(system.contains("ACTIVE SKILL: 投标文件助手"), "{system}");
            assert!(system.contains("你是标书专家。"), "{system}");
        }
    }

    #[tokio::test]
    async fn run_loop_disables_compaction_after_failure_but_run_continues() {
        // The compaction turn returns empty text → CompactionFailed → compaction disabled for this Run, normal execution continues
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("   "), // empty summary → failure
            text_turn("最终回答"),
        ]));
        let registry = R::new().register(EchoTool::ok(
            "read_file",
            "文件内容",
            Arc::new(std::sync::Mutex::new(Vec::new())),
        ));

        let mut cfg = text_config("s1", "", ToolPolicy::default());
        cfg.auto_compact_tokens = Some(1);

        let (result, events) = run_execute(
            backend.clone(),
            registry,
            cfg,
            None,
            deny_bridge(),
            vec![user_msg("读取 a.txt")],
        )
        .await;

        let messages = result.expect("压缩失败不应中断 Run");
        // No compaction message; completes as usual
        assert!(
            !messages.iter().any(|m| matches!(m.role, Role::Compaction)),
            "不应有压缩消息"
        );
        assert!(matches!(&messages.last().unwrap().role, Role::Assistant));
        assert_eq!(
            backend.call_count.load(std::sync::atomic::Ordering::SeqCst),
            3
        );
        // A Compacting status exists but no CompactionCompleted
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::StatusChanged {
                status: RunStatus::Compacting
            }
        )));
        assert!(!events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
    }

    // ===== Phase 4.1: Artifact Registry wiring =====

    use crate::artifact_registry::{
        ArtifactRecord, ArtifactRegistry, ArtifactStatus, InMemoryArtifactRegistry,
    };
    use crate::thread_store::ThreadId;
    use async_trait::async_trait;

    /// registry.record always fails (verifies degradation without punching through the Run)
    struct FailingRegistry;

    #[async_trait]
    impl ArtifactRegistry for FailingRegistry {
        async fn record(
            &self,
            _thread_id: &ThreadId,
            _artifact: astra_events::Artifact,
        ) -> astra_error::Result<ArtifactRecord> {
            Err(astra_error::Error::Other("registry boom".into()))
        }

        async fn list(&self, _thread_id: &ThreadId) -> astra_error::Result<Vec<ArtifactRecord>> {
            Ok(vec![])
        }

        async fn history(
            &self,
            _thread_id: &ThreadId,
            _location: &str,
        ) -> astra_error::Result<Vec<ArtifactRecord>> {
            Ok(vec![])
        }

        async fn get(&self, _id: &str) -> astra_error::Result<Option<ArtifactRecord>> {
            Ok(None)
        }

        async fn delete_thread(&self, _thread_id: &ThreadId) -> astra_error::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn artifacts_recorded_into_registry_on_tool_success() {
        let reg = Arc::new(InMemoryArtifactRegistry::new());
        let tid: ThreadId = "thr_1".into();
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "make_artifact")],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        // make_artifact is an unknown tool (Deny by default); the test whitelists it to allow directly
        config.policy.allowed_readonly.push("make_artifact".into());
        config.artifact_registry = Some(reg.clone());
        config.thread_id = Some("thr_1".into());

        let (result, events) = run_execute(
            backend,
            R::new().register(FakeArtifactProducerTool::new("make_artifact")),
            config,
            None,
            allow_bridge(),
            vec![user_msg("生成")],
        )
        .await;
        assert!(result.is_ok());

        // Metadata is in the table: thread ownership, version v1, location kept, born Ready
        let records = reg.list(&tid).await.unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].thread_id, "thr_1");
        assert_eq!(records[0].version, 1);
        assert_eq!(records[0].previous_id, None);
        assert_eq!(records[0].location, "out/proposal.md");
        assert_eq!(records[0].artifact_key, records[0].location);
        assert_eq!(records[0].status, ArtifactStatus::Ready);

        // Zero event-contract change: ToolCallCompleted still carries artifacts
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_call_id, artifacts, .. }
                if tool_call_id == "t1" && !artifacts.is_empty()
        )));
    }

    #[tokio::test]
    async fn registry_failure_degrades_without_breaking_run() {
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "make_artifact")],
            text_turn("完成"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.policy.allowed_readonly.push("make_artifact".into());
        config.artifact_registry = Some(Arc::new(FailingRegistry));
        config.thread_id = Some("thr_1".into());

        let (result, events) = run_execute(
            backend,
            R::new().register(FakeArtifactProducerTool::new("make_artifact")),
            config,
            None,
            allow_bridge(),
            vec![user_msg("生成")],
        )
        .await;

        // A record failure only warns, never punches through: the Run completes normally and the tool result is still returned
        assert!(result.is_ok());
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
        )));
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
    }
}

// ===== Context optimization: dynamic threshold, micro-compaction, project rules =====
mod context_optimization_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_model::{DeltaStream, ModelCapability, ModelRequest};
    use astra_tools::tool::ToolRegistry as R;
    use async_trait::async_trait;

    struct ContextWindowBackend(u32);

    #[async_trait]
    impl ModelBackend for ContextWindowBackend {
        fn capabilities(&self) -> ModelCapability {
            ModelCapability {
                tool_call: true,
                context_tokens: Some(self.0),
                ..ModelCapability::default()
            }
        }

        async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
            Ok(Box::pin(futures::stream::empty()))
        }
    }

    fn msg(role: Role, text: &str) -> ChatMessage {
        ChatMessage {
            role,
            content: vec![MessageContent::text(text)],
        }
    }

    fn tool_use(id: &str, name: &str) -> ChatMessage {
        ChatMessage {
            role: Role::Assistant,
            content: vec![MessageContent::ToolUse {
                call: ToolCall {
                    id: id.into(),
                    call_id: None,
                    name: name.into(),
                    arguments: serde_json::json!({}),
                },
            }],
        }
    }

    fn tool_result(id: &str, content: &str, is_error: bool) -> ChatMessage {
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::ToolResult {
                call_id: id.into(),
                content: content.into(),
                is_error,
            }],
        }
    }

    fn eight_turns(tool: &str, content: &str) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        for i in 0..8 {
            messages.push(msg(Role::User, &format!("turn {i}")));
            messages.push(tool_use(&format!("c{i}"), tool));
            messages.push(tool_result(&format!("c{i}"), content, false));
        }
        messages
    }

    #[test]
    fn effective_threshold_scales_with_context_window() {
        let cfg = RunConfig::new("s", "");
        assert_eq!(
            effective_compact_threshold(&cfg, &ContextWindowBackend(200_000)),
            Some(156_000)
        );
        // Unknown window: keep the historical 60k default.
        assert_eq!(
            effective_compact_threshold(&cfg, &MockBackend::new(vec![])),
            Some(DEFAULT_AUTO_COMPACT_TOKENS)
        );

        let mut fixed = RunConfig::new("s", "");
        fixed.auto_compact_tokens = Some(10_000);
        assert_eq!(
            effective_compact_threshold(&fixed, &ContextWindowBackend(200_000)),
            Some(10_000)
        );

        let mut disabled = RunConfig::new("s", "");
        disabled.auto_compact_tokens = None;
        assert_eq!(
            effective_compact_threshold(&disabled, &ContextWindowBackend(200_000)),
            None
        );
    }

    #[test]
    fn micro_compact_folds_stale_large_reads_only() {
        let texts = TextPack::en();
        let view = eight_turns("read_file", &"x".repeat(3_000));
        let compacted = micro_compact_view(view.clone(), &texts);

        assert_eq!(compacted.len(), view.len(), "message count is preserved");
        // Turns 0 and 1 are older than the last six user turns.
        assert!(matches!(
            &compacted[2].content[0],
            MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
        ));
        assert!(matches!(
            &compacted[5].content[0],
            MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
        ));
        // The most recent result stays verbatim.
        match &compacted.last().unwrap().content[0] {
            MessageContent::ToolResult { content, .. } => assert_eq!(content.len(), 3_000),
            other => panic!("expected tool result, got {other:?}"),
        }
    }

    #[test]
    fn micro_compact_skips_small_results_errors_and_other_tools() {
        let texts = TextPack::en();
        let mut view = Vec::new();
        for i in 0..8 {
            view.push(msg(Role::User, &format!("turn {i}")));
            view.push(tool_use(&format!("small{i}"), "read_file"));
            view.push(tool_result(&format!("small{i}"), "tiny", false));
            view.push(tool_use(&format!("write{i}"), "write_file"));
            view.push(tool_result(&format!("write{i}"), &"y".repeat(3_000), false));
            view.push(tool_use(&format!("err{i}"), "read_file"));
            view.push(tool_result(&format!("err{i}"), &"z".repeat(3_000), true));
        }
        let compacted = micro_compact_view(view, &texts);
        // Old small read, old write result, and old error all stay.
        assert!(
            matches!(&compacted[2].content[0], MessageContent::ToolResult { content, .. } if content == "tiny")
        );
        assert!(
            matches!(&compacted[4].content[0], MessageContent::ToolResult { content, .. } if content.len() == 3_000)
        );
        assert!(
            matches!(&compacted[6].content[0], MessageContent::ToolResult { content, .. } if content.len() == 3_000)
        );
    }

    #[test]
    fn model_request_view_keeps_history_below_micro_compact_trigger() {
        let texts = TextPack::en();
        let view = eight_turns("read_file", &"x".repeat(3_000));
        // 1M threshold: 50% trigger is far above this tiny conversation.
        let out = model_request_view(&view, &texts, Some(1_000_000));
        match &out[2].content[0] {
            MessageContent::ToolResult { content, .. } => assert_eq!(content.len(), 3_000),
            other => panic!("expected tool result, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn project_rules_load_agents_and_sorted_rules() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("AGENTS.md"), "Always answer in Chinese.")
            .await
            .unwrap();
        tokio::fs::create_dir_all(dir.path().join(".astra/rules"))
            .await
            .unwrap();
        tokio::fs::write(dir.path().join(".astra/rules/b.md"), "Rule B")
            .await
            .unwrap();
        tokio::fs::write(dir.path().join(".astra/rules/a.md"), "Rule A")
            .await
            .unwrap();

        let section = load_project_rules(Some(dir.path()), &TextPack::en())
            .await
            .expect("rules section");
        assert!(section.contains("PROJECT RULES"));
        assert!(section.contains("Always answer in Chinese."));
        assert!(section.contains("Rule A") && section.contains("Rule B"));
        assert!(
            section.find("a.md").unwrap() < section.find("b.md").unwrap(),
            "rule files are sorted by name"
        );
        assert!(load_project_rules(None, &TextPack::en()).await.is_none());
    }

    #[tokio::test]
    async fn project_rules_are_injected_into_system_prompt() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("AGENTS.md"), "RULE: be terse")
            .await
            .unwrap();
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("ok")]));
        let policy = ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        };
        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            text_config("s", "base prompt", policy),
            Some(dir.path().to_path_buf()),
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("base prompt"));
            assert!(system.contains("RULE: be terse"));
        }
    }

    #[tokio::test]
    async fn no_project_rules_keeps_prompt_byte_identical() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("ok")]));
        let policy = ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        };
        let (result, _) = run_execute(
            backend.clone(),
            R::new(),
            text_config("s", "base prompt", policy),
            Some(dir.path().to_path_buf()),
            deny_bridge(),
            vec![user_msg("hi")],
        )
        .await;
        result.expect("run ok");
        for system in backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
        {
            assert_eq!(system, "base prompt");
        }
    }
}

// ===== Batch 2: Hot-path equivalence, dynamic permission freshness, and scale benchmark =====
mod hot_path_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_tools::tool::ToolRegistry as R;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    /// Reference implementation matching the original `to_string()`-based estimator.
    fn reference_estimate_tokens(messages: &[ChatMessage]) -> u64 {
        fn is_cjk(c: char) -> bool {
            matches!(
                c as u32,
                0x3000..=0x303F
                    | 0x3400..=0x4DBF
                    | 0x4E00..=0x9FFF
                    | 0xF900..=0xFAFF
                    | 0xFF00..=0xFFEF
            )
        }
        let mut image_tokens: u64 = 0;
        let mut cjk: u64 = 0;
        let mut other_bytes: u64 = 0;
        for m in messages {
            for c in &m.content {
                let s = match c {
                    MessageContent::Text { text } => text.clone(),
                    MessageContent::ToolResult { content, .. } => content.clone(),
                    MessageContent::ToolUse { call } => call.arguments.to_string(),
                    MessageContent::Image { image } | MessageContent::ToolImage { image, .. } => {
                        image_tokens += image.estimated_tokens();
                        String::new()
                    }
                };
                for ch in s.chars() {
                    if is_cjk(ch) {
                        cjk += 1;
                    } else {
                        other_bytes += ch.len_utf8() as u64;
                    }
                }
            }
        }
        image_tokens + cjk + other_bytes.div_ceil(4)
    }

    #[test]
    fn estimate_tokens_matches_reference_to_string_exactly() {
        let messages = vec![
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::text(
                    "你好世界！Hello 🚀 \"quoted\"\nline2\t全角，。",
                )],
            },
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::ToolUse {
                    call: ToolCall {
                        id: "c1".into(),
                        call_id: None,
                        name: "edit_file".into(),
                        arguments: serde_json::json!({
                            "path": "src/核心模块.rs",
                            "nested": {
                                "arr": [1, 2.5, true, null, "中文字符串\n带转义\"引号\""],
                                "emoji": "🦀🔥"
                            }
                        }),
                    },
                }],
            },
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::ToolResult {
                    call_id: "c1".into(),
                    content: "OK: 已更新 42 lines (0 warnings)".into(),
                    is_error: false,
                }],
            },
        ];
        assert_eq!(
            estimate_tokens(&messages),
            reference_estimate_tokens(&messages),
            "zero-allocation estimate_tokens must match reference byte-for-byte"
        );
    }

    #[test]
    fn select_image_view_owned_matches_borrowed_view() {
        let pixel = astra_model::ImageContent::from_png(
            include_bytes!("../../../tests/fixtures/pixel.png"),
            1,
            1,
        )
        .unwrap();
        let view = vec![
            ChatMessage {
                role: Role::User,
                content: vec![
                    MessageContent::text("user upload"),
                    MessageContent::Image {
                        image: pixel.clone(),
                    },
                ],
            },
            ChatMessage {
                role: Role::User,
                content: vec![
                    MessageContent::ToolResult {
                        call_id: "c1".into(),
                        content: "old tool".into(),
                        is_error: false,
                    },
                    MessageContent::ToolImage {
                        call_id: "c1".into(),
                        image: pixel.clone(),
                    },
                    MessageContent::ToolImage {
                        call_id: "c1".into(),
                        image: pixel.clone(),
                    },
                    MessageContent::ToolImage {
                        call_id: "c1".into(),
                        image: pixel.clone(),
                    },
                ],
            },
            ChatMessage {
                role: Role::User,
                content: vec![
                    MessageContent::ToolImage {
                        call_id: "c2".into(),
                        image: pixel.clone(),
                    },
                    MessageContent::ToolImage {
                        call_id: "c2".into(),
                        image: pixel,
                    },
                ],
            },
        ];

        let borrowed = select_image_view(&view);
        let owned = select_image_view_owned(view);
        assert_eq!(
            serde_json::to_value(&owned).unwrap(),
            serde_json::to_value(&borrowed).unwrap(),
            "owned image selection must produce the exact same view as borrowed selection"
        );
    }

    #[test]
    fn single_pass_truncation_matches_multibyte_boundaries() {
        let texts = TextPack::en();

        // Exact cap: not truncated
        let exact = "中".repeat(MODEL_TOOL_OUTPUT_CAP);
        let (view, raw) = split_model_view(&exact, &texts);
        assert!(raw.is_none());
        assert_eq!(view, exact);

        // Cap + 1 multibyte char: truncated cleanly at char boundary
        let over = format!("{exact}🚀");
        let (view, raw) = split_model_view(&over, &texts);
        assert_eq!(raw.as_deref(), Some(over.as_str()));
        assert!(view.starts_with(&exact));
        assert!(!view.contains('🚀'));

        // summarize_text at exact and +1 boundary
        assert_eq!(summarize_text("  你好世界  ", 4), "你好世界");
        assert_eq!(summarize_text("  你好世界呀  ", 4), "你好世界…");

        // cap_args at exact and +1 boundary
        let exact_arg = "文".repeat(ARGS_VALUE_CAP);
        let over_arg = format!("{exact_arg}字");
        let capped = cap_args(
            &serde_json::json!({ "exact": exact_arg, "over": over_arg }),
            &texts,
        );
        assert_eq!(capped["exact"].as_str().unwrap(), exact_arg);
        let over_out = capped["over"].as_str().unwrap();
        assert!(over_out.starts_with(&exact_arg));
        assert!(over_out.contains(&texts.arg_value_truncated()));
    }

    /// Dynamic RuleProvider that revokes `read_file` once `revoked` flips to true.
    struct RevocableProvider(Arc<AtomicBool>);

    #[async_trait]
    impl astra_permission::RuleProvider for RevocableProvider {
        async fn rules(
            &self,
            _ctx: &astra_permission::PolicyContext,
        ) -> Vec<astra_permission::PermissionRule> {
            if self.0.load(Ordering::SeqCst) {
                vec![astra_permission::PermissionRule::for_tool(
                    "read_file",
                    Decision::Deny,
                )]
            } else {
                vec![]
            }
        }
    }

    /// Bridge that approves the Confirm call and simultaneously revokes `read_file`.
    struct RevokingAllowBridge(Arc<AtomicBool>);

    #[async_trait]
    impl astra_permission::PermissionBridge for RevokingAllowBridge {
        async fn request(&self, _req: astra_permission::PermissionRequest) -> Decision {
            self.0.store(true, Ordering::SeqCst);
            Decision::Allow
        }
    }

    #[tokio::test]
    async fn dynamic_rule_provider_mid_batch_revocation_takes_effect() {
        // Same-turn batch: [write_file (Confirm), read_file (originally Allow)].
        // While awaiting approval for write_file, the dynamic provider revokes
        // read_file → read_file must be denied immediately in the same batch.
        let revoked = Arc::new(AtomicBool::new(false));
        let write_log = Arc::new(Mutex::new(Vec::new()));
        let read_log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("t1", "write_file"),
                tool_call_delta("t2", "read_file"),
            ],
            text_turn("done"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.rule_provider = Some(Arc::new(RevocableProvider(Arc::clone(&revoked))));

        let (result, events) = run_execute(
            backend,
            R::new()
                .register(EchoTool::ok("write_file", "ok", write_log.clone()))
                .register(EchoTool::ok("read_file", "secret", read_log.clone())),
            config,
            None,
            Arc::new(RevokingAllowBridge(Arc::clone(&revoked))),
            vec![user_msg("write then read")],
        )
        .await;

        assert!(result.is_ok());
        assert_eq!(
            write_log.lock().unwrap().len(),
            1,
            "write_file was approved"
        );
        assert!(
            read_log.lock().unwrap().is_empty(),
            "read_file must observe mid-batch revocation and not execute"
        );
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::ToolCallFailed { tool_call_id, tool_name, .. }
                if tool_call_id == "t2" && tool_name == "read_file"
        )));
    }

    /// Scale benchmark for Batch 2 hot-path operations (1k / 10k / 100k messages).
    /// Run explicitly with:
    /// `cargo test -p astra-runtime --release bench_hot_path_1k_10k_100k -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_hot_path_1k_10k_100k() {
        use std::time::Instant;

        for &n in &[1_000usize, 10_000, 100_000] {
            let messages: Vec<ChatMessage> = (0..n)
                .map(|i| match i % 3 {
                    0 => ChatMessage {
                        role: Role::User,
                        content: vec![MessageContent::text(format!(
                            "第 {i} 轮用户输入：请检查 src/module_{i}.rs 的实现细节"
                        ))],
                    },
                    1 => ChatMessage {
                        role: Role::Assistant,
                        content: vec![MessageContent::ToolUse {
                            call: ToolCall {
                                id: format!("c{i}"),
                                call_id: None,
                                name: "read_file".into(),
                                arguments: serde_json::json!({
                                    "path": format!("src/module_{i}.rs"),
                                    "offset": 1,
                                    "limit": 200
                                }),
                            },
                        }],
                    },
                    _ => ChatMessage {
                        role: Role::User,
                        content: vec![MessageContent::ToolResult {
                            call_id: format!("c{}", i - 1),
                            content: format!("fn handler_{i}() -> usize {{ {i} }}"),
                            is_error: false,
                        }],
                    },
                })
                .collect();

            let t_est = Instant::now();
            let est = estimate_tokens(&messages);
            let est_us = t_est.elapsed().as_micros();

            let t_view = Instant::now();
            let view = select_image_view_owned(request_view(&messages));
            let view_us = t_view.elapsed().as_micros();

            eprintln!(
                "[n={n:>6}] estimate_tokens={est} ({:.2} ms) | request_view+select_owned len={} ({:.2} ms)",
                est_us as f64 / 1000.0,
                view.len(),
                view_us as f64 / 1000.0
            );
        }
    }
}

// ===== Batch A: Lifecycle deadline & incremental message_flush correctness =====
mod batch_a_lifecycle_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_model::{Delta, DeltaStream, ModelCapability, ModelRequest};
    use astra_tools::tool::ToolRegistry as R;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// PermissionBridge that parks forever and flips `dropped` when its future is cancelled/dropped.
    struct DropTrackBridge {
        entered: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[async_trait]
    impl astra_permission::PermissionBridge for DropTrackBridge {
        async fn request(&self, _req: astra_permission::PermissionRequest) -> Decision {
            let _flag = DropFlag(Arc::clone(&self.dropped));
            self.entered.store(true, Ordering::SeqCst);
            std::future::pending::<Decision>().await
        }
    }

    #[tokio::test]
    async fn approval_wait_honors_run_deadline_and_drops_pending_request() {
        let entered = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "write_file")],
            text_turn("should not run"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.max_runtime = Some(Duration::from_millis(120));
        let cancel = tokio_util::sync::CancellationToken::new();
        let (tx, mut rx) = mpsc::channel(1024);

        let result = execute(
            backend.clone(),
            R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
            config,
            None,
            Arc::new(DropTrackBridge {
                entered: Arc::clone(&entered),
                dropped: Arc::clone(&dropped),
            }),
            vec![user_msg("写文件")],
            tx,
            cancel.clone(),
        )
        .await;

        assert!(
            matches!(result, Err(Error::RunDeadlineExceeded { .. })),
            "approval wait must honor Run deadline, got {result:?}"
        );
        assert!(
            cancel.is_cancelled(),
            "deadline expiry must cancel the shared token"
        );
        assert!(
            entered.load(Ordering::SeqCst),
            "approval bridge must have been entered"
        );
        assert!(
            dropped.load(Ordering::SeqCst),
            "pending approval future must be dropped on deadline expiry"
        );
        assert_eq!(
            backend.call_count.load(Ordering::SeqCst),
            1,
            "no subsequent model turn may run after approval deadline expiry"
        );
        assert!(log.lock().unwrap().is_empty(), "tool must not execute");

        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1")));
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("deadline exceeded")
        )));
        assert!(!events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::ToolCallCompleted { .. })));
    }

    /// Stream that emits one text delta and then hangs while holding a DropFlag.
    struct HangingDropStream {
        emitted: bool,
        _flag: DropFlag,
    }

    impl futures::Stream for HangingDropStream {
        type Item = Result<Delta>;

        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            if !self.emitted {
                self.emitted = true;
                return std::task::Poll::Ready(Some(Ok(Delta::Text {
                    text: "摘要开头".into(),
                })));
            }
            std::task::Poll::Pending
        }
    }

    struct CompactionHangBackend {
        calls: AtomicUsize,
        stream_dropped: Arc<AtomicBool>,
    }

    #[async_trait]
    impl ModelBackend for CompactionHangBackend {
        fn capabilities(&self) -> ModelCapability {
            ModelCapability {
                tool_call: true,
                ..Default::default()
            }
        }

        async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
            match self.calls.fetch_add(1, Ordering::SeqCst) {
                0 => Ok(Box::pin(futures::stream::iter(vec![Ok(tool_call_delta(
                    "t1",
                    "read_file",
                ))]))),
                _ => Ok(Box::pin(HangingDropStream {
                    emitted: false,
                    _flag: DropFlag(Arc::clone(&self.stream_dropped)),
                })),
            }
        }
    }

    #[tokio::test]
    async fn compaction_stream_honors_run_deadline_and_drops_stream() {
        let stream_dropped = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(CompactionHangBackend {
            calls: AtomicUsize::new(0),
            stream_dropped: Arc::clone(&stream_dropped),
        });
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.auto_compact_tokens = Some(1);
        config.max_runtime = Some(Duration::from_millis(150));
        let cancel = tokio_util::sync::CancellationToken::new();
        let (tx, mut rx) = mpsc::channel(1024);

        let result = execute(
            backend.clone(),
            R::new().register(EchoTool::ok(
                "read_file",
                "文件内容",
                Arc::new(Mutex::new(Vec::new())),
            )),
            config,
            None,
            deny_bridge(),
            vec![user_msg("读取")],
            tx,
            cancel.clone(),
        )
        .await;

        assert!(
            matches!(result, Err(Error::RunDeadlineExceeded { .. })),
            "compaction stream must honor Run deadline, got {result:?}"
        );
        assert!(
            cancel.is_cancelled(),
            "deadline expiry must cancel the shared token"
        );
        assert!(
            stream_dropped.load(Ordering::SeqCst),
            "underlying compaction stream must be dropped on deadline expiry"
        );
        assert_eq!(
            backend.calls.load(Ordering::SeqCst),
            2,
            "deadline during compaction must NOT downgrade and start another model turn"
        );

        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::StatusChanged {
                status: RunStatus::Compacting
            }
        )));
        assert!(!events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        assert!(events.iter().any(|e| matches!(
            &e.event,
            RunEvent::RunFailed { error } if error.contains("deadline exceeded")
        )));
    }

    #[tokio::test]
    async fn cancel_wins_over_expired_deadline_during_compaction() {
        let backend = MockBackend::new(vec![text_turn("不应调用")]);
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.max_runtime = Some(Duration::from_secs(1));
        let mut messages = vec![user_msg("hi")];
        let base_view = messages.clone();
        let cancel = tokio_util::sync::CancellationToken::new();
        cancel.cancel();
        let expired = tokio::time::Instant::now() - Duration::from_secs(1);

        let res = compact_context_from(
            &backend,
            &config,
            "",
            &mut messages,
            base_view,
            &cancel,
            Some(expired),
        )
        .await;

        assert!(
            matches!(res, Err(Error::Cancelled)),
            "cancellation must take precedence over an expired deadline"
        );
        assert_eq!(backend.call_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn message_flush_receives_compaction_and_cancelled_backfill() {
        // Part A: compaction message is flushed incrementally in exact push order
        let flushed_a = Arc::new(Mutex::new(Vec::<ChatMessage>::new()));
        let flushed_a_hook = Arc::clone(&flushed_a);
        let backend = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            text_turn("【压缩摘要】完成"),
            text_turn("最终答复"),
        ]));
        let mut config = text_config("s1", "", ToolPolicy::default());
        config.auto_compact_tokens = Some(1);
        config.message_flush = Some(Arc::new(move |msg: ChatMessage| {
            let store = Arc::clone(&flushed_a_hook);
            Box::pin(async move {
                store.lock().unwrap().push(msg);
            })
        }));

        let (result, _) = run_execute(
            backend,
            R::new().register(EchoTool::ok(
                "read_file",
                "文件内容",
                Arc::new(Mutex::new(Vec::new())),
            )),
            config,
            None,
            deny_bridge(),
            vec![user_msg("读取")],
        )
        .await;
        let messages = result.expect("run ok");
        // messages = [User, Assistant(ToolUse), User(ToolResult), Compaction, Assistant(Final)]
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[3].role, Role::Compaction);
        let recorded_a = flushed_a.lock().unwrap().clone();
        assert_eq!(
            serde_json::to_value(&recorded_a).unwrap(),
            serde_json::to_value(&messages[1..4]).unwrap(),
            "message_flush must receive [ToolUse, ToolResult, Compaction] in exact order"
        );

        // Part B: Cancelled backfill ToolResult is flushed incrementally
        let flushed_b = Arc::new(Mutex::new(Vec::<ChatMessage>::new()));
        let flushed_b_hook = Arc::clone(&flushed_b);
        let entered = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut config_b = text_config("s1", "", ToolPolicy::default());
        config_b.message_flush = Some(Arc::new(move |msg: ChatMessage| {
            let store = Arc::clone(&flushed_b_hook);
            Box::pin(async move {
                store.lock().unwrap().push(msg);
            })
        }));
        let cancel = tokio_util::sync::CancellationToken::new();
        let (tx, _rx) = mpsc::channel(1024);
        let runner = tokio::spawn(execute_outcome(
            Arc::new(MockBackend::new(vec![vec![tool_call_delta(
                "t2",
                "write_file",
            )]])),
            R::new().register(EchoTool::ok(
                "write_file",
                "ok",
                Arc::new(Mutex::new(Vec::new())),
            )),
            config_b,
            None,
            Arc::new(DropTrackBridge {
                entered: Arc::clone(&entered),
                dropped: Arc::clone(&dropped),
            }),
            vec![user_msg("写")],
            tx,
            cancel.clone(),
        ));
        wait_until(|| entered.load(Ordering::SeqCst), "approval entered").await;
        cancel.cancel();
        let outcome = runner.await.unwrap();
        assert!(matches!(outcome.result, Err(Error::Cancelled)));
        // outcome.messages = [User, Assistant(ToolUse), User(ToolResult(Cancelled, is_error=true))]
        assert_eq!(outcome.messages.len(), 3);
        let recorded_b = flushed_b.lock().unwrap().clone();
        assert_eq!(
            serde_json::to_value(&recorded_b).unwrap(),
            serde_json::to_value(&outcome.messages[1..]).unwrap(),
            "message_flush must receive [ToolUse, Cancelled backfill ToolResult] in exact order"
        );
    }
}

// ===== Batch B: Micro-compaction pre-check & request-level token budget =====
mod batch_b_context_budget_tests {
    use super::super::*;
    use crate::test_support::*;
    use astra_tools::tool::ToolRegistry as R;
    use std::sync::atomic::Ordering;
    use std::sync::Mutex;

    fn msg(role: Role, text: &str) -> ChatMessage {
        ChatMessage {
            role,
            content: vec![MessageContent::text(text)],
        }
    }

    fn tool_use(id: &str, name: &str) -> ChatMessage {
        ChatMessage {
            role: Role::Assistant,
            content: vec![MessageContent::ToolUse {
                call: ToolCall {
                    id: id.into(),
                    call_id: None,
                    name: name.into(),
                    arguments: serde_json::json!({}),
                },
            }],
        }
    }

    fn tool_result(id: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::ToolResult {
                call_id: id.into(),
                content: content.into(),
                is_error: false,
            }],
        }
    }

    /// 8 tool turns: oldest 2 have large outputs (4,000 bytes each), newest 6 are tiny.
    fn eight_turns_with_two_large_stale_outputs(tool_name: &str) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        for i in 0..8 {
            messages.push(msg(Role::User, &format!("turn {i}")));
            messages.push(tool_use(&format!("c{i}"), tool_name));
            let body = if i < 2 {
                "x".repeat(4_000)
            } else {
                "ok".to_string()
            };
            messages.push(tool_result(&format!("c{i}"), &body));
        }
        messages
    }

    #[tokio::test]
    async fn micro_compaction_avoids_llm_compaction_and_preserves_persistent_history() {
        let initial = eight_turns_with_two_large_stale_outputs("read_file");
        let texts = TextPack::en();
        let fixed = estimate_fixed_request_tokens("sys", &[]);
        let base_est = estimated_request_tokens(fixed, &initial);
        let micro_est =
            estimated_request_tokens(fixed, &micro_compact_view(initial.clone(), &texts));
        assert!(
            micro_est + 500 < base_est,
            "sanity: micro-compaction should reclaim substantial tokens ({base_est} -> {micro_est})"
        );

        let threshold = micro_est + 100;
        assert!(base_est >= threshold && micro_est < threshold);

        let backend = Arc::new(RequestCaptureBackend::new(vec![text_turn("终答")]));
        let mut config = text_config("s1", "sys", ToolPolicy::default());
        config.auto_compact_tokens = Some(threshold);

        let (result, events) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            initial.clone(),
        )
        .await;

        let messages = result.expect("run ok");
        let requests = backend.requests.lock().unwrap();
        assert_eq!(
            requests.len(),
            1,
            "micro-compaction dropped request below threshold; full LLM compaction must NOT run"
        );
        assert!(
            !events.iter().any(|e| matches!(
                &e.event,
                RunEvent::StatusChanged {
                    status: RunStatus::Compacting
                } | RunEvent::CompactionCompleted
            )),
            "no Compacting or CompactionCompleted event should be emitted"
        );

        // Ephemeral request view sent to the model MUST carry micro-compacted hints
        assert!(matches!(
            &requests[0].messages[2].content[0],
            MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
        ));
        assert!(matches!(
            &requests[0].messages[5].content[0],
            MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
        ));

        // Authoritative persistent history MUST remain untouched (original 4,000-byte outputs, no Role::Compaction)
        assert!(
            !messages.iter().any(|m| m.role == Role::Compaction),
            "no Compaction message should be appended"
        );
        assert_eq!(messages.len(), initial.len() + 1);
        assert!(matches!(
            &messages[2].content[0],
            MessageContent::ToolResult { content, .. } if content.len() == 4_000
        ));
        assert!(matches!(
            &messages[5].content[0],
            MessageContent::ToolResult { content, .. } if content.len() == 4_000
        ));
    }

    #[tokio::test]
    async fn micro_compaction_still_over_threshold_triggers_full_llm_compaction() {
        let initial = eight_turns_with_two_large_stale_outputs("read_file");
        let texts = TextPack::en();
        let fixed = estimate_fixed_request_tokens("sys", &[]);
        let micro_est =
            estimated_request_tokens(fixed, &micro_compact_view(initial.clone(), &texts));

        // Even after micro-compaction, request is still >= threshold
        let threshold = micro_est;
        let backend = Arc::new(MockBackend::new(vec![
            text_turn("【全量摘要】"),
            text_turn("终答"),
        ]));
        let mut config = text_config("s1", "sys", ToolPolicy::default());
        config.auto_compact_tokens = Some(threshold);

        let (result, events) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            initial.clone(),
        )
        .await;

        let messages = result.expect("run ok");
        assert_eq!(
            backend.call_count.load(Ordering::SeqCst),
            2,
            "still over threshold after micro-compaction -> full LLM compaction + final turn"
        );
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        assert!(messages.iter().any(|m| m.role == Role::Compaction));
        // Earlier original tool results in persistent history remain unmodified
        assert!(matches!(
            &messages[2].content[0],
            MessageContent::ToolResult { content, .. } if content.len() == 4_000
        ));
    }

    #[tokio::test]
    async fn no_foldable_content_triggers_full_llm_compaction_directly() {
        // write_file outputs are not eligible for micro-compaction
        let initial = eight_turns_with_two_large_stale_outputs("write_file");
        let fixed = estimate_fixed_request_tokens("sys", &[]);
        let base_est = estimated_request_tokens(fixed, &initial);

        let backend = Arc::new(MockBackend::new(vec![
            text_turn("【全量摘要】"),
            text_turn("终答"),
        ]));
        let mut config = text_config("s1", "sys", ToolPolicy::default());
        config.auto_compact_tokens = Some(base_est);

        let (result, events) = run_execute(
            backend.clone(),
            R::new(),
            config,
            None,
            deny_bridge(),
            initial,
        )
        .await;

        let messages = result.expect("run ok");
        assert_eq!(backend.call_count.load(Ordering::SeqCst), 2);
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        assert!(messages.iter().any(|m| m.role == Role::Compaction));
    }

    #[test]
    fn request_token_budget_counts_system_prompt_and_tool_definitions() {
        let base_fixed = estimate_fixed_request_tokens("", &[]);
        assert_eq!(base_fixed, 0);

        let sys_only = estimate_fixed_request_tokens(&"a".repeat(400), &[]);
        assert_eq!(sys_only, 100);

        let tool_def = astra_model::ToolDefinition {
            name: "read_file".into(),
            description: "Read a file from disk".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        };
        let with_tool = estimate_fixed_request_tokens(&"a".repeat(400), &[tool_def]);
        assert!(
            with_tool > sys_only,
            "tool definition schema and framing must contribute to fixed request tokens"
        );

        let msgs = vec![msg(Role::User, "hello"), msg(Role::Assistant, "world")];
        let total = estimated_request_tokens(with_tool, &msgs);
        assert_eq!(
            total,
            with_tool + estimate_tokens(&msgs) + (msgs.len() as u64) * 4
        );
    }

    #[tokio::test]
    async fn large_system_prompt_and_tools_trigger_compaction_when_messages_alone_are_below_threshold(
    ) {
        let initial = vec![
            msg(Role::User, "hi"),
            msg(Role::Assistant, "hello"),
            msg(Role::User, "next"),
        ];
        let msg_only = estimate_tokens(&initial);
        let large_system = "s".repeat(4_000); // ~1,000 tokens
        let registry = R::new().register(EchoTool::ok(
            "read_file",
            "ok",
            Arc::new(Mutex::new(Vec::new())),
        ));
        let fixed = estimate_fixed_request_tokens(&large_system, &registry.definitions());
        let total_est = estimated_request_tokens(fixed, &initial);

        // Threshold sits strictly above messages-only estimate, but below full request estimate
        let threshold = msg_only + 500;
        assert!(
            msg_only < threshold && total_est >= threshold,
            "sanity: msg_only={msg_only} < threshold={threshold} <= total_est={total_est}"
        );

        let backend = Arc::new(MockBackend::new(vec![
            text_turn("【系统提示触发摘要】"),
            text_turn("终答"),
        ]));
        let mut config = text_config("s1", &large_system, ToolPolicy::default());
        config.auto_compact_tokens = Some(threshold);

        let (result, events) = run_execute(
            backend.clone(),
            registry,
            config,
            None,
            deny_bridge(),
            initial,
        )
        .await;

        let messages = result.expect("run ok");
        assert_eq!(
            backend.call_count.load(Ordering::SeqCst),
            2,
            "system prompt + tool schema overhead should push request over threshold and trigger compaction"
        );
        assert!(events
            .iter()
            .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        assert!(messages.iter().any(|m| m.role == Role::Compaction));
    }

    /// Tool whose `parameters_schema()` counts how many times it is invoked.
    struct CountingSchemaTool {
        name: String,
        schema_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl AgentTool for CountingSchemaTool {
        fn name(&self) -> &str {
            &self.name
        }
        fn description(&self) -> &str {
            "counting schema tool"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            self.schema_calls.fetch_add(1, Ordering::SeqCst);
            serde_json::json!({
                "type": "object",
                "properties": { "q": { "type": "string" } }
            })
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::Low
        }
        async fn call(&self, _args: serde_json::Value, _ctx: &ToolContext) -> Result<ToolOutput> {
            Ok(ToolOutput::from("unused".to_string()))
        }
    }

    #[tokio::test]
    async fn tool_definitions_are_built_once_per_run_and_reused_across_turns() {
        let schema_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let registry = R::new()
            .register(EchoTool::ok(
                "read_file",
                "ok",
                Arc::new(Mutex::new(Vec::new())),
            ))
            .register(CountingSchemaTool {
                name: "unused_tool".into(),
                schema_calls: Arc::clone(&schema_calls),
            });

        // 3 model turns: 2 tool calls + 1 final answer. `unused_tool` is never
        // executed, so its `parameters_schema()` is only ever called by
        // `registry.definitions()` — caching once per Run means exact count == 1.
        let backend = Arc::new(RequestCaptureBackend::new(vec![
            vec![tool_call_delta("t1", "read_file")],
            vec![tool_call_delta("t2", "read_file")],
            text_turn("完成"),
        ]));

        let (result, _) = run_execute(
            backend.clone(),
            registry,
            text_config("s1", "sys", ToolPolicy::default()),
            None,
            deny_bridge(),
            vec![user_msg("多轮读取")],
        )
        .await;

        assert!(result.is_ok());
        assert_eq!(
            schema_calls.load(Ordering::SeqCst),
            1,
            "tool definitions must be built once per Run outside the turn loop"
        );
        let requests = backend.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        let expected_tools = serde_json::to_value(&requests[0].tools).unwrap();
        assert_eq!(requests[0].tools.len(), 2);
        for req in requests.iter().skip(1) {
            assert_eq!(
                serde_json::to_value(&req.tools).unwrap(),
                expected_tools,
                "every turn must receive the identical cached ToolDefinition list"
            );
        }
    }
}
