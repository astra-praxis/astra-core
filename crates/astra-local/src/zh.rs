//! Historical Chinese copy pack (byte-identical to the original hardcoded strings).

use crate::TextPack;

pub fn pack() -> TextPack {
    TextPack {
        compaction_prompt: String::from(
            "你正在把这段对话压缩成一份交接文档，后续由你基于这份摘要继续任务。\
             请包含：\n\
             - 目标：用户最终想达成什么\n\
             - 进展：已完成的部分、当前阻塞、已确定的决策\n\
             - 关键上下文：约束、偏好、必需的数据/路径/示例\n\
             - 下一步：剩余的具体步骤\n\
             - 踩坑：尝试过但无效的做法\n\
             要求：直接输出摘要正文，简洁、结构化，不寒暄。",
        ),
        unregistered_tool: String::from("未注册的工具: {name}"),
        policy_denied: String::from("工具 '{tool}' 被安全策略拒绝执行"),
        user_denied: String::from("用户拒绝了本次操作授权"),
        missing_required_arg: String::from("缺少必填参数: {key}"),
        args_not_object: String::from(
            "工具参数必须是 JSON 对象（收到的是其他类型）。若你在自定义 ModelBackend，\n\
             请将 ToolCall.arguments 构造为 serde_json::json!({...}) 对象，而不是 JSON 文本字符串",
        ),
        tool_call_unsupported: String::from(
            "当前模型不支持工具调用（tool_call），无法执行需要工具的任务；\n\
             请更换支持工具调用的模型后重试",
        ),
        invalid_project_root: String::from("项目根目录无效: {error}"),
        read_link_failed: String::from("{path}: {error}"),
        max_turns_exceeded: String::from(
            "已达最大轮数（{max_turns} 轮），任务未完成；可提高轮数上限或拆小任务重试",
        ),
        max_tool_calls_exceeded: String::from(
            "已达最大工具调用数（{max_tool_calls} 次），任务未完成；请拆小任务重试",
        ),
        budget_exceeded: String::from("运行超时（预算 {budget_secs}s）"),
        run_deadline_exceeded: String::from("已达运行时限（最长 {max_runtime_secs}s）"),
        compaction_empty: String::from("摘要为空"),
        arg_value_truncated: String::from("\n…（内容过长已截断）"),
        tool_output_truncated: String::from("\n…（输出过长已截断：仅保留前 {shown} 字符，共 {total} 字符）"),
        truncated_continue: String::from(
            "[系统提示] 你的上一条回复在完成前因单次输出上限被截断，{incomplete} 个参数未生成完整的工具调用已被丢弃、不会执行。\
             请从中断处继续完成任务。如果要写入大文件或长内容，请拆分成多次较小的工具调用（例如先写前半部分，再追加剩余部分），\
             避免再次触及输出上限。",
        ),
        tool_panic: String::from("工具 '{tool}' 内部错误（已隔离，未影响会话）：{detail}"),
        veto_empty_command: String::from("空命令"),
        veto_rm_irrecoverable: String::from(
            "被内置安全规则拦截：递归删除根/家/当前目录不可恢复，无法通过确认解除；请指定更精确的路径",
        ),
        veto_privilege_or_system: String::from("被内置安全规则拦截：提权/系统级命令无法通过确认解除"),
        veto_format_filesystem: String::from("被内置安全规则拦截：格式化文件系统无法通过确认解除"),
        veto_pipe_remote_script: String::from("被内置安全规则拦截：管道执行远程脚本无法通过确认解除"),
        veto_fork_bomb: String::from("被内置安全规则拦截：fork 炸弹"),
        veto_block_device: String::from("被内置安全规则拦截：写入块设备无法通过确认解除"),
        memory_section: String::from(
            "\n\n---\n记忆上下文\n\n以下是用户此前明确表达过的偏好与事实。把它当作你和用户之间的共识背景，直接、自然地体现在回答和操作里；不要提及你存有记忆或检索到了信息，也不要复述条目原文：\n{entries}\n---",
        ),
        memory_entry_line: String::from("- {content}"),
        // ===== 文件系统工具（fs_basic / fs_tools）=====
        fs_cancelled: String::from("已取消"),
        fs_missing_arg: String::from("缺少参数: {key}"),
        fs_arg_int_range: String::from("{key} 必须是 {min}..={max} 范围内的整数"),
        fs_arg_bool: String::from("{key} 必须是布尔值"),
        fs_invalid_regex: String::from("正则表达式无效: {error}"),
        fs_invalid_include_glob: String::from("include glob 无效: {error}"),
        fs_invalid_glob: String::from("glob 无效: {error}"),
        fs_no_matches: String::from("未找到匹配项"),
        fs_no_matching_files: String::from("未找到匹配的文件"),
        fs_empty_directory: String::from("（空目录）"),
        fs_read_truncated: String::from(
            "（共 {total} 行；当前显示第 {from}-{to} 行，已截断；使用 offset={next} 继续读取）",
        ),
        fs_old_text_empty: String::from("old_text 不能为空"),
        fs_stale_file: String::from(
            "文件在上次读取后已在磁盘上发生变化：请重新执行 read_file 刷新基线，然后重试 {action}",
        ),
        fs_edit_not_found: String::from(
            "在 {path} 中未找到 old_text（{size} 字节，{endings} 行尾）：文件可能自上次读取后已变化，或 old_text 与文件内容存在字符/缩进/空白差异；请重新对该路径执行 read_file，并根据最新输出重新构造 old_text",
        ),
        fs_edit_multiple: String::from(
            "old_text 匹配到 {count} 处（行号: {lines}）：请为 old_text 扩充更多上下文使其唯一，或设置 replace_all=true",
        ),
        fs_edit_replaced: String::from("已替换 {count} 处（起始行 {line}）"),
        fs_undo_no_snapshot: String::from(
            "{path} 没有可用的编辑快照：undo_edit 只能撤销本会话内 edit_file 产生的修改（每文件最多保留 5 份，进程重启后清空）",
        ),
        fs_undo_restored: String::from("已撤销最近一次 edit_file，{path} 已恢复到编辑前内容"),
        fs_write_needs_baseline: String::from(
            "{path} 已存在但本次会话尚未读取过：请先对其执行 read_file 建立内容基线，然后重试 write_file",
        ),
        fs_source_missing: String::from("源路径不存在: {path}"),
        fs_target_exists: String::from("目标路径已存在，不会覆盖: {path}"),
        fs_path_control_char: String::from(
            "路径参数 {key} 含控制字符（{char}）：JSON 参数里的反斜杠很可能被损坏成了转义序列。请改用 / 分隔的路径重试（Windows 下同样用 /）",
        ),
        fs_copied: String::from("已复制 {from} → {to}"),
        fs_moved: String::from("已移动 {from} → {to}"),
        fs_created: String::from("已创建目录 {path}"),
        fs_wrote: String::from("已写入 {path}（{bytes} 字节）"),
        micro_compacted_output: String::from(
            "[上下文微压缩] 较早的 {tool} 输出已折叠（{chars} 字符）。如需精确内容，请重新调用该工具。",
        ),
        project_rules_truncated: String::from(
            "[…项目规则超过 {limit} 字节预算，已截断；可拆分 AGENTS.md 或 .astra/rules/*.md…]",
        ),
    }
}
