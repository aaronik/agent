use std::borrow::Cow;
use std::collections::HashMap;

use schemars::JsonSchema;
use serde::Deserialize;

use crate::agent::types::ToolContextEdit;
use crate::agent::{AgentMessage, ToolCall, ToolResult, ToolStatus};

pub(crate) const TOOL_NAME: &str = "manage_tool_output";
pub(crate) const EXCERPT_SEPARATOR: &str = "\n…\n";
const MIN_OUTPUT_BYTES: usize = 1024;
const MAX_KEEP_BYTES: usize = 2048;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Trim,
    Restore,
}

#[derive(Deserialize, JsonSchema)]
pub(crate) struct ManageToolOutputArgs {
    /// The number shown in the [Tool output #N] header.
    result: usize,
    action: Action,
    /// Exact excerpts from the original result, in display order (at most 2 KB and no more than a quarter of the original). Omit or leave empty to keep none.
    #[serde(default)]
    keep: Vec<String>,
}

pub(crate) fn eligible(result: &ToolResult) -> bool {
    result.name != TOOL_NAME && result.images.is_empty() && result.content.len() >= MIN_OUTPUT_BYTES
}

pub(crate) fn edit_target(index: usize, result: &ToolResult) -> Option<usize> {
    if result.name != TOOL_NAME {
        return None;
    }
    let edit = result.context_edit.as_ref()?;
    index
        .checked_sub(edit.messages_back)
        .filter(|target| *target < index)
}

fn edits(messages: &[AgentMessage]) -> HashMap<usize, &str> {
    let mut edits = HashMap::new();
    for (index, message) in messages.iter().enumerate() {
        if let AgentMessage::Tool(result) = message
            && let Some(target) = edit_target(index, result)
            && matches!(&messages[target], AgentMessage::Tool(result) if eligible(result))
            && let Some(edit) = &result.context_edit
        {
            if let Some(text) = &edit.kept_text {
                edits.insert(target, text.as_str());
            } else {
                edits.remove(&target);
            }
        }
    }
    edits
}

pub(crate) fn working_messages(
    messages: &[AgentMessage],
    enabled: bool,
) -> Cow<'_, [AgentMessage]> {
    if !enabled {
        return Cow::Borrowed(messages);
    }
    let edits = edits(messages);
    Cow::Owned(
        messages
            .iter()
            .enumerate()
            .map(|(index, message)| {
                let AgentMessage::Tool(result) = message else {
                    return message.clone();
                };
                if !eligible(result) {
                    return message.clone();
                }
                let content = match edits.get(&index) {
                    Some(text) => format!(
                        "[Tool output #{} — trimmed; use manage_tool_output to restore]\n{text}",
                        index + 1,
                    ),
                    None => format!("[Tool output #{}]\n{}", index + 1, result.content),
                };
                AgentMessage::Tool(ToolResult {
                    tool_call_id: result.tool_call_id.clone(),
                    name: result.name.clone(),
                    status: result.status.clone(),
                    content,
                    elapsed_ms: result.elapsed_ms,
                    subagent_usages: result.subagent_usages.clone(),
                    context_edit: None,
                    images: Vec::new(),
                })
            })
            .collect(),
    )
}

pub(crate) fn manage(call: ToolCall, messages: &[AgentMessage], visible_len: usize) -> ToolResult {
    let edit = build_edit(call.arguments, messages, visible_len);
    let (status, content, context_edit) = match edit {
        Ok((edit, content)) => (ToolStatus::Success, content, Some(edit)),
        Err(err) => (ToolStatus::Error, err, None),
    };
    ToolResult {
        tool_call_id: call.id,
        name: call.name,
        status,
        content,
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit,
        images: Vec::new(),
    }
}

fn build_edit(
    arguments: serde_json::Value,
    messages: &[AgentMessage],
    visible_len: usize,
) -> Result<(ToolContextEdit, String), String> {
    let args = serde_json::from_value::<ManageToolOutputArgs>(arguments)
        .map_err(|error| format!("Invalid tool arguments: {error}"))?;
    let Some(index) = args
        .result
        .checked_sub(1)
        .filter(|&index| index < visible_len)
    else {
        return Err("Use a number from a [Tool output #N] header already in context.".into());
    };
    let Some(AgentMessage::Tool(result)) = messages
        .get(index)
        .filter(|message| matches!(message, AgentMessage::Tool(result) if eligible(result)))
    else {
        return Err(
            "Only large text tool results with a [Tool output #N] header can be edited.".into(),
        );
    };
    let previous = edits(messages);
    let (kept_text, action) = match args.action {
        Action::Trim => {
            let text = args.keep.join(EXCERPT_SEPARATOR);
            let current_len = previous
                .get(&index)
                .map_or(result.content.len(), |text| text.len());
            let limit = MAX_KEEP_BYTES.min(result.content.len() / 4);
            if text.len() > limit || text.len() >= current_len {
                return Err(format!("Keep a shorter excerpt (at most {limit} bytes)."));
            }
            if args.keep.iter().any(|part| !result.content.contains(part)) {
                return Err(
                    "Each excerpt must be copied exactly from the original tool result.".into(),
                );
            }
            (Some(text), "Trimmed")
        }
        Action::Restore if previous.contains_key(&index) => (None, "Restored"),
        Action::Restore => return Err("That tool result is not trimmed.".into()),
    };
    Ok((
        ToolContextEdit {
            messages_back: messages.len() - index,
            kept_text,
        },
        format!("{action} tool output #{} in working context.", args.result),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_non_tool_targets_invented_excerpts_and_unseen_results() {
        let messages = [
            AgentMessage::User {
                content: "user instruction".repeat(100),
            },
            AgentMessage::Tool(ToolResult {
                tool_call_id: "log".into(),
                name: "read_file".into(),
                status: ToolStatus::Success,
                content: "build log\n".repeat(200),
                elapsed_ms: None,
                subagent_usages: Vec::new(),
                context_edit: None,
                images: Vec::new(),
            }),
        ];
        for (target, visible, keep) in [
            (1, 2, "user instruction"),
            (2, 2, "invented"),
            (2, 1, "build log"),
        ] {
            let result = manage(
                ToolCall {
                    id: "edit".into(),
                    name: TOOL_NAME.into(),
                    arguments: json!({"result": target, "action": "trim", "keep": [keep]}),
                },
                &messages,
                visible,
            );
            assert_eq!(result.status, ToolStatus::Error);
            assert!(result.context_edit.is_none());
        }
        assert_eq!(working_messages(&messages, false).as_ref(), messages);
        assert!(!crate::tools::ToolRegistry::default().context_trimming());
    }
}
