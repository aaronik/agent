use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    Success,
    Error,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_call_id: String,
    pub name: String,
    pub status: ToolStatus,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subagent_usages: Vec<SubagentUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_edit: Option<ToolContextEdit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

impl ToolResult {
    pub(crate) fn is_desktop_image(&self) -> bool {
        self.name == "computer" && !self.images.is_empty()
    }

    pub(crate) fn has_model_images(&self) -> bool {
        !self.images.is_empty() && !matches!(self.name.as_str(), "display_image" | "gen_image")
    }

    pub(crate) fn include_images(&self, latest_desktop: Option<&Self>) -> bool {
        self.has_model_images()
            && (!self.is_desktop_image()
                || latest_desktop.is_some_and(|latest| std::ptr::eq(self, latest)))
    }
}

// Relative to the edit's own message, so /compact can move the recent suffix
// without retargeting its edits to different tool results.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolContextEdit {
    pub(crate) messages_back: usize,
    pub(crate) kept_text: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentUsage {
    pub usage: Usage,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssistantMessage {
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub media_type: String,
    pub data: String,
    /// Local display label, not sent to providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum AgentMessage {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Monitor {
        content: String,
    },
    UserWithImages {
        content: String,
        images: Vec<ImageAttachment>,
    },
    Assistant(AssistantMessage),
    Tool(ToolResult),
}

impl AgentMessage {
    pub(crate) fn latest_desktop_image(messages: &[Self]) -> Option<&ToolResult> {
        messages.iter().rev().find_map(|message| match message {
            Self::Tool(result) if result.is_desktop_image() => Some(result),
            _ => None,
        })
    }

    pub fn content(&self) -> &str {
        match self {
            Self::System { content }
            | Self::Monitor { content }
            | Self::User { content }
            | Self::UserWithImages { content, .. } => content,
            Self::Assistant(message) => &message.content,
            Self::Tool(result) => &result.content,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProviderEvent {
    TextDelta {
        text: String,
    },
    ToolCallDelta {
        id: String,
        name: Option<String>,
        arguments_delta: String,
    },
    ToolCall {
        call: ToolCall,
    },
    Usage {
        usage: Usage,
    },
    FinalMessage {
        message: AssistantMessage,
    },
    Error {
        message: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentTurnResult {
    pub new_messages: Vec<AgentMessage>,
    pub final_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}
