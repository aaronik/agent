use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::agent::ImageAttachment;
use base64::{Engine, engine::general_purpose::STANDARD};

use async_openai::{Client, config::OpenAIConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
pub struct GenImageArgs {
    pub number: u32,
    pub model: String,
    pub size: String,
    pub prompt: String,
}

pub async fn gen_image(args: GenImageArgs) -> Result<String, String> {
    let api_key =
        std::env::var("OPENAI_API_KEY").map_err(|_| "OPENAI_API_KEY is not set".to_string())?;
    let base_url = std::env::var("AGENT_BASE_URL")
        .or_else(|_| std::env::var("OPENAI_BASE_URL"))
        .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
    let client = Client::with_config(
        OpenAIConfig::new()
            .with_api_base(base_url)
            .with_api_key(api_key),
    );
    let response: serde_json::Value = client
        .images()
        .generate_byot(json!({
            "n": args.number,
            "model": args.model,
            "size": args.size,
            "prompt": args.prompt,
        }))
        .await
        .map_err(|err| format!("Error creating images: {err}"))?;
    Ok(response.to_string())
}

pub(crate) const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

pub(crate) fn image_path_type(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

pub(crate) fn image_type(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(("image/png", ".png"))
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some(("image/jpeg", ".jpg"))
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some(("image/gif", ".gif"))
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some(("image/webp", ".webp"))
    } else {
        None
    }
}

pub(crate) fn load_local_image(file_path: &Path) -> Result<ImageAttachment, String> {
    let path = file_path.display();
    if !file_path.is_file() {
        return Err(format!("Not a regular image file: {path}"));
    }
    let file = std::fs::File::open(file_path)
        .map_err(|error| format!("Could not open {path}: {error}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read {path}: {error}"))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(format!("Image exceeds 20 MiB: {path}"));
    }
    let (media_type, _) =
        image_type(&bytes).ok_or_else(|| format!("Not a PNG, JPEG, GIF, or WebP image: {path}"))?;
    Ok(ImageAttachment {
        label: Some(path.to_string()),
        media_type: media_type.into(),
        data: STANDARD.encode(bytes),
    })
}

pub(crate) fn generated_images(response: &str) -> Result<(String, Vec<ImageAttachment>), String> {
    let response: serde_json::Value = serde_json::from_str(response).map_err(|e| e.to_string())?;
    let entries = response["data"]
        .as_array()
        .ok_or("No generated images returned")?;
    let mut descriptions = Vec::new();
    let mut images = Vec::new();
    // Prefer in-response image bytes. Do not make additional requests to URLs
    // returned by an OpenAI-compatible backend; keep URL-only results as links.
    for entry in entries {
        if let Some(data) = entry["b64_json"].as_str() {
            match save_image_copy(data) {
                Ok((path, media_type)) => {
                    descriptions.push(format!("Generated image: {}", path.display()));
                    images.push(ImageAttachment {
                        label: Some(path.display().to_string()),
                        media_type: media_type.into(),
                        data: data.into(),
                    });
                }
                Err(error) => descriptions.push(format!("Could not save generated image: {error}")),
            }
        } else if let Some(url) = entry["url"].as_str() {
            descriptions.push(format!("Generated image URL: {url}"));
        }
    }
    if descriptions.is_empty()
        || (images.is_empty()
            && !descriptions
                .iter()
                .any(|line| line.starts_with("Generated image URL: ")))
    {
        return Err(if descriptions.is_empty() {
            "No generated images returned".into()
        } else {
            descriptions.join("\n")
        });
    }
    Ok((descriptions.join("\n"), images))
}

pub(crate) fn save_image_copy(data: &str) -> Result<(PathBuf, &'static str), String> {
    if data.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err("Image exceeds 20 MiB".into());
    }
    let bytes = STANDARD.decode(data).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err("Image exceeds 20 MiB".into());
    }
    let (media_type, suffix) = image_type(&bytes).ok_or("Unsupported image format")?;
    let mut file = tempfile::Builder::new()
        .prefix("agent-image-")
        .suffix(suffix)
        .tempfile()
        .map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    let (_, path) = file.keep().map_err(|e| e.to_string())?;
    Ok((path, media_type))
}
