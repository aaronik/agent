use crate::agent::ImageAttachment;
use crate::tools::image::{MAX_IMAGE_BYTES, image_type};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::fmt::Write;

pub(super) fn supported(
    tty: bool,
    term_program: Option<&str>,
    term: Option<&str>,
    multiplexed: bool,
) -> bool {
    tty && term_program == Some("iTerm.app")
        && !multiplexed
        && !term.is_some_and(|term| {
            term == "dumb" || term.starts_with("screen") || term.starts_with("tmux")
        })
}

fn can_encode(image: &ImageAttachment) -> bool {
    // Never put untrusted text into an escape sequence, including payloads
    // restored from disk. Only a bounded standard base64 alphabet is allowed.
    let data = &image.data;
    let Some(prefix) = data.get(..16) else {
        return false;
    };
    let mut bytes = [0; 12];
    // Check the magic bytes too: iTerm2 can also interpret non-image files.
    STANDARD.decode_slice(prefix, &mut bytes).is_ok_and(|len| {
        image_type(&bytes[..len]).is_some_and(|(mime, _)| mime == image.media_type)
    }) && data.len() <= MAX_IMAGE_BYTES.div_ceil(3) * 4
        && data
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

const THUMBNAIL_CELLS: u16 = 20;

pub(super) fn thumbnail_size(image: &ImageAttachment) -> (u16, u16) {
    let geometry = crossterm::terminal::window_size().ok();
    let (cols, rows) = geometry
        .as_ref()
        .map(|size| (size.columns, size.rows))
        .filter(|&(cols, rows)| cols > 0 && rows > 0)
        .or_else(|| crossterm::terminal::size().ok())
        .unwrap_or((80, 24));
    let bounds = (
        cols.saturating_sub(1).min(THUMBNAIL_CELLS),
        rows.saturating_sub(2).min(THUMBNAIL_CELLS),
    );
    let cell_pixels = geometry
        .filter(|size| size.width > 0 && size.height > 0 && size.columns > 0 && size.rows > 0)
        .map_or((8.0, 16.0), |size| {
            (
                f64::from(size.width) / f64::from(size.columns),
                f64::from(size.height) / f64::from(size.rows),
            )
        });
    if bounds.0 == 0 || bounds.1 == 0 || image.data.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return (0, 0);
    }
    decoded_size(image).map_or(bounds, |size| fit_cells(size, bounds, cell_pixels))
}

fn decoded_size(image: &ImageAttachment) -> Option<(usize, usize)> {
    let bytes = STANDARD.decode(&image.data).ok()?;
    let size = imagesize::blob_size(&bytes).ok()?;
    (size.width > 0 && size.height > 0).then_some((size.width, size.height))
}

fn fit_cells(
    (width, height): (usize, usize),
    (cols, rows): (u16, u16),
    (cell_width, cell_height): (f64, f64),
) -> (u16, u16) {
    let width = width as f64 / cell_width;
    let height = height as f64 / cell_height;
    let scale = (f64::from(cols) / width).min(f64::from(rows) / height);
    (
        ((width * scale).ceil() as u16).clamp(1, cols),
        ((height * scale).ceil() as u16).clamp(1, rows),
    )
}

pub(super) fn encode_thumbnail(
    image: &ImageAttachment,
    output: &mut String,
    width: u16,
    height: u16,
) -> bool {
    if width == 0 || height == 0 || !can_encode(image) {
        return false;
    }
    let data = &image.data;
    // iTerm2 opens the embedded full-resolution image on Command-click.
    // No separate hyperlink or application mouse tracking is needed.
    // Keep OSCs under iTerm2's per-sequence limit, including large screenshots.
    let _ = write!(
        output,
        "\x1b]1337;MultipartFile=inline=1;width={width};height={height};preserveAspectRatio=1\x07"
    );
    for chunk in data.as_bytes().chunks(64 * 1024) {
        output.push_str("\x1b]1337;FilePart=");
        output.push_str(std::str::from_utf8(chunk).expect("validated ASCII payload"));
        output.push('\x07');
    }
    output.push_str("\x1b]1337;FileEnd\x07\r\n");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_direct_iterm_tty_is_enabled() {
        for (tty, term, multiplexed, expected) in [
            (true, "xterm-256color", false, true),
            (false, "xterm-256color", false, false),
            (true, "dumb", false, false),
            (true, "screen-256color", false, false),
            (true, "tmux-256color", false, false),
            (true, "xterm-256color", true, false),
        ] {
            assert_eq!(
                supported(tty, Some("iTerm.app"), Some(term), multiplexed),
                expected
            );
        }
        assert!(!supported(true, Some("Apple_Terminal"), None, false));
    }

    #[test]
    fn native_thumbnail_needs_no_separate_hyperlink() {
        let image = ImageAttachment {
            media_type: "image/png".into(),
            data: "iVBORw0KGgoAAAAN".into(),
            label: Some("chart with spaces.png".into()),
        };
        let mut output = String::new();
        assert!(encode_thumbnail(&image, &mut output, 20, 12));
        assert!(output.contains("width=20;height=12;preserveAspectRatio=1"));
        assert!(output.starts_with("\x1b]1337;MultipartFile="));
        assert!(!output.contains("\x1b]8;"));
        assert!(!output.contains("Open full size"));
    }

    #[test]
    fn extracts_real_image_dimensions_before_fitting() {
        let image = ImageAttachment {
            media_type: "image/png".into(),
            data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWZkAAAAASUVORK5CYII=".into(),
            label: None,
        };
        assert_eq!(decoded_size(&image), Some((1, 1)));
    }

    #[test]
    fn thumbnails_reserve_only_the_rows_the_aspect_ratio_needs() {
        assert_eq!(fit_cells((1600, 400), (20, 20), (8.0, 16.0)), (20, 3));
        assert_eq!(fit_cells((400, 1600), (20, 20), (8.0, 16.0)), (10, 20));
        assert_eq!(fit_cells((800, 400), (10, 4), (8.0, 16.0)), (10, 3));
    }

    #[test]
    fn image_payload_is_chunked_and_rejects_control_injection() {
        let mut image = ImageAttachment {
            media_type: "image/png".into(),
            data: format!("iVBORw0KGgoAAAAN{}", "A".repeat(128 * 1024 - 16)),
            label: Some("\x1b]0;not a terminal title\x07".into()),
        };
        let mut output = String::new();
        assert!(encode_thumbnail(&image, &mut output, 20, 20));
        assert_eq!(output.matches("\x1b]1337;FilePart=").count(), 2);
        assert!(!output.contains("\x1b]0;"));
        assert!(output.contains("\x1b]1337;FileEnd\x07\r\n"));
        output.clear();
        image.data.push('\x1b');
        assert!(!encode_thumbnail(&image, &mut output, 20, 20));
        assert!(output.is_empty());
        image.data = "VGhpcyBpcyB0ZXh0".into();
        assert!(!encode_thumbnail(&image, &mut output, 20, 20));
    }
}
