//! Fit Markdown tables without letting one high-demand column starve another.

use std::fmt::Write;

use termimad::minimad::{Line, Text};
use termimad::{
    Alignment, FmtComposite, FmtLine, FmtTableRow, FmtText, MadSkin, RelativePosition, Spacing,
    wrap::hard_wrap_composite,
};

const MIN_CELL_WIDTH: usize = 3; // termimad's minimum wrapping width

pub(super) fn render(text: Text<'_>, skin: &MadSkin, width: usize) -> String {
    if !text.lines.iter().any(is_table) {
        return FmtText::from_text(skin, text, Some(width)).to_string();
    }

    let mut out = String::new();
    for block in text.lines.chunk_by(|a, b| is_table(a) == is_table(b)) {
        if is_table(&block[0]) {
            render_table(block, skin, width, &mut out);
        } else {
            render_default(block, skin, width, &mut out);
        }
    }
    out
}

fn is_table(line: &Line<'_>) -> bool {
    matches!(line, Line::TableRow(_) | Line::TableRule(_))
}

fn render_default(lines: &[Line<'_>], skin: &MadSkin, width: usize, out: &mut String) {
    let text = Text {
        lines: lines.to_vec(),
    };
    let _ = write!(out, "{}", FmtText::from_text(skin, text, Some(width)));
}

fn render_table(block: &[Line<'_>], skin: &MadSkin, width: usize, out: &mut String) {
    let columns = block
        .iter()
        .map(|line| match line {
            Line::TableRow(row) => row.cells.len(),
            Line::TableRule(rule) => rule.cells.len(),
            _ => unreachable!(),
        })
        .max()
        .unwrap_or_default();
    if columns == 0 || columns > (width - 1) / (MIN_CELL_WIDTH + 1) {
        // Preserve the renderer's existing behavior when even the minimum
        // width cannot fit all columns.
        render_default(block, skin, width, out);
        return;
    }

    let lines: Vec<_> = block
        .iter()
        .cloned()
        .map(|line| FmtLine::from(line, skin))
        .collect();
    let mut widths = vec![MIN_CELL_WIDTH; columns];
    for line in &lines {
        if let FmtLine::TableRow(row) = line {
            for (demand, cell) in widths.iter_mut().zip(&row.cells) {
                *demand = (*demand).max(cell.visible_length);
            }
        }
    }
    // Reserve one border per column plus the leading border. Satisfy smaller
    // columns first, then split the rest evenly among columns that still need
    // space. A long URL or paragraph cannot take another column's share.
    let mut remaining = width - columns - 1;
    let mut order: Vec<_> = (0..columns).collect();
    order.sort_by_key(|&col| widths[col]);
    for (i, col) in order.into_iter().enumerate() {
        widths[col] = widths[col].min(remaining.div_ceil(columns - i));
        remaining -= widths[col];
    }

    let height = lines.len();
    let mut aligns = vec![Alignment::Center; columns];
    let mut formatted = FmtText {
        skin,
        lines: Vec::with_capacity(height),
        width: Some(width),
    };
    for (index, line) in lines.into_iter().enumerate() {
        match line {
            FmtLine::TableRule(mut rule) => {
                rule.set_nbcols(columns);
                aligns.copy_from_slice(&rule.aligns);
                rule.widths.copy_from_slice(&widths);
                rule.position = if index == 0 {
                    RelativePosition::Top
                } else if index == height - 1 {
                    RelativePosition::Bottom
                } else {
                    RelativePosition::Other
                };
                formatted.lines.push(FmtLine::TableRule(rule));
            }
            FmtLine::TableRow(row) => {
                let mut cells = row.cells.into_iter();
                let mut wrapped: Vec<_> = widths
                    .iter()
                    .map(|&width| {
                        let cell = cells.next().unwrap_or_else(FmtComposite::new);
                        if cell.visible_length > width {
                            hard_wrap_composite(&cell, width, skin)
                                .expect("column widths allow wrapping")
                        } else {
                            vec![cell]
                        }
                        .into_iter()
                    })
                    .collect();
                let row_height = wrapped
                    .iter()
                    .map(ExactSizeIterator::len)
                    .max()
                    .unwrap_or(0);
                for _ in 0..row_height {
                    let cells = wrapped
                        .iter_mut()
                        .zip(&widths)
                        .zip(&aligns)
                        .map(|((lines, &width), &align)| {
                            let mut cell = lines.next().unwrap_or_else(FmtComposite::new);
                            cell.spacing = Some(Spacing { width, align });
                            cell
                        })
                        .collect();
                    formatted
                        .lines
                        .push(FmtLine::TableRow(FmtTableRow { cells }));
                }
            }
            _ => unreachable!(),
        }
    }
    let _ = write!(out, "{formatted}");
}
