//! Pure geometry and position-string math for the preview window.

use wgpu::TextureFormat;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorArea {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

impl MonitorArea {
    pub fn fallback() -> Self {
        Self {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        }
    }
}

pub fn position_fraction(letter: char) -> Option<f64> {
    match letter {
        'L' | 'U' => Some(0.0),
        'O' => Some(0.5),
        'R' | 'D' => Some(1.0),
        _ => None,
    }
}

pub fn validate_position_string(position: &str) -> Result<(char, char), String> {
    let mut chars = position.chars();
    let vertical = chars
        .next()
        .ok_or_else(|| "position_string must have two characters".to_string())?;
    let horizontal = chars
        .next()
        .ok_or_else(|| "position_string must have two characters".to_string())?;
    if chars.next().is_some() {
        return Err("position_string must have two characters".to_string());
    }
    if position_fraction(vertical).is_none() || position_fraction(horizontal).is_none() {
        return Err(format!("invalid position_string '{position}'"));
    }
    Ok((vertical, horizontal))
}

/// Top-left corner of a logical-size window inside a monitor work area.
pub fn position_from_string(
    area: MonitorArea,
    logical_size: (u32, u32),
    position_string: &str,
) -> Result<(i32, i32), String> {
    let (vertical, horizontal) = validate_position_string(position_string)?;
    let step_y = position_fraction(vertical).unwrap();
    let step_x = position_fraction(horizontal).unwrap();
    let x = area.left as f64 + step_x * (area.width as f64 - logical_size.0 as f64);
    let y = area.top as f64 + step_y * (area.height as f64 - logical_size.1 as f64);
    Ok((x.round() as i32, y.round() as i32))
}

/// Default window size: half the monitor width, or the full width when fullscreen.
pub fn default_size(area: MonitorArea, full_screen: bool, aspect_ratio: f64) -> (u32, u32) {
    let mut width = area.width;
    if !full_screen {
        width /= 2;
    }
    let height = (width as f64 / aspect_ratio).round() as u32;
    (width.max(1), height.max(1))
}

/// Find the monitor whose rectangle contains a point in screen coordinates.
pub fn monitor_containing(monitors: &[MonitorArea], x: f64, y: f64) -> Option<usize> {
    monitors.iter().position(|area| {
        x >= area.left as f64
            && x < (area.left as f64 + area.width as f64)
            && y >= area.top as f64
            && y < (area.top as f64 + area.height as f64)
    })
}

/// Where to open a window beside another one on the same monitor: to its right or left if there
/// is room, or else at the edge of the monitor on the side with more of it.
pub fn place_beside(monitor: MonitorArea, other: MonitorArea, size: (u32, u32)) -> (i32, i32) {
    let (width, height) = (size.0 as i32, size.1 as i32);
    let right = monitor.left + monitor.width as i32;
    let bottom = monitor.top + monitor.height as i32;
    let other_right = other.left + other.width as i32;
    let (left_room, right_room) = (other.left - monitor.left, right - other_right);
    let x = if right_room >= width {
        other_right
    } else if left_room >= width {
        other.left - width
    } else if right_room >= left_room {
        right - width
    } else {
        monitor.left
    };
    let y = other.top.min(bottom - height);
    (x.max(monitor.left), y.max(monitor.top))
}

/// Pick a monitor index, clamped to the last available monitor.
pub fn clamp_monitor_index(count: usize, index: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    Some(index.min(count - 1))
}

/// Convert a monitor's physical work area into logical screen coordinates.
pub fn logical_area(x: i32, y: i32, width: u32, height: u32, scale_factor: f64) -> MonitorArea {
    let scale = if scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    MonitorArea {
        left: (x as f64 / scale).round() as i32,
        top: (y as f64 / scale).round() as i32,
        width: (width as f64 / scale).round() as u32,
        height: (height as f64 / scale).round() as u32,
    }
}

/// Preferred non-sRGB surface format, falling back to the first supported format.
pub fn select_surface_format(formats: &[TextureFormat]) -> Option<TextureFormat> {
    let preferred = [TextureFormat::Bgra8Unorm, TextureFormat::Rgba8Unorm];
    for candidate in preferred {
        if formats.contains(&candidate) {
            return Some(candidate);
        }
    }
    formats
        .iter()
        .copied()
        .find(|format| {
            !matches!(
                format,
                TextureFormat::Bgra8UnormSrgb | TextureFormat::Rgba8UnormSrgb
            )
        })
        .or_else(|| formats.first().copied())
}

pub fn select_surface_format_names(formats: &[String]) -> Option<String> {
    let parsed: Vec<TextureFormat> = formats
        .iter()
        .filter_map(|name| match name.as_str() {
            "bgra8unorm" => Some(TextureFormat::Bgra8Unorm),
            "bgra8unorm-srgb" => Some(TextureFormat::Bgra8UnormSrgb),
            "rgba8unorm" => Some(TextureFormat::Rgba8Unorm),
            "rgba8unorm-srgb" => Some(TextureFormat::Rgba8UnormSrgb),
            _ => None,
        })
        .collect();
    select_surface_format(&parsed).map(|format| match format {
        TextureFormat::Bgra8Unorm => "bgra8unorm".to_string(),
        TextureFormat::Bgra8UnormSrgb => "bgra8unorm-srgb".to_string(),
        TextureFormat::Rgba8UnormSrgb => "rgba8unorm-srgb".to_string(),
        _ => "rgba8unorm".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area() -> MonitorArea {
        MonitorArea {
            left: 100,
            top: 50,
            width: 1920,
            height: 1080,
        }
    }

    #[test]
    fn position_string_corners_and_center() {
        let monitor = area();
        let size = (960, 540);
        assert_eq!(
            position_from_string(monitor, size, "UL").unwrap(),
            (100, 50)
        );
        assert_eq!(
            position_from_string(monitor, size, "UR").unwrap(),
            (1060, 50)
        );
        assert_eq!(
            position_from_string(monitor, size, "DL").unwrap(),
            (100, 590)
        );
        assert_eq!(
            position_from_string(monitor, size, "OO").unwrap(),
            (580, 320)
        );
        assert!(position_from_string(monitor, size, "XX").is_err());
    }

    #[test]
    fn monitor_containing_handles_offsets() {
        let monitors = [
            area(),
            MonitorArea {
                left: 3000,
                top: 0,
                width: 2560,
                height: 1440,
            },
        ];
        assert_eq!(monitor_containing(&monitors, 500.0, 500.0), Some(0));
        assert_eq!(monitor_containing(&monitors, 3500.0, 500.0), Some(1));
        assert_eq!(monitor_containing(&monitors, 2500.0, 500.0), None);
    }

    #[test]
    fn a_window_beside_another_covers_it_only_without_room() {
        let monitor = area();
        let other = |left, width| MonitorArea {
            left,
            top: 200,
            width,
            height: 540,
        };
        let size = (800, 600);
        assert_eq!(place_beside(monitor, other(100, 960), size), (1060, 200));
        assert_eq!(place_beside(monitor, other(1060, 960), size), (260, 200));
        assert_eq!(place_beside(monitor, other(400, 1500), size), (100, 200));
        assert_eq!(place_beside(monitor, other(200, 1500), size), (1220, 200));
        // A full-screen preview, and a window larger than the monitor
        assert_eq!(place_beside(monitor, monitor, size), (1220, 50));
        assert_eq!(place_beside(monitor, monitor, (3000, 2000)), (100, 50));
    }

    #[test]
    fn default_size_and_monitor_clamp() {
        let monitor = area();
        assert_eq!(default_size(monitor, false, 16.0 / 9.0), (960, 540));
        assert_eq!(default_size(monitor, true, 16.0 / 9.0), (1920, 1080));
        assert_eq!(clamp_monitor_index(3, 1), Some(1));
        assert_eq!(clamp_monitor_index(3, 9), Some(2));
        assert_eq!(clamp_monitor_index(0, 0), None);
    }

    #[test]
    fn surface_format_prefers_non_srgb() {
        let formats = [
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8Unorm,
        ];
        assert_eq!(
            select_surface_format(&formats),
            Some(TextureFormat::Bgra8Unorm)
        );
        let only_srgb = [TextureFormat::Rgba8UnormSrgb];
        assert_eq!(
            select_surface_format(&only_srgb),
            Some(TextureFormat::Rgba8UnormSrgb)
        );
    }

    #[test]
    fn logical_area_scales_physical_bounds() {
        assert_eq!(logical_area(0, 0, 3840, 2160, 2.0), area_with_zero());
    }

    fn area_with_zero() -> MonitorArea {
        MonitorArea {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        }
    }
}
