//! Radiance `.hdr` pictures, the usual format of free sky panoramas.

/// Half-float RGBA pixels in rows from the top, linear light.
#[derive(Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u16>,
}

/// The largest finite half float.
const MOST: u16 = 0x7BFF;
const ONE: u16 = 0x3C00;

pub fn decode(data: &[u8]) -> Result<Picture, String> {
    if !data.starts_with(b"#?") {
        return Err("this is not a Radiance .hdr file".to_string());
    }
    let mut rest = data;
    let mut line = || -> Result<String, String> {
        let end = rest.iter().position(|&byte| byte == b'\n');
        let end = end.ok_or("the .hdr file ends within its header")?;
        let text = String::from_utf8_lossy(&rest[..end]).trim().to_string();
        rest = &rest[end + 1..];
        Ok(text)
    };
    loop {
        let text = line()?;
        if text.is_empty() {
            break;
        }
        if let Some(format) = text.strip_prefix("FORMAT=")
            && format != "32-bit_rle_rgbe"
        {
            return Err(format!("the .hdr format {format} is not supported"));
        }
    }
    let size = line()?;
    let (width, height) = match size.split_whitespace().collect::<Vec<_>>()[..] {
        ["-Y", height, "+X", width] => (width.parse::<u32>(), height.parse::<u32>()),
        _ => return Err(format!("the .hdr orientation {size:?} is not supported")),
    };
    let (Ok(width @ 1..=65535), Ok(height @ 1..=65535)) = (width, height) else {
        return Err(format!("the .hdr file has an impossible size: {size}"));
    };

    let columns = width as usize;
    let mut pixels = Vec::new();
    let mut row = vec![[0u8; 4]; columns];
    for _ in 0..height {
        read_row(&mut rest, &mut row).ok_or("the .hdr file is damaged or cut off")?;
        for &[r, g, b, exponent] in &row {
            // Also right for the exponent 0, which stands for black
            let scale = if exponent == 0 {
                0.0
            } else {
                2f32.powi(i32::from(exponent) - 136)
            };
            pixels.extend([r, g, b].map(|channel| half(f32::from(channel) * scale)));
            pixels.push(ONE);
        }
    }
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

fn take<'a>(rest: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (taken, left) = rest.split_at_checked(count)?;
    *rest = left;
    Some(taken)
}

fn read_row(rest: &mut &[u8], row: &mut [[u8; 4]]) -> Option<()> {
    let columns = row.len();
    let marker = [2, 2, (columns >> 8) as u8, columns as u8];
    if !(8..32768).contains(&columns) || !rest.starts_with(&marker) {
        return read_plain_row(rest, row);
    }
    take(rest, 4)?;
    // Each channel on its own, in runs
    for channel in 0..4 {
        let mut at = 0;
        while at < columns {
            let count = usize::from(take(rest, 1)?[0]);
            let repeated = count > 128;
            let count = if repeated { count - 128 } else { count };
            let values = take(rest, if repeated { 1 } else { count })?;
            let pixels = row.get_mut(at..at + count).filter(|_| count > 0)?;
            for (index, pixel) in pixels.iter_mut().enumerate() {
                pixel[channel] = values[if repeated { 0 } else { index }];
            }
            at += count;
        }
    }
    Some(())
}

/// Whole pixels, where (1, 1, 1, n) repeats the one before n times.
fn read_plain_row(rest: &mut &[u8], row: &mut [[u8; 4]]) -> Option<()> {
    let mut at = 0;
    let mut shift = 0;
    while at < row.len() {
        let pixel: [u8; 4] = take(rest, 4)?.try_into().ok()?;
        if pixel[..3] == [1, 1, 1] {
            let count = usize::from(pixel[3]).checked_shl(shift)?;
            let before = *row.get(at.checked_sub(1)?)?;
            row.get_mut(at..at.checked_add(count)?)?.fill(before);
            at += count;
            shift += 8;
        } else {
            row[at] = pixel;
            at += 1;
            shift = 0;
        }
    }
    Some(())
}

/// A light, which is never negative, as a half float. Too bright a one becomes the largest.
fn half(light: f32) -> u16 {
    if light >= 65504.0 {
        MOST
    } else if light < 2f32.powi(-14) {
        (light * 2f32.powi(24)).round() as u16
    } else {
        // The exponents count from 127 and from 15
        (((light.to_bits() + 0x1000) >> 13) - (112 << 10)) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(width: usize, height: usize, rows: &[u8]) -> Vec<u8> {
        let header =
            format!("#?RADIANCE\n# made\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n");
        [header.as_bytes(), rows].concat()
    }

    #[test]
    fn decodes_plain_and_packed_rows() {
        // 1.0, 0.5 and 0, then a repeat of it, then black
        let plain = decode(&file(4, 1, &[128, 64, 0, 129, 1, 1, 1, 2, 9, 9, 9, 0])).unwrap();
        let first = [ONE, 0x3800, 0, ONE];
        assert_eq!((plain.width, plain.height), (4, 1));
        assert_eq!(plain.pixels[..12], [first, first, first].concat());
        assert_eq!(plain.pixels[12..], [0, 0, 0, ONE]);

        let mut packed = vec![2, 2, 0, 8];
        packed.extend([136, 128]); // red: a run of 8
        packed.extend([8, 0, 1, 2, 3, 4, 5, 6, 128]); // green: 8 values
        packed.extend([136, 0, 136, 129]);
        let packed = decode(&file(8, 1, &packed)).unwrap();
        assert_eq!(packed.pixels[0..4], [ONE, 0, 0, ONE]);
        assert_eq!(packed.pixels[28..32], [ONE, ONE, 0, ONE]);
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        assert!(decode(b"\x89PNG").is_err());
        assert!(decode(b"#?RADIANCE\n").is_err());
        assert!(decode(&file(8, 2, &[2, 2, 0, 8, 255, 1])).is_err());
        assert!(decode(&file(8, 1, &[2, 2, 0, 8, 0, 0, 0, 0])).is_err());
        assert!(decode(b"#?RADIANCE\n\n+Y 1 +X 1\n\0\0\0\0").is_err());
    }

    #[test]
    fn half_floats_round_and_stay_finite() {
        assert_eq!(half(0.0), 0);
        assert_eq!(half(2f32.powi(-24)), 1);
        assert_eq!(half(2f32.powi(-14)), 0x0400);
        assert_eq!(half(1.0), ONE);
        assert_eq!(half(65503.0), MOST);
        assert_eq!(half(1e9), MOST);
    }
}
