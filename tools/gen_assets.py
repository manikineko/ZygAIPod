#!/usr/bin/env python3
"""Generates classic iOS 6 Retina icons and launch screens for ZygAIPod (A1367).
Uses only the Python standard library (struct + zlib).
"""
import math
import os
import struct
import zlib


def write_png(path, width, height, rgb_bytes):
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def clamp(v):
    return 0 if v < 0 else (255 if v > 255 else int(v))


def make_icon(size, path):
    """Rich classic iOS 6 blue glossy icon with a crisp white chat-bubble + Z glyph."""
    buf = bytearray(size * size * 3)
    cx, cy = size * 0.5, size * 0.5
    for y in range(size):
        ny = y / float(size - 1)
        for x in range(size):
            nx = x / float(size - 1)
            # Deep classic iOS 6 royal/steel-blue vertical gradient + radial glow
            dx = nx - 0.5
            dy = ny - 0.35
            radial = max(0.0, 1.0 - math.sqrt(dx * dx + dy * dy) * 1.35)
            r = 28 + 38 * (1.0 - ny) + 32 * radial
            g = 78 + 82 * (1.0 - ny) + 46 * radial
            b = 158 + 75 * (1.0 - ny) + 36 * radial

            # Subtle metallic inner border
            edge = min(nx, 1.0 - nx, ny, 1.0 - ny)
            if edge < 0.04:
                shade = 0.72 + 0.28 * (edge / 0.04)
                r *= shade
                g *= shade
                b *= shade

            # White speech bubble emblem centered in the icon
            bx = (nx - 0.50) / 0.34
            by = (ny - 0.47) / 0.28
            in_bubble = (bx * bx + by * by) <= 1.0
            # Small speech tail at bottom-left
            in_tail = (
                0.24 <= nx <= 0.42
                and 0.64 <= ny <= 0.80
                and (ny - 0.64) <= (0.42 - nx) * 0.95
                and (nx - 0.24) >= (ny - 0.64) * 0.25
            )
            # Subtle drop shadow under bubble
            sbx = (nx - 0.50) / 0.35
            sby = (ny - 0.51) / 0.29
            in_shadow = (sbx * sbx + sby * sby) <= 1.0 and not in_bubble

            if in_shadow:
                r *= 0.68
                g *= 0.68
                b *= 0.68

            if in_bubble or in_tail:
                # Subtle pearl gradient inside the white bubble
                r = 248 - 18 * ny
                g = 250 - 15 * ny
                b = 255 - 8 * ny

                # Crisp bold "Z" glyph inside the speech bubble
                zx0, zx1 = 0.35, 0.65
                zy0, zy1 = 0.34, 0.60
                thick = 0.058
                in_z = False
                if zx0 <= nx <= zx1 and zy0 <= ny <= zy1:
                    if ny <= zy0 + thick or ny >= zy1 - thick:
                        in_z = True
                    else:
                        # Diagonal from (zx1, zy0) to (zx0, zy1)
                        t = (ny - zy0) / (zy1 - zy0)
                        diag_x = zx1 - t * (zx1 - zx0)
                        if abs(nx - diag_x) <= thick * 0.85:
                            in_z = True
                if in_z:
                    r, g, b = 26, 86, 178

            idx = (y * size + x) * 3
            buf[idx] = clamp(r)
            buf[idx + 1] = clamp(g)
            buf[idx + 2] = clamp(b)

    write_png(path, size, size, buf)


def make_launch(width, height, path):
    """Classic iOS 6 launch screen matching nav bar + Messages gray background."""
    scale = width // 320
    nav_h = (20 + 44) * scale
    bar_h = 44 * scale
    buf = bytearray(width * height * 3)
    for y in range(height):
        if y < 20 * scale:
            # Classic black/translucent status bar region
            r, g, b = 18, 22, 28
        elif y < nav_h:
            # Classic iOS 6 steel-blue navigation bar gradient
            t = (y - 20 * scale) / float(44 * scale)
            r = clamp(92 - 42 * t)
            g = clamp(134 - 44 * t)
            b = clamp(188 - 42 * t)
            if y < 20 * scale + scale:
                r, g, b = 135, 172, 215
            elif y >= nav_h - scale:
                r, g, b = 34, 56, 88
        elif y >= height - bar_h:
            # Classic iOS 6 silver bottom input bar
            t = (y - (height - bar_h)) / float(bar_h)
            r = clamp(232 - 38 * t)
            g = clamp(235 - 35 * t)
            b = clamp(240 - 30 * t)
            if y == height - bar_h:
                r, g, b = 148, 158, 170
        else:
            # Classic iOS 6 Messages background (#DBE2ED)
            r, g, b = 219, 226, 237

        row = bytes([r, g, b]) * width
        buf[y * width * 3 : (y + 1) * width * 3] = row

    write_png(path, width, height, buf)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "ios", "Resources")
    make_icon(57, os.path.join(out_dir, "Icon.png"))
    make_icon(114, os.path.join(out_dir, "Icon@2x.png"))
    make_launch(320, 480, os.path.join(out_dir, "Default.png"))
    make_launch(640, 960, os.path.join(out_dir, "Default@2x.png"))
    print("Generated Icon.png, Icon@2x.png, Default.png, Default@2x.png")
