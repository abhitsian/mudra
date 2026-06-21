import AppKit

let outDir = CommandLine.arguments[1]
let fm = FileManager.default
try? fm.createDirectory(atPath: outDir, withIntermediateDirectories: true)

func tinted(_ symbol: String, _ px: CGFloat) -> NSImage {
    let conf = NSImage.SymbolConfiguration(pointSize: px, weight: .semibold)
    let base = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)!
        .withSymbolConfiguration(conf)!
    let out = NSImage(size: base.size)
    out.lockFocus()
    NSColor.white.set()
    let r = NSRect(origin: .zero, size: base.size)
    base.draw(in: r)
    r.fill(using: .sourceAtop)
    out.unlockFocus()
    return out
}

func icon(_ px: Int) -> Data {
    let size = CGFloat(px)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
                              bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                              colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: size, height: size)
    NSGraphicsContext.saveGraphicsState()
    let gctx = NSGraphicsContext(bitmapImageRep: rep)!
    NSGraphicsContext.current = gctx
    let ctx = gctx.cgContext

    // Background: full-bleed rounded rect with diagonal gradient (indigo -> magenta)
    let radius = size * 0.225
    let rect = CGRect(x: 0, y: 0, width: size, height: size)
    let path = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)
    ctx.saveGState()
    ctx.addPath(path); ctx.clip()
    let colors = [NSColor(srgbRed: 0.36, green: 0.16, blue: 0.66, alpha: 1).cgColor,
                  NSColor(srgbRed: 0.85, green: 0.24, blue: 0.56, alpha: 1).cgColor] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 1])!
    ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: size), end: CGPoint(x: size, y: 0), options: [])
    ctx.restoreGState()

    // Soft motion rings behind the hand (gesture ripple)
    ctx.saveGState()
    ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.16).cgColor)
    ctx.setLineWidth(size * 0.03)
    for k in 1...2 {
        let rr = size * (0.30 + CGFloat(k) * 0.10)
        ctx.addArc(center: CGPoint(x: size * 0.5, y: size * 0.47), radius: rr,
                   startAngle: .pi * 0.15, endAngle: .pi * 0.85, clockwise: false)
        ctx.strokePath()
    }
    ctx.restoreGState()

    // Hand glyph, centered
    let hand = tinted("hand.raised.fill", size * 0.5)
    let hs = hand.size
    let scale = (size * 0.5) / max(hs.width, hs.height)
    let w = hs.width * scale, h = hs.height * scale
    hand.draw(in: NSRect(x: (size - w) / 2, y: (size - h) / 2, width: w, height: h),
              from: .zero, operation: .sourceOver, fraction: 1)

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

// Emit PNGs + Contents.json for a macOS AppIcon set
struct Entry { let size: Int; let scale: Int }
let entries = [Entry(size:16,scale:1),Entry(size:16,scale:2),Entry(size:32,scale:1),Entry(size:32,scale:2),
               Entry(size:128,scale:1),Entry(size:128,scale:2),Entry(size:256,scale:1),Entry(size:256,scale:2),
               Entry(size:512,scale:1),Entry(size:512,scale:2)]
var images: [String] = []
var cache: [Int: Data] = [:]
for e in entries {
    let px = e.size * e.scale
    let data = cache[px] ?? icon(px)
    cache[px] = data
    let file = "icon_\(e.size)x\(e.size)@\(e.scale)x.png"
    try! data.write(to: URL(fileURLWithPath: outDir + "/" + file))
    images.append("{\"size\":\"\(e.size)x\(e.size)\",\"idiom\":\"mac\",\"filename\":\"\(file)\",\"scale\":\"\(e.scale)x\"}")
}
let json = "{\"images\":[\(images.joined(separator: ","))],\"info\":{\"version\":1,\"author\":\"xcode\"}}"
try! json.write(toFile: outDir + "/Contents.json", atomically: true, encoding: .utf8)
print("wrote \(entries.count) icons to \(outDir)")
