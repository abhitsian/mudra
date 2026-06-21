import SwiftUI
import CoreMotion
import AppKit
import AVFoundation
import Vision
import ApplicationServices

// MARK: - Model

struct ScreenSlot: Identifiable {
    let id: Int
    let label: String
    var angle: Double?
}

/// A bindable action = a keystroke (or None). Used by the configurable gesture binder.
struct GAction: Identifiable, Hashable {
    let id: String       // human label, also the persisted key
    let key: CGKeyCode
    let cmd: Bool, shift: Bool, opt: Bool, ctrl: Bool
    init(_ id: String, _ key: CGKeyCode, cmd: Bool = false, shift: Bool = false, opt: Bool = false, ctrl: Bool = false) {
        self.id = id; self.key = key; self.cmd = cmd; self.shift = shift; self.opt = opt; self.ctrl = ctrl
    }
    static let catalog: [GAction] = [
        GAction("None", 0),
        GAction("Close tab (⌘W)", 13, cmd: true),
        GAction("New tab (⌘T)", 17, cmd: true),
        GAction("Reopen tab (⌘⇧T)", 17, cmd: true, shift: true),
        GAction("Refresh (⌘R)", 15, cmd: true),
        GAction("Next tab (⌃⇥)", 48, ctrl: true),
        GAction("Prev tab (⌃⇧⇥)", 48, shift: true, ctrl: true),
        GAction("Back (⌘[)", 33, cmd: true),
        GAction("Forward (⌘])", 30, cmd: true),
        GAction("Copy (⌘C)", 8, cmd: true),
        GAction("Paste (⌘V)", 9, cmd: true),
        GAction("Mission Control (⌃↑)", 126, ctrl: true),
    ]
    static func by(_ id: String) -> GAction { catalog.first { $0.id == id } ?? catalog[0] }
}

// MARK: - Camera head-pose reader (absolute, drift-free)

final class CameraHeadPose: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera.pose")
    /// yawDeg, pitchDeg, faceDetected, faceArea(0..1), faceCenterX(0..1)
    var onPose: ((Double, Double, Bool, Double, Double) -> Void)?
    /// handDetected, handY(0..1), handX(0..1), extendedFingers(0..4)
    var onHand: ((Bool, Double, Double, Int) -> Void)?

    static func countExtended(_ pts: [VNHumanHandPoseObservation.JointName: VNRecognizedPoint],
                              wrist: VNRecognizedPoint) -> Int {
        func d(_ a: VNRecognizedPoint?, _ b: VNRecognizedPoint?) -> CGFloat? {
            guard let a, let b, a.confidence > 0.2, b.confidence > 0.2 else { return nil }
            return hypot(a.location.x - b.location.x, a.location.y - b.location.y)
        }
        let fingers: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName)] = [
            (.indexTip, .indexMCP), (.middleTip, .middleMCP),
            (.ringTip, .ringMCP), (.littleTip, .littleMCP)
        ]
        var count = 0
        for (tip, mcp) in fingers {
            if let dt = d(pts[tip], wrist), let dm = d(pts[mcp], wrist), dt > dm * 1.25 { count += 1 }
        }
        return count
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] ok in
            guard let self, ok else { return }
            self.queue.async { self.configureAndRun() }
        }
    }

    private func configureAndRun() {
        guard !session.isRunning else { return }
        session.beginConfiguration()
        session.sessionPreset = .medium
        if let device = AVCaptureDevice.default(for: .video),
           let input = try? AVCaptureDeviceInput(device: device),
           session.canAddInput(input) {
            session.addInput(input)
        }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }
        session.commitConfiguration()
        session.startRunning()
    }

    func stop() {
        queue.async { if self.session.isRunning { self.session.stopRunning() } }
        onPose?(0, 0, false, 0, 0.5)
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let faceReq = VNDetectFaceLandmarksRequest()
        let handReq = VNDetectHumanHandPoseRequest()
        handReq.maximumHandCount = 1
        let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up, options: [:])
        try? handler.perform([faceReq, handReq])

        // Hand (wrist position + finger count)
        var handFound = false, handY = 0.5, handX = 0.5, fingers = 0
        if let hand = handReq.results?.first,
           let pts = try? hand.recognizedPoints(.all),
           let wrist = pts[.wrist], wrist.confidence > 0.2 {
            handFound = true
            handY = Double(wrist.location.y)                     // 0..1, bottom-left origin
            handX = Double(wrist.location.x)
            fingers = Self.countExtended(pts, wrist: wrist)
        }
        DispatchQueue.main.async { self.onHand?(handFound, handY, handX, fingers) }

        // Face (head pose + presence)
        guard let face = faceReq.results?.first else {
            DispatchQueue.main.async { self.onPose?(0, 0, false, 0, 0.5) }
            return
        }
        let yaw = (face.yaw?.doubleValue ?? 0) * 180 / .pi
        let pitch = (face.pitch?.doubleValue ?? 0) * 180 / .pi
        let area = Double(face.boundingBox.width * face.boundingBox.height)
        let cx = Double(face.boundingBox.midX)
        DispatchQueue.main.async { self.onPose?(yaw, pitch, true, area, cx) }
    }
}

// MARK: - The loop: sense (AirPods + camera) -> fuse -> decide -> react

final class PostureMonitor: ObservableObject {
    private let manager = CMHeadphoneMotionManager()
    private let camera = CameraHeadPose()

    @Published var pitchDegrees = 0.0
    @Published var yawDegrees = 0.0        // FUSED yaw (drift-corrected)
    @Published var pitchDelta = 0.0
    @Published var isSlouching = false
    @Published var connected = false
    @Published var available = false
    @Published var calibrated = false

    // Camera / location
    @Published var cameraEnabled = false { didSet { cameraEnabled ? camera.start() : camera.stop() } }
    @Published var faceDetected = false
    @Published var faceArea = 0.0          // proxy for distance
    @Published var faceCenterX = 0.5

    // Cursor control
    @Published var cursorControlEnabled = false
    @Published var invertYaw = false { didSet { clearAngles() } }
    @Published var soundEnabled = true
    @Published var handScrollEnabled = false {
        didSet { if handScrollEnabled { cameraEnabled = true; ensureAccessibility(); startKeyTap() } }
    }
    @Published var invertScroll = false
    @Published var handDetected = false
    @Published var handY = 0.5
    @Published var handX = 0.5
    @Published var handFingers = 0
    @Published var invertThrowDir = false
    @Published var actionActive = false
    private var handRefX = 0.5
    private var swipeArmed = true

    // Configurable bindings: finger count (0/1/2 under ⌥) -> action label
    @Published var poseBindings: [Int: String] = [
        0: "Close tab (⌘W)", 1: "Reopen tab (⌘⇧T)", 2: "New tab (⌘T)"
    ] { didSet { saveBindings() } }
    private var poseStart: Date?
    private var poseHeld = -1
    private var lastPoseFire = Date.distantPast
    @Published var scrollActive = false
    @Published var handRefY = 0.5
    @Published var lastScrollDir = "—"
    private let scrollDeadzone = 0.03      // normalized hand travel before scrolling
    private let scrollGain = 160.0
    private let scrollKeyCode: Int64 = 54   // Right Command (exists on all Mac keyboards)
    @Published var slots: [ScreenSlot] = []
    @Published var activeScreen: Int? = nil

    // Push-to-throw (hold Right Option, aim with head, release to send window)
    @Published var pushToThrowEnabled = false {
        didSet { if pushToThrowEnabled { ensureAccessibility(); startKeyTap() } }
    }
    @Published var aiming = false
    @Published var aimTarget: Int? = nil
    @Published var axTrusted = false
    private var sourceWindow: AXUIElement?
    private var eventTap: CFMachPort?
    private let rightOptionKeyCode: Int64 = 61

    let slouchDrop = 18.0
    private let hysteresis = 8.0
    private let sustain = 1.0

    private var neutralPitch = 0.0
    private var slouchStart: Date?
    private var firstSample: Date?
    private var sortedScreens: [NSScreen] = []
    private var lastManualMove = Date.distantPast
    private var mouseMonitor: Any?
    private let manualPauseWindow = 2.0

    // Fusion state
    private var camYaw = 0.0
    private var lastCamUpdate = Date.distantPast
    private var yawOffset = 0.0
    private var haveOffset = false

    private let alertSound: NSSound? = {
        let s = NSSound(named: NSSound.Name("Submarine")); s?.volume = 1.0; return s
    }()
    func playAlert() { guard soundEnabled else { return }; alertSound?.stop(); alertSound?.play() }

    init() {
        loadBindings()
        camera.onPose = { [weak self] yaw, pitch, detected, area, cx in
            guard let self else { return }
            self.faceDetected = detected
            self.faceArea = area
            self.faceCenterX = cx
            if detected { self.camYaw = yaw; self.lastCamUpdate = Date() }
        }
        camera.onHand = { [weak self] detected, y, x, fingers in
            guard let self else { return }
            self.handDetected = detected
            self.handY = y
            self.handX = x
            self.handFingers = fingers
            self.axTrusted = AXIsProcessTrusted()
            if self.eventTap == nil && self.axTrusted { self.startKeyTap() }   // self-heal
            guard detected else { return }
            if self.scrollActive && fingers >= 3 {        // ⌘ + open hand -> scroll
                self.doHandScroll()
            }
            if self.actionActive {                        // ⌥ -> window / tab actions
                if fingers >= 3 { self.handleSwipeThrow() }
                else { self.handleDiscretePose(fingers) }
            }
        }
    }

    func start() {
        refreshScreens()
        mouseMonitor = NSEvent.addGlobalMonitorForEvents(
            matching: [.mouseMoved, .leftMouseDragged, .rightMouseDragged, .scrollWheel]
        ) { [weak self] _ in self?.lastManualMove = Date() }

        startKeyTap()

        available = manager.isDeviceMotionAvailable
        guard available else { return }
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let self, let m = motion else { return }
            self.connected = true
            self.pitchDegrees = m.attitude.pitch * 180 / .pi
            let rawYaw = m.attitude.yaw * 180 / .pi

            if self.firstSample == nil { self.firstSample = Date() }
            if !self.calibrated, let f = self.firstSample, Date().timeIntervalSince(f) > 1.5 {
                self.neutralPitch = self.pitchDegrees
                self.calibrated = true
            }
            self.pitchDelta = self.pitchDegrees - self.neutralPitch

            self.fuse(airYaw: rawYaw)          // FUSE -> sets self.yawDegrees
            self.evaluatePosture()
            self.evaluateTurn()
            if self.aiming { self.aimTarget = self.facedScreen() }
            self.axTrusted = AXIsProcessTrusted()
            if self.eventTap == nil && self.axTrusted { self.startKeyTap() }   // self-heal
        }
    }

    /// Complementary filter: AirPods give fast motion, camera removes drift.
    private func fuse(airYaw: Double) {
        let camFresh = faceDetected && Date().timeIntervalSince(lastCamUpdate) < 0.5
        if camFresh {                                   // camera removes drift (additive, never flips sign)
            let target = camYaw - airYaw
            if !haveOffset { yawOffset = target; haveOffset = true }
            else { yawOffset += (target - yawOffset) * 0.05 }
        }
        let fused = airYaw + yawOffset
        yawDegrees = invertYaw ? -fused : fused
    }

    func refreshScreens() {
        sortedScreens = NSScreen.screens.sorted { $0.frame.minX < $1.frame.minX }
        let n = sortedScreens.count
        let labels: [String]
        switch n {
        case 1: labels = ["Screen 1"]
        case 2: labels = ["Left screen", "Right screen"]
        case 3: labels = ["Left", "Center", "Right"]
        default: labels = (0..<n).map { "Screen \($0 + 1)" }
        }
        let existing = Dictionary(uniqueKeysWithValues: slots.map { ($0.id, $0.angle) })
        slots = (0..<n).map { ScreenSlot(id: $0, label: labels[$0], angle: existing[$0] ?? nil) }
    }

    func recenterPosture() { neutralPitch = pitchDegrees }
    func setAngle(for id: Int) {
        guard let i = slots.firstIndex(where: { $0.id == id }) else { return }
        slots[i].angle = yawDegrees
    }
    func clearAngles() {
        for i in slots.indices { slots[i].angle = nil }
        activeScreen = nil
    }

    private func evaluatePosture() {
        if pitchDelta < -slouchDrop {
            if slouchStart == nil { slouchStart = Date() }
            if let s = slouchStart, Date().timeIntervalSince(s) >= sustain { isSlouching = true }
        } else { slouchStart = nil; isSlouching = false }
    }

    private func evaluateTurn() {
        guard cursorControlEnabled, !aiming else { return }   // suspend cursor-jump while throwing
        guard Date().timeIntervalSince(lastManualMove) > manualPauseWindow else { return }
        let configured = slots.filter { $0.angle != nil }
        guard configured.count >= 2 else { return }
        let nearest = configured.min { abs($0.angle! - yawDegrees) < abs($1.angle! - yawDegrees) }!
        if activeScreen == nil { activeScreen = nearest.id; jump(to: nearest.id); return }
        guard nearest.id != activeScreen,
              let curAngle = slots.first(where: { $0.id == activeScreen })?.angle else { return }
        if abs(curAngle - yawDegrees) - abs(nearest.angle! - yawDegrees) > hysteresis {
            activeScreen = nearest.id
            jump(to: nearest.id)
        }
    }

    private func jump(to id: Int) {
        guard id < sortedScreens.count, let primary = NSScreen.screens.first else { return }
        let f = sortedScreens[id].frame
        CGWarpMouseCursorPosition(CGPoint(x: f.midX, y: primary.frame.height - f.midY))
        playAlert()
    }

    // MARK: - Push-to-throw

    /// Which screen the head is currently facing (nearest captured angle).
    func facedScreen() -> Int? {
        let configured = slots.filter { $0.angle != nil }
        guard !configured.isEmpty else { return nil }
        return configured.min { abs($0.angle! - yawDegrees) < abs($1.angle! - yawDegrees) }!.id
    }

    /// CGEvent tap needs only Accessibility (no Input Monitoring).
    private func startKeyTap() {
        guard AXIsProcessTrusted(), eventTap == nil else { return }
        let mask: CGEventMask = (1 << CGEventType.flagsChanged.rawValue)
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, _, event, refcon in
                let m = Unmanaged<PostureMonitor>.fromOpaque(refcon!).takeUnretainedValue()
                m.handleCGFlags(event)
                return Unmanaged.passUnretained(event)
            },
            userInfo: Unmanaged.passUnretained(self).toOpaque()
        ) else { return }
        eventTap = tap
        let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), src, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    fileprivate func handleCGFlags(_ event: CGEvent) {
        let kc = event.getIntegerValueField(.keyboardEventKeycode)
        let flags = event.flags
        DispatchQueue.main.async {
            if kc == self.rightOptionKeyCode { self.handleActionKey(flags.contains(.maskAlternate)) }
            if kc == self.scrollKeyCode { self.handleScrollKey(flags.contains(.maskCommand)) }
        }
    }

    private func handleActionKey(_ down: Bool) {            // Right ⌥ -> window / tab actions
        if handScrollEnabled {
            actionActive = down
            if down { handRefX = handX; swipeArmed = true; poseStart = nil; poseHeld = -1 }
            else { lastScrollDir = "—" }
        } else if pushToThrowEnabled {                      // legacy head-aim throw
            if down {
                aiming = true; sourceWindow = frontFocusedWindow(); aimTarget = facedScreen()
            } else if aiming {
                aiming = false
                if let t = aimTarget, let win = sourceWindow { throwWindow(win, toScreen: t) }
                sourceWindow = nil; aimTarget = nil
            }
        }
    }

    private func handleScrollKey(_ down: Bool) {
        guard handScrollEnabled else { return }
        scrollActive = down                                // Right ⌘ -> scroll only
        if down { handRefY = handY } else { lastScrollDir = "—" }
    }

    /// Open hand + ⌥: a strong horizontal swipe throws the active window to that screen.
    private func handleSwipeThrow() {
        let dx = handX - handRefX
        if swipeArmed && abs(dx) > 0.16 {
            swipeArmed = false
            // Front camera is mirrored: hand-right reads as smaller x. invert toggle fixes if needed.
            let goRight = invertThrowDir ? (dx > 0) : (dx < 0)
            lastScrollDir = goRight ? "→ right screen" : "← left screen"
            throwActiveWindowToSide(left: !goRight)
        } else if abs(dx) < 0.07 {
            swipeArmed = true                              // re-centered -> ready for next swipe
        }
    }

    private func throwActiveWindowToSide(left: Bool) {
        guard AXIsProcessTrusted(), let win = frontFocusedWindow(),
              let primary = NSScreen.screens.first,
              let target = left ? sortedScreens.first : sortedScreens.last else { return }
        moveWindow(win, toScreenFrame: target.frame, primaryHeight: primary.frame.height)
        playAlert()
    }

    /// Fires once per deliberate pose (dwell + cooldown), running the user-bound action.
    private func handleDiscretePose(_ fingers: Int) {
        guard fingers <= 2 else { return }
        let now = Date()
        if poseHeld != fingers { poseHeld = fingers; poseStart = now; return }   // pose changed -> restart timer
        guard let s = poseStart,
              now.timeIntervalSince(s) > 0.4,
              now.timeIntervalSince(lastPoseFire) > 1.2 else { return }
        lastPoseFire = now
        poseStart = now                                                          // require re-pose to refire
        let action = GAction.by(poseBindings[fingers] ?? "None")
        guard action.key != 0 else { lastScrollDir = "—"; return }
        lastScrollDir = action.id
        sendKey(action.key, cmd: action.cmd, shift: action.shift, opt: action.opt, ctrl: action.ctrl)
    }

    private func sendKey(_ key: CGKeyCode, cmd: Bool = false, shift: Bool = false,
                         opt: Bool = false, ctrl: Bool = false) {
        let src = CGEventSource(stateID: .hidSystemState)
        var flags = CGEventFlags()
        if cmd { flags.insert(.maskCommand) }
        if shift { flags.insert(.maskShift) }
        if opt { flags.insert(.maskAlternate) }
        if ctrl { flags.insert(.maskControl) }
        let down = CGEvent(keyboardEventSource: src, virtualKey: key, keyDown: true); down?.flags = flags
        let up = CGEvent(keyboardEventSource: src, virtualKey: key, keyDown: false); up?.flags = flags
        down?.post(tap: .cghidEventTap)
        up?.post(tap: .cghidEventTap)
        playAlert()
    }

    private func loadBindings() {
        if let d = UserDefaults.standard.dictionary(forKey: "poseBindings") as? [String: String] {
            var m: [Int: String] = [:]
            for (k, v) in d { if let i = Int(k) { m[i] = v } }
            if !m.isEmpty { poseBindings = m }
        }
    }
    private func saveBindings() {
        let d = Dictionary(uniqueKeysWithValues: poseBindings.map { (String($0.key), $0.value) })
        UserDefaults.standard.set(d, forKey: "poseBindings")
    }

    private func doHandScroll() {
        let delta = handY - handRefY                        // hand up -> positive (bottom-left origin)
        guard abs(delta) > scrollDeadzone else { lastScrollDir = "hold still"; return }
        let over = delta > 0 ? delta - scrollDeadzone : delta + scrollDeadzone
        lastScrollDir = over > 0 ? "↑ up" : "↓ down"
        var dy = Int32((invertScroll ? -over : over) * scrollGain)
        if dy == 0 { dy = over > 0 ? 1 : -1 }
        let src = CGEventSource(stateID: .hidSystemState)
        if let ev = CGEvent(scrollWheelEvent2Source: src, units: .pixel, wheelCount: 1,
                            wheel1: dy, wheel2: 0, wheel3: 0) {
            ev.flags = CGEventFlags(rawValue: 0)   // strip ⌘ so Chrome scrolls instead of zooming
            ev.post(tap: .cghidEventTap)
        }
    }

    private func throwWindow(_ axWin: AXUIElement, toScreen id: Int) {
        guard AXIsProcessTrusted() else { ensureAccessibility(); return }
        guard id < sortedScreens.count, let primary = NSScreen.screens.first else { return }
        moveWindow(axWin, toScreenFrame: sortedScreens[id].frame, primaryHeight: primary.frame.height)
        playAlert()
    }

    /// The focused window of the app you're working in (never the tracker itself).
    private func frontFocusedWindow() -> AXUIElement? {
        guard let app = NSWorkspace.shared.frontmostApplication,
              app.bundleIdentifier != Bundle.main.bundleIdentifier else { return nil }
        let axApp = AXUIElementCreateApplication(app.processIdentifier)
        var winRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
              let w = winRef else { return nil }
        return (w as! AXUIElement)
    }

    private func moveWindow(_ axWin: AXUIElement, toScreenFrame f: CGRect, primaryHeight: CGFloat) {
        var size = CGSize(width: 900, height: 650)
        var sizeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(axWin, kAXSizeAttribute as CFString, &sizeRef) == .success {
            AXValueGetValue(sizeRef as! AXValue, .cgSize, &size)
        }
        size.width = min(size.width, f.width)
        size.height = min(size.height, f.height)
        let axX = f.midX - size.width / 2
        let cocoaTopY = f.midY + size.height / 2
        let axY = primaryHeight - cocoaTopY
        var newPos = CGPoint(x: axX, y: axY)
        if let posVal = AXValueCreate(.cgPoint, &newPos) {
            AXUIElementSetAttributeValue(axWin, kAXPositionAttribute as CFString, posVal)
        }
    }

    @discardableResult
    private func ensureAccessibility() -> Bool {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        let trusted = AXIsProcessTrustedWithOptions(opts)
        if !trusted { openAccessibilitySettings() }
        return trusted
    }

    func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }
    func openInputMonitoringSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent") {
            NSWorkspace.shared.open(url)
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
        camera.stop()
        if let m = mouseMonitor { NSEvent.removeMonitor(m); mouseMonitor = nil }
        if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: false); eventTap = nil }
        connected = false
    }

    func aimLabel() -> String {
        guard let t = aimTarget, let s = slots.first(where: { $0.id == t }) else { return "—" }
        return s.label
    }
    func facedLabel() -> String {
        guard let t = facedScreen(), let s = slots.first(where: { $0.id == t }) else { return "—" }
        return s.label
    }

    // Viewer geometry
    var meterCenter: Double {
        let a = slots.compactMap { $0.angle }
        return a.isEmpty ? 0 : a.reduce(0, +) / Double(a.count)
    }
    var meterRange: Double {
        let a = slots.compactMap { $0.angle }
        guard !a.isEmpty else { return 45 }
        let c = meterCenter
        return max(35, (a.map { abs($0 - c) }.max() ?? 30) + 18)
    }
    var distanceLabel: String {
        guard faceDetected else { return "—" }
        if faceArea > 0.14 { return "close" }
        if faceArea > 0.06 { return "good distance" }
        return "far"
    }
}

// MARK: - Live yaw viewer

struct YawMeter: View {
    let yaw: Double
    let center: Double
    let range: Double
    let slots: [ScreenSlot]
    let active: Int?

    private func x(_ value: Double, _ width: CGFloat) -> CGFloat {
        let half = width / 2
        let clamped = min(max(value - center, -range), range)
        return half + CGFloat(clamped / range) * half
    }

    var body: some View {
        VStack(spacing: 6) {
            GeometryReader { geo in
                let w = geo.size.width
                ZStack {
                    Capsule().fill(Color.secondary.opacity(0.12)).frame(height: 16)
                    ForEach(slots) { s in
                        if let a = s.angle {
                            VStack(spacing: 2) {
                                Rectangle()
                                    .fill(s.id == active ? Color.green : Color.orange.opacity(0.7))
                                    .frame(width: 3, height: 30)
                                Text("\(s.id + 1)").font(.caption2.bold())
                                    .foregroundStyle(s.id == active ? .green : .secondary)
                            }
                            .position(x: x(a, w), y: geo.size.height / 2)
                        }
                    }
                    Circle().fill(Color.accentColor)
                        .frame(width: 22, height: 22)
                        .position(x: x(yaw, w), y: geo.size.height / 2)
                        .animation(.easeOut(duration: 0.06), value: yaw)
                }
            }
            .frame(height: 48)
            Text("Blue dot = your head. Numbered ticks = your monitors.")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }
}

// MARK: - Live hand-height viewer

struct HandBar: View {
    let y: Double          // 0..1, 1 = top
    let refY: Double
    let active: Bool
    var body: some View {
        GeometryReader { geo in
            let h = geo.size.height
            ZStack {
                Capsule().fill(Color.secondary.opacity(0.15)).frame(width: 18)
                Rectangle().fill(Color.orange).frame(width: 28, height: 2)   // reference
                    .position(x: geo.size.width / 2, y: h - CGFloat(refY) * h)
                Circle().fill(active ? Color.green : Color.accentColor)       // live hand
                    .frame(width: 20, height: 20)
                    .position(x: geo.size.width / 2, y: h - CGFloat(y) * h)
                    .animation(.easeOut(duration: 0.05), value: y)
            }
        }
        .frame(width: 44, height: 120)
    }
}

// MARK: - Main dashboard

struct ContentView: View {
    @StateObject private var monitor = PostureMonitor()

    var body: some View {
        TabView {
            gesturesTab.tabItem { Label("Gestures", systemImage: "hand.raised.fill") }
            trackingTab.tabItem { Label("Tracking", systemImage: "person.fill.viewfinder") }
            settingsTab.tabItem { Label("Settings", systemImage: "gearshape.fill") }
        }
        .frame(width: 440, height: 600)
        .onAppear { monitor.start() }
        .onDisappear { monitor.stop() }
    }

    // MARK: Gestures tab

    private var gesturesTab: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Hand Gestures").font(.title2.bold())
                Toggle("Enable hand gestures (⌘ = scroll · ⌥ = actions)", isOn: $monitor.handScrollEnabled)

                if monitor.handScrollEnabled {
                    HStack(alignment: .center, spacing: 16) {
                        HandBar(y: monitor.handY,
                                refY: monitor.scrollActive ? monitor.handRefY : monitor.handY,
                                active: monitor.scrollActive || monitor.actionActive)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(monitor.handDetected ? "hand: detected ✓" : "hand: NOT seen")
                                .foregroundStyle(monitor.handDetected ? .green : .red)
                            Text("fingers: \(monitor.handFingers)")
                            Text("⌘ scroll: \(monitor.scrollActive ? "HELD ✓" : "—")")
                                .foregroundStyle(monitor.scrollActive ? .green : .secondary)
                            Text("⌥ actions: \(monitor.actionActive ? "HELD ✓" : "—")")
                                .foregroundStyle(monitor.actionActive ? .green : .secondary)
                            Text("last: \(monitor.lastScrollDir)")
                            Text("Accessibility: \(monitor.axTrusted ? "✓" : "NOT granted")")
                                .foregroundStyle(monitor.axTrusted ? .green : .red)
                        }
                        .font(.system(size: 11, design: .monospaced))
                    }
                    if !monitor.axTrusted {
                        Button("Grant Accessibility ⚙") { monitor.openAccessibilitySettings() }
                            .controlSize(.small)
                    }

                    GroupBox("Motion gestures (fixed)") {
                        VStack(alignment: .leading, spacing: 4) {
                            Label("Hold ⌘ + open hand ↑/↓  →  scroll", systemImage: "arrow.up.arrow.down")
                            Label("Hold ⌥ + open hand swipe ←/→  →  throw window to that screen", systemImage: "arrow.left.arrow.right")
                        }
                        .font(.caption)
                        HStack(spacing: 16) {
                            Toggle("Invert scroll", isOn: $monitor.invertScroll)
                            Toggle("Invert throw L/R", isOn: $monitor.invertThrowDir)
                        }.font(.caption)
                    }

                    GroupBox("Pose actions (hold ⌥) — bind your own") {
                        binderRow(0, emoji: "✊", name: "Fist")
                        binderRow(1, emoji: "☝️", name: "One finger")
                        binderRow(2, emoji: "✌️", name: "Two fingers")
                    }
                } else {
                    Text("Turn this on to control your Mac with hand gestures via the camera. You'll be asked for Camera and Accessibility once.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(20)
        }
    }

    private func binderRow(_ fingers: Int, emoji: String, name: String) -> some View {
        HStack {
            Text(emoji)
            Text(name).font(.callout)
            Spacer()
            Picker("", selection: Binding(
                get: { monitor.poseBindings[fingers] ?? "None" },
                set: { monitor.poseBindings[fingers] = $0 }
            )) {
                ForEach(GAction.catalog) { Text($0.id).tag($0.id) }
            }
            .labelsHidden()
            .frame(width: 180)
        }
    }

    // MARK: Tracking tab

    private var trackingTab: some View {
        ScrollView {
            VStack(spacing: 16) {
                Text("Head Tracking").font(.title2.bold())
                ZStack {
                    Circle()
                        .fill(monitor.isSlouching ? Color.red.opacity(0.15) : Color.green.opacity(0.15))
                        .frame(width: 110, height: 110)
                    VStack(spacing: 2) {
                        Text(String(format: "%.0f°", monitor.pitchDelta))
                            .font(.system(size: 30, weight: .bold, design: .rounded))
                            .contentTransition(.numericText())
                        Text(monitor.isSlouching ? "Sit up!" : "Good").font(.caption)
                            .foregroundStyle(monitor.isSlouching ? .red : .green)
                    }
                }
                .animation(.easeInOut(duration: 0.2), value: monitor.isSlouching)

                Group {
                    if !monitor.available { Text("No motion sensor — needs AirPods Pro / 3rd gen / Max.").foregroundStyle(.red) }
                    else if !monitor.connected { Text("Connect AirPods to this Mac and wear them…") }
                    else { Text("Tracking live ✓").foregroundStyle(.green) }
                }.font(.footnote).multilineTextAlignment(.center)

                GroupBox {
                    Toggle("Camera drift-correction (on-device)", isOn: $monitor.cameraEnabled)
                    if monitor.cameraEnabled {
                        HStack(spacing: 14) {
                            Label(monitor.faceDetected ? "face ✓" : "no face",
                                  systemImage: monitor.faceDetected ? "person.fill.checkmark" : "person.slash")
                                .foregroundStyle(monitor.faceDetected ? .green : .secondary)
                            Text("distance: \(monitor.distanceLabel)")
                        }.font(.caption)
                    }
                }

                YawMeter(yaw: monitor.yawDegrees, center: monitor.meterCenter,
                         range: monitor.meterRange, slots: monitor.slots, active: monitor.activeScreen)

                GroupBox("Set each monitor's angle") {
                    ForEach(monitor.slots) { s in
                        HStack {
                            Text(s.label).font(.callout)
                            Spacer()
                            if let a = s.angle { Text(String(format: "%.0f°", a)).font(.callout.monospaced()).foregroundStyle(.green) }
                            else { Text("not set").font(.caption).foregroundStyle(.secondary) }
                            Button("Look → Set") { monitor.setAngle(for: s.id) }.disabled(!monitor.connected)
                        }
                    }
                }
                HStack(spacing: 12) {
                    Button("Clear angles") { monitor.clearAngles() }
                    Button("Recenter posture") { monitor.recenterPosture() }.disabled(!monitor.connected)
                }.controlSize(.small)
                Spacer(minLength: 0)
            }
            .padding(20)
        }
    }

    // MARK: Settings tab

    private var settingsTab: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Settings").font(.title2.bold())
                Toggle("Play sound on action", isOn: $monitor.soundEnabled)
                Toggle("Invert head direction (if mirrored)", isOn: $monitor.invertYaw)

                GroupBox("Head cursor (optional)") {
                    Toggle("Move cursor to the monitor I look at", isOn: $monitor.cursorControlEnabled)
                        .disabled(!monitor.connected || monitor.slots.compactMap { $0.angle }.count < 2)
                    Toggle("Push-to-throw window (hold ⌥ + head)", isOn: $monitor.pushToThrowEnabled)
                        .disabled(!monitor.connected)
                    Text("Legacy head-aim throw. The hand-swipe throw (Gestures tab) is the newer way.")
                        .font(.caption2).foregroundStyle(.secondary)
                }

                GroupBox("Permissions") {
                    HStack {
                        Text("Accessibility: \(monitor.axTrusted ? "granted ✓" : "not granted")")
                            .foregroundStyle(monitor.axTrusted ? .green : .red).font(.caption)
                        Spacer()
                        Button("Open ⚙") { monitor.openAccessibilitySettings() }.controlSize(.small)
                    }
                }
                Button("Test sound") { monitor.playAlert() }.controlSize(.small)
                Text("Touch the trackpad anytime to take over — head control pauses ~2s, then resumes.")
                    .font(.caption2).foregroundStyle(.secondary)
                Spacer(minLength: 0)
            }
            .padding(20)
        }
    }
}

#Preview {
    ContentView()
}
