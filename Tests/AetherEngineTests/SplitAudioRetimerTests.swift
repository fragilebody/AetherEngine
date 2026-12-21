import XCTest
@testable import AetherEngine

/// Demuxed HLS audio whose PES timestamps were rounded to milliseconds crackles under AVPlayer, which
/// honours every one of them. `SplitAudioRetimer` puts them back on the sample grid; these tests pin
/// the TS walk, the grid arithmetic, the refusals, and the playlist side.
final class SplitAudioRetimerTests: XCTestCase {

    // MARK: - Synthetic MPEG-TS

    private static let audioPID = 0x101
    private static let pmtPID = 0x1000

    /// One ADTS AAC-LC frame of `payload` bytes at the given sample-rate index (4 = 44.1 kHz).
    private static func adtsFrame(payload: Int = 40, rateIndex: Int = 4) -> [UInt8] {
        let length = payload + 7
        var frame: [UInt8] = [
            0xFF, 0xF1,
            UInt8(0x40 | (rateIndex << 2) | 0x00),          // profile LC, rate, channel bit 2 = 0
            UInt8(0x80 | ((length >> 11) & 0x03)),          // 2 channels
            UInt8((length >> 3) & 0xFF),
            UInt8(((length & 0x07) << 5) | 0x1F),
            0xFC,
        ]
        frame += [UInt8](repeating: 0x21, count: payload)
        return frame
    }

    private static func timestamp(_ value: Int64, prefix: UInt8) -> [UInt8] {
        [prefix << 4 | UInt8((value >> 29) & 0x0E) | 0x01,
         UInt8((value >> 22) & 0xFF),
         UInt8((value >> 14) & 0xFE) | 0x01,
         UInt8((value >> 7) & 0xFF),
         UInt8((value << 1) & 0xFE) | 0x01]
    }

    private static func psiPacket(pid: Int, section: [UInt8]) -> [UInt8] {
        var packet: [UInt8] = [0x47, UInt8(0x40 | (pid >> 8)), UInt8(pid & 0xFF), 0x10, 0x00]
        packet += section
        packet += [UInt8](repeating: 0xFF, count: 188 - packet.count)
        return packet
    }

    private static var pat: [UInt8] {
        // table 0, length 13: ts id, version, section numbers, one program -> PMT PID, CRC (unchecked).
        psiPacket(pid: 0, section: [0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00,
                                    0x00, 0x01, UInt8(0xE0 | (pmtPID >> 8)), UInt8(pmtPID & 0xFF),
                                    0, 0, 0, 0])
    }

    private static func pmt(streamType: UInt8 = 0x0F) -> [UInt8] {
        psiPacket(pid: pmtPID, section: [0x02, 0xB0, 0x12, 0x00, 0x01, 0xC1, 0x00, 0x00,
                                         UInt8(0xE0 | (audioPID >> 8)), UInt8(audioPID & 0xFF), 0xF0, 0x00,
                                         streamType, UInt8(0xE0 | (audioPID >> 8)), UInt8(audioPID & 0xFF), 0xF0, 0x00,
                                         0, 0, 0, 0])
    }

    /// Splits one PES into 188-byte packets, padding the last with an adaptation field.
    private static func pesPackets(_ pes: [UInt8], continuity: inout UInt8) -> [UInt8] {
        var out: [UInt8] = []
        var offset = 0
        var first = true
        while offset < pes.count {
            let remaining = pes.count - offset
            var header: [UInt8] = [0x47, UInt8((first ? 0x40 : 0) | (audioPID >> 8)), UInt8(audioPID & 0xFF)]
            if remaining >= 184 {
                header.append(0x10 | continuity)
                out += header + pes[offset..<offset + 184]
                offset += 184
            } else {
                let stuffing = 184 - remaining
                header.append(0x30 | continuity)
                var adaptation: [UInt8] = [UInt8(stuffing - 1)]
                if stuffing > 1 { adaptation.append(0x00); adaptation += [UInt8](repeating: 0xFF, count: stuffing - 2) }
                out += header + adaptation + pes[offset...]
                offset = pes.count
            }
            continuity = (continuity + 1) & 0x0F
            first = false
        }
        return out
    }

    /// A segment of `pesCount` PES, `framesPerPES` frames each, stamped by `stamp(i, ideal)`.
    private static func segment(pesCount: Int = 12, framesPerPES: Int = 3, rateIndex: Int = 4,
                                sampleRate: Double = 44_100, startFrame: Int = 0, withDTS: Bool = false,
                                streamType: UInt8 = 0x0F, base: Int64 = 126_000,
                                stamp: (Int, Int64) -> Int64 = { _, ideal in ideal }) -> Data {
        var bytes = pat + pmt(streamType: streamType)
        var continuity: UInt8 = 0
        for index in 0..<pesCount {
            let frame = startFrame + index * framesPerPES
            let ideal = base + Int64((Double(frame) * 1024 * 90_000 / sampleRate).rounded())
            let value = stamp(index, ideal)
            var payload: [UInt8] = []
            for _ in 0..<framesPerPES { payload += adtsFrame(rateIndex: rateIndex) }
            let headerData = withDTS ? timestamp(value, prefix: 3) + timestamp(value, prefix: 1)
                : timestamp(value, prefix: 2)
            let pesLength = 3 + headerData.count + payload.count
            var pes: [UInt8] = [0, 0, 1, 0xC0, UInt8(pesLength >> 8), UInt8(pesLength & 0xFF),
                                0x80, withDTS ? 0xC0 : 0x80, UInt8(headerData.count)]
            pes += headerData + payload
            bytes += pesPackets(pes, continuity: &continuity)
        }
        return Data(bytes)
    }

    private static func ideal(_ frame: Int, base: Int64 = 126_000, rate: Double = 44_100) -> Int64 {
        base + Int64((Double(frame) * 1024 * 90_000 / rate).rounded())
    }

    /// Rounds a 90 kHz value to whole milliseconds, the way a 1 ms-timebase remux stamps it.
    private static func millisecondRounded(_ value: Int64) -> Int64 {
        Int64((Double(value) / 90).rounded()) * 90
    }

    // MARK: - Re-timing

    func testMillisecondRoundedStampsLandOnTheSampleGrid() throws {
        var data = Self.segment { _, ideal in Self.millisecondRounded(ideal) }
        let before = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertNotEqual(before, (0..<12).map { Self.ideal($0 * 3) }, "fixture should be off the grid")

        guard case .retimed(let count, let largest) = SplitAudioRetimer.retime(&data, anchor: Self.ideal(0))
        else { return XCTFail("expected a re-time") }
        XCTAssertEqual(count, 12)
        XCTAssertLessThanOrEqual(largest, 45)
        let after = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertEqual(after, (0..<12).map { Self.ideal($0 * 3) })
    }

    func testDTSIsRewrittenAlongWithPTS() throws {
        var data = Self.segment(withDTS: true) { index, ideal in ideal + (index.isMultiple(of: 2) ? 40 : -40) }
        guard case .retimed = SplitAudioRetimer.retime(&data, anchor: Self.ideal(0)) else { return XCTFail() }
        let scan = try XCTUnwrap(SplitAudioRetimer.scan(data))
        XCTAssertEqual(scan.pes.map(\.pts), (0..<12).map { Self.ideal($0 * 3) })
        // Read the DTS fields back the same way, through a fresh parse of their bytes.
        data.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for (pes, expected) in zip(scan.pes, (0..<12).map { Self.ideal($0 * 3) }) {
                let offset = try! XCTUnwrap(pes.dtsOffset)
                XCTAssertEqual(bytes[offset] >> 4, 1, "DTS prefix kept")
                XCTAssertEqual(bytes[pes.ptsOffset] >> 4, 3, "PTS prefix kept")
                let b = (0..<5).map { Int64(bytes[offset + $0]) }
                let dts = ((b[0] >> 1) & 0x07) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1
                XCTAssertEqual(dts, expected)
            }
        }
    }

    /// A segment fetched on its own after a seek must get the timestamps it would have had in sequence.
    func testLaterSegmentSnapsToTheAnchorsGrid() throws {
        let startFrame = 2_583          // about 60 s in
        var data = Self.segment(startFrame: startFrame) { _, ideal in Self.millisecondRounded(ideal) }
        _ = SplitAudioRetimer.retime(&data, anchor: Self.ideal(0))
        let after = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertEqual(after, (0..<12).map { Self.ideal(startFrame + $0 * 3) })
    }

    func testWithoutAnAnchorTheSegmentsOwnFirstStampIsUsed() throws {
        var data = Self.segment { _, ideal in Self.millisecondRounded(ideal) }
        let first = try XCTUnwrap(SplitAudioRetimer.firstAudioPTS(in: data))
        _ = SplitAudioRetimer.retime(&data, anchor: nil)
        let after = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertEqual(after.first, first)
        for (index, value) in after.enumerated() {
            XCTAssertEqual(value, first + Int64((Double(index * 3) * 1024 * 90_000 / 44_100).rounded()))
        }
    }

    func testOnGridSegmentIsNotRewritten() {
        var data = Self.segment()
        let original = data
        XCTAssertEqual(SplitAudioRetimer.retime(&data, anchor: Self.ideal(0)), .alreadyOnGrid(pesCount: 12))
        XCTAssertEqual(data, original)
    }

    func testRealGapIsLeftAlone() {
        var data = Self.segment { index, ideal in index >= 6 ? ideal + 9_000 : ideal }   // 100 ms hole
        let original = data
        guard case .unchanged = SplitAudioRetimer.retime(&data, anchor: Self.ideal(0)) else { return XCTFail() }
        XCTAssertEqual(data, original)
    }

    func testNonAACStreamIsLeftAlone() {
        var data = Self.segment(streamType: 0x81) { _, ideal in ideal + 30 }               // AC-3
        let original = data
        guard case .unchanged = SplitAudioRetimer.retime(&data, anchor: nil) else { return XCTFail() }
        XCTAssertEqual(data, original)
    }

    func testEncryptedBytesAreLeftAlone() {
        var data = Data((0..<(188 * 20)).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ 7) })
        let original = data
        guard case .unchanged = SplitAudioRetimer.retime(&data, anchor: nil) else { return XCTFail() }
        XCTAssertEqual(data, original)
    }

    func test48kHzGrid() throws {
        var data = Self.segment(rateIndex: 3, sampleRate: 48_000) { _, ideal in ideal + 20 }
        _ = SplitAudioRetimer.retime(&data, anchor: Self.ideal(0, rate: 48_000))
        let after = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertEqual(after, (0..<12).map { Self.ideal($0 * 3, rate: 48_000) })
    }

    func testTimestampsWrapAt33Bits() throws {
        let base: Int64 = (1 << 33) - 90_000      // one second before the wrap
        var data = Self.segment(pesCount: 30, base: base) { _, ideal in
            Self.millisecondRounded(ideal) % (1 << 33)
        }
        _ = SplitAudioRetimer.retime(&data, anchor: base)
        let after = try XCTUnwrap(SplitAudioRetimer.scan(data)).pes.map(\.pts)
        XCTAssertEqual(after, (0..<30).map { Self.ideal($0 * 3, base: base) % (1 << 33) })
    }

    // MARK: - Playlists

    func testMasterAudioRenditionsAreFound() {
        let master = """
            #EXTM3U
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aud",NAME="Japanese",DEFAULT=YES,URI="audio/ja.m3u8"
            #EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="sub",NAME="English",URI="subs.m3u8"
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aud",NAME="Muxed"
            #EXT-X-STREAM-INF:BANDWIDTH=5184,AUDIO="aud"
            video.m3u8
            """
        let urls = SplitAudioPlaylist.audioRenditionURLs(
            inMaster: master, masterURL: URL(string: "https://origin.example/s/1/sub.m3u8")!)
        XCTAssertEqual(urls, [URL(string: "https://origin.example/s/1/audio/ja.m3u8")!])
    }

    func testMediaPlaylistHasNoRenditions() {
        let media = "#EXTM3U\n#EXTINF:6,\na.ts\n#EXT-X-ENDLIST\n"
        XCTAssertTrue(SplitAudioPlaylist.audioRenditionURLs(
            inMaster: media, masterURL: URL(string: "https://o.example/a.m3u8")!).isEmpty)
    }

    func testAES128PlaylistLosesItsKeyAndRecordsIVs() throws {
        let playlist = """
            #EXTM3U
            #EXT-X-KEY:METHOD=AES-128,URI="https://keys.example/k1.key",IV=0x7a12d8e11fd264285f9fa66641508a44
            #EXT-X-MEDIA-SEQUENCE:5
            #EXTINF:6.0,
            s0.ts
            #EXT-X-KEY:METHOD=AES-128,URI="k2.key"
            #EXTINF:6.0,
            s1.ts
            #EXT-X-DISCONTINUITY
            #EXT-X-KEY:METHOD=NONE
            #EXTINF:6.0,
            s2.ts
            #EXT-X-ENDLIST
            """
        let base = URL(string: "https://media.example/p/audio.m3u8")!
        let prepared = try XCTUnwrap(SplitAudioPlaylist.prepare(playlist, playlistURL: base))
        XCTAssertFalse(prepared.playlist.contains("EXT-X-KEY"))
        XCTAssertTrue(prepared.playlist.contains("s0.ts"))

        let s0 = try XCTUnwrap(prepared.segments[URL(string: "https://media.example/p/s0.ts")!])
        XCTAssertEqual(s0.keyURL, URL(string: "https://keys.example/k1.key"))
        XCTAssertEqual(s0.iv?.map { String(format: "%02x", $0) }.joined(), "7a12d8e11fd264285f9fa66641508a44")
        XCTAssertEqual(s0.anchorURL, URL(string: "https://media.example/p/s0.ts"))

        let s1 = try XCTUnwrap(prepared.segments[URL(string: "https://media.example/p/s1.ts")!])
        XCTAssertEqual(s1.keyURL, URL(string: "https://media.example/p/k2.key"))
        XCTAssertEqual(s1.iv, SplitAudioPlaylist.sequenceIV(6))
        XCTAssertEqual(s1.anchorURL, s0.anchorURL)

        let s2 = try XCTUnwrap(prepared.segments[URL(string: "https://media.example/p/s2.ts")!])
        XCTAssertNil(s2.keyURL)
        XCTAssertNil(s2.iv)
        XCTAssertEqual(s2.anchorURL, URL(string: "https://media.example/p/s2.ts"), "a discontinuity starts a new grid")
    }

    func testSequenceIVIsBigEndian() {
        XCTAssertEqual(SplitAudioPlaylist.sequenceIV(0x0102), Data([UInt8](repeating: 0, count: 14) + [0x01, 0x02]))
    }

    func testUnsupportedPlaylistsAreRefused() {
        let base = URL(string: "https://o.example/a.m3u8")!
        for tag in ["#EXT-X-MAP:URI=\"init.mp4\"", "#EXT-X-BYTERANGE:1000@0",
                    "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"k.key\""] {
            XCTAssertNil(SplitAudioPlaylist.prepare("#EXTM3U\n\(tag)\n#EXTINF:6,\na.ts\n", playlistURL: base), tag)
        }
    }

    // MARK: - Relay

    func testRelayServesAudioPlaylistWithoutKeyThroughLoopback() {
        let relay = HLSOriginRelay(retimesSplitAudio: true)
        defer { relay.stop() }
        let masterURL = URL(string: "https://origin.example/s/1/sub.m3u8")!
        relay.grantCredentials(to: masterURL)
        let master = """
            #EXTM3U
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aud",NAME="ja",URI="https://cdn.example/p/audio.m3u8"
            #EXT-X-STREAM-INF:BANDWIDTH=5184,AUDIO="aud"
            https://cdn.example/p/video.m3u8
            """
        let rewrittenMaster = relay.rewritePlaylist(master, relativeTo: masterURL, port: 9, token: "t")
        XCTAssertFalse(rewrittenMaster.contains("cdn.example"), "every URI goes through the relay")

        let audio = """
            #EXTM3U
            #EXT-X-KEY:METHOD=AES-128,URI="https://keys.example/a.key",IV=0x00000000000000000000000000000001
            #EXTINF:6,
            seg0.ts
            #EXT-X-ENDLIST
            """
        let audioURL = URL(string: "https://cdn.example/p/audio.m3u8")!
        let rewrittenAudio = relay.rewritePlaylist(audio, relativeTo: audioURL, port: 9, token: "t")
        XCTAssertFalse(rewrittenAudio.contains("EXT-X-KEY"))
        XCTAssertTrue(rewrittenAudio.contains("127.0.0.1:9/t/aether-origin-relay?ref="))

        // The video playlist keeps its key tags: only the audio rendition is handed over clear.
        let video = "#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"v.key\"\n#EXTINF:6,\nv0.ts\n#EXT-X-ENDLIST\n"
        let rewrittenVideo = relay.rewritePlaylist(
            video, relativeTo: URL(string: "https://cdn.example/p/video.m3u8")!, port: 9, token: "t")
        XCTAssertTrue(rewrittenVideo.contains("EXT-X-KEY"))
    }

    func testRelayWithoutRetimingLeavesAudioKeys() {
        let relay = HLSOriginRelay()
        defer { relay.stop() }
        let masterURL = URL(string: "https://origin.example/m.m3u8")!
        relay.grantCredentials(to: masterURL)
        _ = relay.rewritePlaylist(
            "#EXTM3U\n#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"a\",URI=\"a.m3u8\"\n#EXT-X-STREAM-INF:BANDWIDTH=1\nv.m3u8\n",
            relativeTo: masterURL, port: 9, token: "t")
        let audio = relay.rewritePlaylist(
            "#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k.key\"\n#EXTINF:6,\ns.ts\n",
            relativeTo: URL(string: "https://origin.example/a.m3u8")!, port: 9, token: "t")
        XCTAssertTrue(audio.contains("EXT-X-KEY"))
    }

    // MARK: - Real origin capture (local only)

    /// Runs on the captured Reanime rendition when it is on this machine: decrypts each segment, re-times
    /// it against segment 0, and checks every PES step equals its frames' sample count.
    func testCapturedReanimeSegmentsWhenPresent() throws {
        let folder = URL(fileURLWithPath: "/tmp/reanime-probe/serve/e")
        let keyURL = folder.appendingPathComponent("audio.key")
        guard let key = try? Data(contentsOf: keyURL) else { throw XCTSkip("no capture on this machine") }
        var iv = Data(count: 16)
        let hex = "7a12d8e11fd264285f9fa66641508a44"
        for index in 0..<16 {
            let start = hex.index(hex.startIndex, offsetBy: index * 2)
            iv[index] = UInt8(hex[start..<hex.index(start, offsetBy: 2)], radix: 16)!
        }
        var anchor: Int64?
        var previousEnd: Int64?
        var corrected = 0
        for index in 0..<5 {
            let encrypted = try Data(contentsOf: folder.appendingPathComponent(String(format: "audio%03d.ts", index)))
            var clear = try XCTUnwrap(HLSSegmentDecryptor.decryptAES128CBC(encrypted, key: key, iv: iv))
            if anchor == nil { anchor = SplitAudioRetimer.firstAudioPTS(in: clear) }
            let outcome = SplitAudioRetimer.retime(&clear, anchor: anchor)
            if case .retimed = outcome { corrected += 1 } else if case .unchanged(let reason) = outcome {
                return XCTFail("segment \(index) left alone: \(reason)")
            }
            let pts = try XCTUnwrap(SplitAudioRetimer.scan(clear)).pes.map(\.pts)
            if let previousEnd { XCTAssertLessThanOrEqual(abs(pts[0] - previousEnd), 1, "segment \(index) joins") }
            // Every timestamp must sit within a tick of the anchor's exact sample grid.
            for value in pts {
                let frames = (Double(value - anchor!) / (1024 * 90_000 / 44_100))
                XCTAssertEqual(frames, frames.rounded(), accuracy: 0.001)
            }
            let scan = try XCTUnwrap(SplitAudioRetimer.scan(clear))
            let lastFrames = Double(scan.payload.count) > 0 ? framesAfterLastPES(scan) : 0
            previousEnd = pts.last! + Int64((Double(lastFrames) * 1024 * 90_000 / 44_100).rounded())
        }
        XCTAssertGreaterThan(corrected, 0)
    }

    private func framesAfterLastPES(_ scan: SplitAudioRetimer.Scan) -> Int {
        let start = scan.pes.last!.payloadOffset
        var count = 0
        var offset = start
        scan.payload.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            while offset + 7 <= bytes.count, bytes[offset] == 0xFF {
                let length = (Int(bytes[offset + 3] & 0x03) << 11) | (Int(bytes[offset + 4]) << 3)
                    | Int(bytes[offset + 5] >> 5)
                count += 1
                offset += max(length, 7)
            }
        }
        return count
    }
}
