import Foundation

/// Puts the PES timestamps of an MPEG-TS ADTS AAC segment back on the sample grid.
///
/// AVPlayer presents a demuxed HLS audio rendition by its PES timestamps, frame for frame. An origin
/// that remuxed its audio from a 1 ms timebase (Matroska, WebM) stamps each PES up to a millisecond
/// away from where the samples before it end, so the renderer inserts a sliver of silence or trims a
/// sliver of audio at almost every PES boundary. That is heard as continuous crackle, worst at
/// 44.1 kHz where no frame lasts a whole number of milliseconds. A browser's hls.js re-times AAC from
/// the sample count, which is why the same stream sounds clean on the origin's own site. Audio muxed
/// into the video segments is not affected, because AVPlayer paces that from the sample count.
///
/// The fix is the same: every PES timestamp becomes `anchor + samples before it / sample rate`, where
/// the anchor is the first timestamp of the rendition (or of its discontinuity span). A segment's own
/// first timestamp is only used to find which frame of that grid it starts on, so a segment fetched
/// on its own after a seek lands on exactly the timestamps it would have had in sequence.
///
/// The bytes are patched in place: only the 5-byte PTS and DTS fields change, so packet layout,
/// continuity counters and PCR stay as the origin wrote them. Anything this does not understand, a
/// codec other than ADTS AAC, lost ADTS sync, a sample rate change, or a correction larger than
/// `maximumCorrectionTicks` (a real gap, not rounding), leaves the segment untouched.
enum SplitAudioRetimer {

    /// 90 kHz ticks. Rounding to a 1 ms timebase is at most half a millisecond per stamp; corrections
    /// above 50 ms are something else, and are left alone.
    static let maximumCorrectionTicks: Int64 = 4_500

    private static let packetSize = 188
    private static let ptsWrap: Int64 = 1 << 33
    private static let adtsSampleRates = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000,
                                          22_050, 16_000, 12_000, 11_025, 8_000, 7_350]

    enum Outcome: Equatable {
        /// Timestamps rewritten. `pesCount` stamps, the largest correction in 90 kHz ticks.
        case retimed(pesCount: Int, maximumCorrectionTicks: Int64)
        /// Already on the grid; nothing written.
        case alreadyOnGrid(pesCount: Int)
        /// Left as it was, with the reason.
        case unchanged(String)
    }

    // MARK: - Public entry points

    /// The first audio PES timestamp of a segment, used as a rendition's anchor.
    static func firstAudioPTS(in segment: Data) -> Int64? {
        guard let scan = scan(segment) else { return nil }
        return scan.pes.first?.pts
    }

    /// Rewrites `segment`'s audio PES timestamps onto the sample grid that starts at `anchor`.
    /// `anchor` nil anchors on the segment's own first timestamp.
    static func retime(_ segment: inout Data, anchor: Int64?) -> Outcome {
        guard let scan = scan(segment) else { return .unchanged("not an MPEG-TS segment with one audio PID") }
        guard let first = scan.pes.first else { return .unchanged("no audio PES") }
        let frames: [ADTSFrame]
        do {
            frames = try adtsFrames(in: scan.payload)
        } catch let failure as ScanFailure {
            return .unchanged(failure.reason)
        } catch {
            return .unchanged("\(error)")
        }
        guard let rate = frames.first?.sampleRate else { return .unchanged("no ADTS frame") }
        guard frames.allSatisfy({ $0.sampleRate == rate }) else { return .unchanged("sample rate changes") }

        // Samples that start before each PES's first payload byte. A PES whose payload begins inside a
        // frame stamps the first frame that starts in it, so frames are counted by their start offset.
        var samplesBefore: [Int64] = []
        samplesBefore.reserveCapacity(scan.pes.count)
        var frameIndex = 0
        var samples: Int64 = 0
        for pes in scan.pes {
            while frameIndex < frames.count, frames[frameIndex].offset < pes.payloadOffset {
                samples += Int64(frames[frameIndex].samples)
                frameIndex += 1
            }
            samplesBefore.append(samples)
        }

        let origin = anchor ?? first.pts
        let ticksPerFrame = 1024.0 * 90_000.0 / Double(rate)
        // Which 1024-sample frame of the anchor's grid this segment starts on.
        let startOffset = signedDifference(first.pts, origin)
        let startFrame = (Double(startOffset) / ticksPerFrame).rounded()
        let startSamples = Int64(startFrame) * 1024

        var corrected: [Int64] = []
        corrected.reserveCapacity(scan.pes.count)
        var largest: Int64 = 0
        for (index, pes) in scan.pes.enumerated() {
            let total = startSamples + samplesBefore[index]
            let ticks = Int64((Double(total) * 90_000.0 / Double(rate)).rounded())
            let value = wrap(origin + ticks)
            let correction = abs(signedDifference(value, pes.pts))
            guard correction <= maximumCorrectionTicks else {
                return .unchanged("a PES is \(correction / 90) ms off the grid, more than rounding")
            }
            largest = max(largest, correction)
            corrected.append(value)
        }
        guard largest > 0 else { return .alreadyOnGrid(pesCount: scan.pes.count) }

        segment.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for (pes, value) in zip(scan.pes, corrected) {
                writeTimestamp(value, at: pes.ptsOffset, into: bytes)
                if let dts = pes.dtsOffset { writeTimestamp(value, at: dts, into: bytes) }
            }
        }
        return .retimed(pesCount: scan.pes.count, maximumCorrectionTicks: largest)
    }

    // MARK: - MPEG-TS

    struct PES {
        let pts: Int64
        /// Byte offset of the 5-byte PTS field in the segment.
        let ptsOffset: Int
        let dtsOffset: Int?
        /// Offset of this PES's first payload byte within `Scan.payload`.
        let payloadOffset: Int
    }

    struct Scan {
        let pes: [PES]
        /// The audio elementary stream, every PES payload in order.
        let payload: Data
    }

    /// Collects the audio PID's PES headers and payload. Nil for anything that is not packet-aligned
    /// MPEG-TS with an audio stream.
    static func scan(_ data: Data) -> Scan? {
        let count = data.count / packetSize
        guard count > 0 else { return nil }
        return data.withUnsafeBytes { raw -> Scan? in
            let bytes = raw.bindMemory(to: UInt8.self)
            guard bytes[0] == 0x47 else { return nil }

            var pmtPIDs = Set<Int>()
            var audioPID: Int?
            var sawPMT = false
            var pes: [PES] = []
            var payload = Data()
            payload.reserveCapacity(data.count)
            var inPES = false

            for index in 0..<count {
                let base = index * packetSize
                guard bytes[base] == 0x47 else { return nil }
                let unitStart = bytes[base + 1] & 0x40 != 0
                let pid = (Int(bytes[base + 1] & 0x1F) << 8) | Int(bytes[base + 2])
                let control = (bytes[base + 3] >> 4) & 0x3
                guard control & 0x1 != 0 else { continue }      // no payload
                var start = base + 4
                if control & 0x2 != 0 { start += 1 + Int(bytes[base + 4]) }
                let end = base + packetSize
                guard start < end else { continue }

                if pid == 0, unitStart {
                    pmtPIDs.formUnion(patEntries(bytes, from: start, to: end))
                    continue
                }
                if pmtPIDs.contains(pid), unitStart {
                    sawPMT = true
                    if audioPID == nil { audioPID = pmtAudioPID(bytes, from: start, to: end) }
                    continue
                }
                if audioPID == nil, !sawPMT, unitStart, end - start >= 9, bytes[start] == 0, bytes[start + 1] == 0,
                   bytes[start + 2] == 1, (0xC0...0xDF).contains(bytes[start + 3]) {
                    // No PSI before the first audio packet: take the first MPEG audio stream id.
                    audioPID = pid
                }
                guard let audio = audioPID, pid == audio else { continue }

                if unitStart {
                    guard end - start >= 14, bytes[start] == 0, bytes[start + 1] == 0, bytes[start + 2] == 1
                    else { return nil }
                    let flags = bytes[start + 7] >> 6
                    let headerLength = Int(bytes[start + 8])
                    let payloadStart = start + 9 + headerLength
                    guard flags & 0x2 != 0, payloadStart <= end else {
                        // A PES without a PTS carries on the previous one's timeline.
                        inPES = true
                        if payloadStart <= end { payload.append(contentsOf: UnsafeBufferPointer(rebasing: bytes[payloadStart..<end])) }
                        continue
                    }
                    let ptsOffset = start + 9
                    let dtsOffset: Int? = flags == 0x3 && headerLength >= 10 ? start + 14 : nil
                    pes.append(PES(pts: readTimestamp(bytes, at: ptsOffset), ptsOffset: ptsOffset,
                                   dtsOffset: dtsOffset, payloadOffset: payload.count))
                    payload.append(contentsOf: UnsafeBufferPointer(rebasing: bytes[payloadStart..<end]))
                    inPES = true
                } else if inPES {
                    payload.append(contentsOf: UnsafeBufferPointer(rebasing: bytes[start..<end]))
                }
            }
            guard audioPID != nil, !pes.isEmpty else { return nil }
            return Scan(pes: pes, payload: payload)
        }
    }

    private static func patEntries(_ bytes: UnsafeBufferPointer<UInt8>, from start: Int, to end: Int) -> [Int] {
        let table = start + 1 + Int(bytes[start])         // pointer_field
        guard table + 8 <= end, bytes[table] == 0x00 else { return [] }
        let sectionLength = (Int(bytes[table + 1] & 0x0F) << 8) | Int(bytes[table + 2])
        let last = min(table + 3 + sectionLength - 4, end)    // minus CRC
        var pids: [Int] = []
        var entry = table + 8
        while entry + 4 <= last {
            let program = (Int(bytes[entry]) << 8) | Int(bytes[entry + 1])
            let pid = (Int(bytes[entry + 2] & 0x1F) << 8) | Int(bytes[entry + 3])
            if program != 0 { pids.append(pid) }
            entry += 4
        }
        return pids
    }

    /// The PID of the first ADTS AAC stream (stream_type 0x0F) the PMT lists.
    private static func pmtAudioPID(_ bytes: UnsafeBufferPointer<UInt8>, from start: Int, to end: Int) -> Int? {
        let table = start + 1 + Int(bytes[start])
        guard table + 12 <= end, bytes[table] == 0x02 else { return nil }
        let sectionLength = (Int(bytes[table + 1] & 0x0F) << 8) | Int(bytes[table + 2])
        let last = min(table + 3 + sectionLength - 4, end)
        let programInfoLength = (Int(bytes[table + 10] & 0x0F) << 8) | Int(bytes[table + 11])
        var entry = table + 12 + programInfoLength
        while entry + 5 <= last {
            let streamType = bytes[entry]
            let pid = (Int(bytes[entry + 1] & 0x1F) << 8) | Int(bytes[entry + 2])
            let infoLength = (Int(bytes[entry + 3] & 0x0F) << 8) | Int(bytes[entry + 4])
            if streamType == 0x0F { return pid }
            entry += 5 + infoLength
        }
        return nil
    }

    // MARK: - ADTS

    struct ADTSFrame {
        let offset: Int
        let samples: Int
        let sampleRate: Int
    }

    private struct ScanFailure: Error {
        let reason: String
    }

    private static func adtsFrames(in payload: Data) throws -> [ADTSFrame] {
        try payload.withUnsafeBytes { raw -> [ADTSFrame] in
            let bytes = raw.bindMemory(to: UInt8.self)
            var frames: [ADTSFrame] = []
            var offset = 0
            while offset + 7 <= bytes.count {
                guard bytes[offset] == 0xFF, bytes[offset + 1] & 0xF6 == 0xF0 else {
                    throw ScanFailure(reason: "ADTS sync lost at byte \(offset)")
                }
                let rateIndex = Int((bytes[offset + 2] >> 2) & 0x0F)
                guard rateIndex < adtsSampleRates.count else { throw ScanFailure(reason: "ADTS sample rate index \(rateIndex)") }
                let length = (Int(bytes[offset + 3] & 0x03) << 11) | (Int(bytes[offset + 4]) << 3)
                    | Int(bytes[offset + 5] >> 5)
                guard length >= 7 else { throw ScanFailure(reason: "ADTS frame length \(length)") }
                let blocks = Int(bytes[offset + 6] & 0x03) + 1
                frames.append(ADTSFrame(offset: offset, samples: 1024 * blocks, sampleRate: adtsSampleRates[rateIndex]))
                offset += length
            }
            return frames
        }
    }

    // MARK: - Timestamps

    private static func readTimestamp(_ bytes: UnsafeBufferPointer<UInt8>, at offset: Int) -> Int64 {
        let b0 = Int64(bytes[offset]), b1 = Int64(bytes[offset + 1]), b2 = Int64(bytes[offset + 2])
        let b3 = Int64(bytes[offset + 3]), b4 = Int64(bytes[offset + 4])
        return ((b0 >> 1) & 0x07) << 30 | b1 << 22 | (b2 >> 1) << 15 | b3 << 7 | b4 >> 1
    }

    /// Keeps the field's own 4-bit prefix ('0010' PTS only, '0011' PTS with DTS, '0001' DTS).
    private static func writeTimestamp(_ value: Int64, at offset: Int, into bytes: UnsafeMutableBufferPointer<UInt8>) {
        let prefix = bytes[offset] & 0xF0
        bytes[offset] = prefix | UInt8((value >> 29) & 0x0E) | 0x01
        bytes[offset + 1] = UInt8((value >> 22) & 0xFF)
        bytes[offset + 2] = UInt8((value >> 14) & 0xFE) | 0x01
        bytes[offset + 3] = UInt8((value >> 7) & 0xFF)
        bytes[offset + 4] = UInt8((value << 1) & 0xFE) | 0x01
    }

    private static func wrap(_ value: Int64) -> Int64 {
        let wrapped = value % ptsWrap
        return wrapped < 0 ? wrapped + ptsWrap : wrapped
    }

    /// `a - b` across the 33-bit wrap.
    private static func signedDifference(_ a: Int64, _ b: Int64) -> Int64 {
        var difference = (a - b) % ptsWrap
        if difference > ptsWrap / 2 { difference -= ptsWrap }
        if difference < -ptsWrap / 2 { difference += ptsWrap }
        return difference
    }
}

/// What the relay needs to know about one segment of a demuxed audio rendition it re-times.
struct SplitAudioSegment: Equatable {
    /// AES-128 key URI, or nil for a clear segment.
    let keyURL: URL?
    /// 16-byte IV: the EXT-X-KEY IV, or the media sequence number.
    let iv: Data?
    /// The first segment of this segment's discontinuity span, whose first timestamp is the anchor.
    let anchorURL: URL
}

/// Reads a demuxed audio media playlist for `SplitAudioRetimer`: which segments to re-time, and the
/// same playlist without the AES-128 key tags, because the relay hands the player clear segments.
enum SplitAudioPlaylist {

    struct Prepared: Equatable {
        /// The playlist to serve, its key tags removed. URIs are still the origin's.
        let playlist: String
        /// Keyed by absolute segment URL.
        let segments: [URL: SplitAudioSegment]
    }

    /// The URIs of the audio renditions a master declares (`EXT-X-MEDIA TYPE=AUDIO` with a URI),
    /// resolved against `masterURL`. Empty for a media playlist.
    static func audioRenditionURLs(inMaster playlist: String, masterURL: URL) -> [URL] {
        guard playlist.contains("#EXT-X-STREAM-INF") else { return [] }
        var urls: [URL] = []
        for line in lines(of: playlist) where line.hasPrefix("#EXT-X-MEDIA:") {
            let attributes = parseAttributes(String(line.dropFirst("#EXT-X-MEDIA:".count)))
            guard attributes["TYPE"]?.uppercased() == "AUDIO", let uri = attributes["URI"], !uri.isEmpty,
                  let url = URL(string: uri, relativeTo: masterURL)?.absoluteURL else { continue }
            urls.append(url)
        }
        return urls
    }

    /// Nil when the playlist is not one this can re-time: fMP4 (`EXT-X-MAP`), byte ranges, or a key
    /// method other than AES-128 (SAMPLE-AES cannot be handed over as clear MPEG-TS this way).
    static func prepare(_ playlist: String, playlistURL: URL) -> Prepared? {
        var output: [String] = []
        var segments: [URL: SplitAudioSegment] = [:]
        var sequence = 0
        var key: (url: URL, iv: Data?)?
        var anchor: URL?
        var discontinuity = false
        var awaitingURI = false

        for line in lines(of: playlist) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("#EXT-X-MAP") || trimmed.hasPrefix("#EXT-X-BYTERANGE") { return nil }
            if trimmed.hasPrefix("#EXT-X-MEDIA-SEQUENCE:") {
                sequence = Int(trimmed.dropFirst("#EXT-X-MEDIA-SEQUENCE:".count)) ?? 0
                output.append(line)
                continue
            }
            if trimmed.hasPrefix("#EXT-X-KEY:") {
                let attributes = parseAttributes(String(trimmed.dropFirst("#EXT-X-KEY:".count)))
                switch attributes["METHOD"]?.uppercased() {
                case "NONE":
                    key = nil
                case "AES-128":
                    guard let uri = attributes["URI"], let url = URL(string: uri, relativeTo: playlistURL)?.absoluteURL
                    else { return nil }
                    if let format = attributes["KEYFORMAT"], format != "identity" { return nil }
                    var iv: Data?
                    if let text = attributes["IV"] {
                        guard let parsed = hexData(text), parsed.count == 16 else { return nil }
                        iv = parsed
                    }
                    key = (url, iv)
                default:
                    return nil
                }
                continue          // the relay decrypts, so the player must not
            }
            if trimmed.hasPrefix("#EXT-X-DISCONTINUITY"), !trimmed.hasPrefix("#EXT-X-DISCONTINUITY-SEQUENCE") {
                discontinuity = true
            }
            if trimmed.hasPrefix("#EXTINF") { awaitingURI = true }
            if !trimmed.isEmpty, !trimmed.hasPrefix("#"), awaitingURI {
                guard let url = URL(string: trimmed, relativeTo: playlistURL)?.absoluteURL else { return nil }
                if anchor == nil || discontinuity { anchor = url }
                discontinuity = false
                let iv = key.map { $0.iv ?? sequenceIV(sequence) }
                segments[url] = SplitAudioSegment(keyURL: key?.url, iv: iv, anchorURL: anchor ?? url)
                sequence += 1
                awaitingURI = false
            }
            output.append(line)
        }
        guard !segments.isEmpty else { return nil }
        return Prepared(playlist: output.joined(separator: "\n"), segments: segments)
    }

    /// RFC 8216 5.2: without an IV attribute, the media sequence number as a 128-bit big-endian integer.
    static func sequenceIV(_ sequence: Int) -> Data {
        var iv = Data(count: 16)
        var value = UInt64(truncatingIfNeeded: sequence)
        for index in stride(from: 15, through: 8, by: -1) {
            iv[index] = UInt8(value & 0xFF)
            value >>= 8
        }
        return iv
    }

    private static func lines(of playlist: String) -> [String] {
        playlist.components(separatedBy: "\n").map { $0.hasSuffix("\r") ? String($0.dropLast()) : $0 }
    }

    private static func hexData(_ text: String) -> Data? {
        var hex = text.lowercased()
        if hex.hasPrefix("0x") { hex.removeFirst(2) }
        guard hex.count % 2 == 0, !hex.isEmpty else { return nil }
        var data = Data(capacity: hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            guard let byte = UInt8(hex[index..<next], radix: 16) else { return nil }
            data.append(byte)
            index = next
        }
        return data
    }

    /// `KEY=VALUE,KEY="quoted, value"` attribute lists.
    static func parseAttributes(_ list: String) -> [String: String] {
        var result: [String: String] = [:]
        var key = ""
        var value = ""
        var readingKey = true
        var quoted = false
        func commit() {
            let name = key.trimmingCharacters(in: .whitespaces)
            if !name.isEmpty { result[name.uppercased()] = value }
            key = ""; value = ""; readingKey = true
        }
        for character in list {
            if readingKey {
                if character == "=" { readingKey = false } else if character != "," { key.append(character) }
            } else if character == "\"" {
                quoted.toggle()
            } else if character == ",", !quoted {
                commit()
            } else {
                value.append(character)
            }
        }
        if !key.isEmpty { commit() }
        return result
    }
}
