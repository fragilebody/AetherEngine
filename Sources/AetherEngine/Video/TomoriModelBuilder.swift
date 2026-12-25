import CoreML
import Foundation

/// Builds and disk-caches CoreML `.mlmodelc` bundles for Tomori 3-scale full-RGB residual UNet variants
/// directly from compact FP16 `"TMRI"` v1/v2 weight blobs.
///
/// Pure-ANE topology:
/// - Input `"x"`: `[1, 12, hS2D, wS2D]` FP16 (Space-to-Depth 2x of padded RGB)
/// - Output `"y"`:
///   - v1 (15 layers): `[1, 48, hS2D, wS2D]` FP16 (4x4 RGB residual subpixels in DCR order)
///   - v2 (17 layers): `[1, 12, hS2D*2, wS2D*2]` FP16 (native-res refinement + 2x2 RGB residual subpixels in DCR order)
/// - Pure ANE ops only: `Conv3x3(same)`, `Conv2x2(s=2, valid)`, `Deconv2x2(s=2, valid)`, `LeakyReLU(0.1)`, `Add`.
enum TomoriModelBuilder {

    struct LayerWeights: Sendable {
        let cin: Int
        let cout: Int
        let kernelSize: Int
        let isDeconv: Bool
        /// Raw IEEE-754 little-endian FP16 bytes:
        /// - Conv2d: `[cout, cin, k, k]`
        /// - ConvTranspose2d: `[cin, cout, k, k]` (matches CoreML `isDeconvolution = true` with no spatial flip)
        let weights: Data
        let bias: Data
    }

    struct Weights: Sendable {
        let version: Int
        let c1: Int
        let c2: Int
        let c3: Int
        let c0: Int
        let layers: [LayerWeights]
        /// Output channels (`48` for v1 4x4 D2S, `12` for v2 2x2 D2S).
        var outChannels: Int { version == 2 ? 12 : 48 }
        /// Spatial scale of output relative to `s2d` (`1` for v1, `2` for v2).
        var outSpatialScale: Int { version == 2 ? 2 : 1 }
        /// Right-shift from 4K pixel coordinates to output tensor coordinates (`2` for v1 4x4 D2S, `1` for v2 2x2 D2S).
        var d2sShift: UInt32 { version == 2 ? 1 : 2 }
    }

    enum BuildError: Error, CustomStringConvertible {
        case missingResource(String)
        case invalidWeights(String)
        case invalidDimensions(String)
        case compileFailed(Error)

        var description: String {
            switch self {
            case .missingResource(let name): "Tomori weights resource missing: \(name)"
            case .invalidWeights(let msg): "Tomori weights invalid: \(msg)"
            case .invalidDimensions(let msg): "Tomori dimensions invalid: \(msg)"
            case .compileFailed(let err): "Tomori CoreML compile failed: \(err)"
            }
        }
    }

    private static let cacheVersion = "v3"
    private static let maxCachedModels = 16
    private static let cacheLock = NSLock()

    /// True when a `.bin` weight file for `variant` (matching its `(c1, c2, c3)` header) is present
    /// in `Bundle.module` or at `weightsURL`.
    static func isBundled(_ variant: VideoUpscaleOptions.Variant, weightsURL: URL? = nil) -> Bool {
        guard variant.isTomori else { return false }
        if let weightsURL {
            return headerMatches(url: weightsURL, expectedChannels: variant.tomoriChannels)
        }
        let resource = variant.resourceName
        if let url = Bundle.module.url(forResource: resource, withExtension: "bin", subdirectory: "Tomori")
            ?? Bundle.module.url(forResource: resource, withExtension: "bin") {
            return headerMatches(url: url, expectedChannels: variant.tomoriChannels)
        }
        return false
    }

    private static func headerMatches(url: URL, expectedChannels: (Int, Int, Int)?) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url),
              let data = try? handle.read(upToCount: 16),
              data.count >= 16 else { return false }
        try? handle.close()
        guard data[0] == 0x54, data[1] == 0x4D, data[2] == 0x52, data[3] == 0x49 else { return false }
        func u16(_ offset: Int) -> Int {
            Int(UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8))
        }
        let version = u16(4)
        guard version == 1 || version == 2 else { return false }
        if let exp = expectedChannels {
            return (u16(6), u16(8), u16(10)) == exp
        }
        return true
    }

    /// Loads and validates the FP16 weight binary for `variant` from `weightsURL` (or `Bundle.module` fallback).
    static func loadWeights(for variant: VideoUpscaleOptions.Variant, weightsURL: URL? = nil) throws -> Weights {
        let (weights, _) = try loadWeightsAndFingerprint(for: variant, weightsURL: weightsURL)
        return weights
    }

    private static func loadWeightsAndFingerprint(
        for variant: VideoUpscaleOptions.Variant,
        weightsURL: URL? = nil
    ) throws -> (Weights, String) {
        let resource = variant.resourceName
        let resolvedURL: URL?
        if let weightsURL {
            resolvedURL = weightsURL
        } else {
            resolvedURL = Bundle.module.url(forResource: resource, withExtension: "bin", subdirectory: "Tomori")
                ?? Bundle.module.url(forResource: resource, withExtension: "bin")
        }
        guard let url = resolvedURL, FileManager.default.fileExists(atPath: url.path) else {
            throw BuildError.missingResource(weightsURL?.lastPathComponent ?? "\(resource).bin")
        }
        let data = try Data(contentsOf: url)
        let weights = try parseWeights(data, expectedChannels: variant.tomoriChannels)
        return (weights, fingerprint(data))
    }

    /// Fast 64-bit FNV-1a fingerprint over the weight blob so updated weights never reuse stale `.mlmodelc` caches.
    private static func fingerprint(_ data: Data) -> String {
        var hash: UInt64 = 14695981039346656037
        data.withUnsafeBytes { raw in
            for byte in raw {
                hash ^= UInt64(byte)
                hash &*= 1099511628211
            }
        }
        return String(format: "%016llx", hash)
    }

    /// Parses a `"TMRI"` v1 or v2 FP16 weight blob (internal for tests).
    static func parseWeights(_ data: Data, expectedChannels: (Int, Int, Int)? = nil) throws -> Weights {
        guard data.count >= 16 else { throw BuildError.invalidWeights("header truncated") }
        guard data[0] == 0x54, data[1] == 0x4D, data[2] == 0x52, data[3] == 0x49 else {
            throw BuildError.invalidWeights("bad magic (expected TMRI)")
        }
        func readU16(_ offset: Int) -> Int {
            var v: UInt16 = 0
            _ = withUnsafeMutableBytes(of: &v) { dst in
                data.copyBytes(to: dst, from: offset..<(offset + 2))
            }
            return Int(UInt16(littleEndian: v))
        }
        let version = readU16(4)
        let c1 = readU16(6)
        let c2 = readU16(8)
        let c3 = readU16(10)
        let layerCount = readU16(12)
        let c0 = readU16(14)
        guard version == 1 || version == 2 else {
            throw BuildError.invalidWeights("unsupported version \(version)")
        }
        let expectedCount = version == 2 ? 17 : 15
        guard layerCount == expectedCount else {
            throw BuildError.invalidWeights("layerCount \(layerCount) != \(expectedCount) for v\(version)")
        }
        if version == 2 {
            guard c0 > 0 else { throw BuildError.invalidWeights("v2 requires c0 > 0") }
        }
        if let exp = expectedChannels {
            guard (c1, c2, c3) == exp else {
                throw BuildError.invalidWeights("channels (\(c1),\(c2),\(c3)) != expected \(exp)")
            }
        }

        var expectedSpec: [(cin: Int, cout: Int, k: Int, isDeconv: Bool)] = [
            (12, c1, 3, false),  // 0: stem
            (c1, c1, 3, false),  // 1: e1_0
            (c1, c1, 3, false),  // 2: e1_1
            (c1, c2, 2, false),  // 3: d1
            (c2, c2, 3, false),  // 4: e2_0
            (c2, c2, 3, false),  // 5: e2_1
            (c2, c3, 2, false),  // 6: d2
            (c3, c3, 3, false),  // 7: b0
            (c3, c3, 3, false),  // 8: b1
            (c3, c2, 2, true),   // 9: u2
            (c2, c2, 3, false),  // 10: dec2_0
            (c2, c1, 2, true),   // 11: u1
            (c1, c1, 3, false),  // 12: dec1_0
            (c1, c1, 3, false),  // 13: dec1_1
        ]
        if version == 2 {
            expectedSpec.append((c1, c0, 2, true))   // 14: u0_hr (Deconv2x2 s=2 -> native res)
            expectedSpec.append((c0, c0, 3, false))  // 15: hr_conv
            expectedSpec.append((c0, 12, 3, false))  // 16: head_hr (2x2 RGB residual)
        } else {
            expectedSpec.append((c1, 48, 3, false))  // 14: head (4x4 RGB residual)
        }

        var cursor = 16
        var layers: [LayerWeights] = []
        layers.reserveCapacity(expectedCount)
        for (i, exp) in expectedSpec.enumerated() {
            guard cursor + 8 <= data.count else {
                throw BuildError.invalidWeights("layer \(i) header truncated")
            }
            let cin = readU16(cursor)
            let cout = readU16(cursor + 2)
            let k = readU16(cursor + 4)
            let flags = readU16(cursor + 6)
            let isDeconv = (flags & 1) != 0
            cursor += 8
            guard cin == exp.cin, cout == exp.cout, k == exp.k, isDeconv == exp.isDeconv else {
                throw BuildError.invalidWeights(
                    "layer \(i) mismatch: got (\(cin),\(cout),k=\(k),deconv=\(isDeconv)), expected \(exp)"
                )
            }
            let wBytes = cin * cout * k * k * 2
            let bBytes = cout * 2
            guard cursor + wBytes + bBytes <= data.count else {
                throw BuildError.invalidWeights("layer \(i) payload truncated at offset \(cursor)")
            }
            let w = data.subdata(in: cursor..<(cursor + wBytes))
            cursor += wBytes
            let b = data.subdata(in: cursor..<(cursor + bBytes))
            cursor += bBytes
            layers.append(LayerWeights(cin: cin, cout: cout, kernelSize: k, isDeconv: isDeconv, weights: w, bias: b))
        }
        guard cursor == data.count else {
            throw BuildError.invalidWeights("trailing bytes: \(data.count - cursor)")
        }
        return Weights(version: version, c1: c1, c2: c2, c3: c3, c0: c0, layers: layers)
    }

    /// Serializes a CoreML Spec v7 `NeuralNetwork` `.mlmodel` for `weights` at input shape
    /// `[1, 12, height, width]` and output shape `[1, 48, height, width]` (v1) or
    /// `[1, 12, height*2, width*2]` (v2), both FP16.
    /// `width` and `height` must be divisible by 4 (two stride-2 downsamples in the 3-scale UNet).
    static func serializeMLModel(weights: Weights, width: Int, height: Int) throws -> Data {
        guard width >= 4, height >= 4, width % 4 == 0, height % 4 == 0 else {
            throw BuildError.invalidDimensions("s2d shape \(width)x\(height) must be >= 4 and divisible by 4")
        }
        let w = weights.layers
        var layers: [Data] = []
        layers.reserveCapacity(35)

        // Scale 1 (height x width)
        layers.append(convLayer(name: "stem", input: "x", output: "s0", layer: w[0]))
        layers.append(lreluLayer(name: "stem_a", input: "s0", output: "s0a"))
        layers.append(convLayer(name: "e1_0", input: "s0a", output: "e10", layer: w[1]))
        layers.append(lreluLayer(name: "e1_a0", input: "e10", output: "e10a"))
        layers.append(convLayer(name: "e1_1", input: "e10a", output: "e11", layer: w[2]))
        layers.append(lreluLayer(name: "e1_a1", input: "e11", output: "e11a"))

        // Down 1 -> Scale 2 (height/2 x width/2)
        layers.append(convLayer(name: "d1", input: "e11a", output: "d1o", layer: w[3], stride: 2))
        layers.append(lreluLayer(name: "d1a", input: "d1o", output: "d1oa"))
        layers.append(convLayer(name: "e2_0", input: "d1oa", output: "e20", layer: w[4]))
        layers.append(lreluLayer(name: "e2_a0", input: "e20", output: "e20a"))
        layers.append(convLayer(name: "e2_1", input: "e20a", output: "e21", layer: w[5]))
        layers.append(lreluLayer(name: "e2_a1", input: "e21", output: "e21a"))

        // Down 2 -> Scale 3 (height/4 x width/4)
        layers.append(convLayer(name: "d2", input: "e21a", output: "d2o", layer: w[6], stride: 2))
        layers.append(lreluLayer(name: "d2a", input: "d2o", output: "d2oa"))
        layers.append(convLayer(name: "b0", input: "d2oa", output: "b0o", layer: w[7]))
        layers.append(lreluLayer(name: "b0a", input: "b0o", output: "b0oa"))
        layers.append(convLayer(name: "b1", input: "b0oa", output: "b1o", layer: w[8]))
        layers.append(lreluLayer(name: "b1a", input: "b1o", output: "b1oa"))

        // Up 2 -> Scale 2
        layers.append(convLayer(name: "u2", input: "b1oa", output: "u2o", layer: w[9],
                                stride: 2, outputShape: [height / 2, width / 2]))
        layers.append(addLayer(name: "f2", input1: "u2o", input2: "e21a", output: "f2o"))
        layers.append(convLayer(name: "dec2_0", input: "f2o", output: "dec20", layer: w[10]))
        layers.append(lreluLayer(name: "dec2_a0", input: "dec20", output: "dec20a"))

        // Up 1 -> Scale 1
        layers.append(convLayer(name: "u1", input: "dec20a", output: "u1o", layer: w[11],
                                stride: 2, outputShape: [height, width]))
        layers.append(addLayer(name: "f1", input1: "u1o", input2: "e11a", output: "f1o"))
        layers.append(convLayer(name: "dec1_0", input: "f1o", output: "dec10", layer: w[12]))
        layers.append(lreluLayer(name: "dec1_a0", input: "dec10", output: "dec10a"))
        layers.append(convLayer(name: "dec1_1", input: "dec10a", output: "dec11", layer: w[13]))
        layers.append(lreluLayer(name: "dec1_a1", input: "dec11", output: "dec11a"))

        // Global skip from post-activation stem (`s0a`, matching PyTorch `LeakyReLU(0.1)` on `s0`)
        layers.append(addLayer(name: "gskip", input1: "dec11a", input2: "s0a", output: "gs"))

        let outShape: [Int]
        if weights.version == 2 {
            // Native-res refinement tail: Deconv2x2(s=2) -> LeakyReLU -> Conv3x3 -> LeakyReLU -> Conv3x3(12)
            let hrH = height * 2
            let hrW = width * 2
            layers.append(convLayer(name: "u0_hr", input: "gs", output: "u0o", layer: w[14],
                                    stride: 2, outputShape: [hrH, hrW]))
            layers.append(lreluLayer(name: "u0_a", input: "u0o", output: "u0oa"))
            layers.append(convLayer(name: "hr_conv", input: "u0oa", output: "hro", layer: w[15]))
            layers.append(lreluLayer(name: "hr_a", input: "hro", output: "hroa"))
            layers.append(convLayer(name: "head_hr", input: "hroa", output: "y", layer: w[16]))
            outShape = [1, 12, hrH, hrW]
        } else {
            layers.append(convLayer(name: "head", input: "gs", output: "y", layer: w[14]))
            outShape = [1, 48, height, width]
        }

        var desc = Data()
        desc.append(protoBytes(1, featureDesc(name: "x", shape: [1, 12, height, width])))
        desc.append(protoBytes(10, featureDesc(name: "y", shape: outShape)))

        var nn = Data()
        for layer in layers { nn.append(protoBytes(1, layer)) }
        // NeuralNetwork.arrayInputShapeMapping = EXACT_ARRAY_MAPPING (1), mandatory for 4D [1, C, H, W]
        nn.append(protoVarint(5, 1))

        var model = Data()
        model.append(protoVarint(1, 7)) // specificationVersion = 7 (FP16 MultiArray I/O)
        model.append(protoBytes(2, desc))
        model.append(protoBytes(500, nn))
        return model
    }

    struct LoadedModel {
        let model: MLModel
        let version: Int
        var outChannels: Int { version == 2 ? 12 : 48 }
        var outSpatialScale: Int { version == 2 ? 2 : 1 }
        var d2sShift: UInt32 { version == 2 ? 1 : 2 }
    }

    /// Loads a compiled `MLModel` configured for Apple Neural Engine execution (`cpuAndNeuralEngine` —
    /// never `.cpuAndGPU`, because stacked output channels can exceed Metal's 16,384 max 2D texture height).
    static func loadModel(
        variant: VideoUpscaleOptions.Variant,
        weightsURL: URL? = nil,
        width: Int,
        height: Int,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        cacheDirectory: URL? = nil
    ) throws -> LoadedModel {
        let (compiledURL, version) = try compiledModelURLAndVersion(
            variant: variant, weightsURL: weightsURL, width: width, height: height,
            cacheDirectory: cacheDirectory
        )
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        do {
            return LoadedModel(model: try MLModel(contentsOf: compiledURL, configuration: config), version: version)
        } catch {
            try? FileManager.default.removeItem(at: compiledURL)
            let (rebuiltURL, rebuiltVer) = try compiledModelURLAndVersion(
                variant: variant, weightsURL: weightsURL, width: width, height: height,
                cacheDirectory: cacheDirectory
            )
            return LoadedModel(model: try MLModel(contentsOf: rebuiltURL, configuration: config), version: rebuiltVer)
        }
    }

    static func compiledModelURL(
        variant: VideoUpscaleOptions.Variant,
        weightsURL: URL? = nil,
        width: Int,
        height: Int,
        cacheDirectory: URL? = nil
    ) throws -> URL {
        try compiledModelURLAndVersion(
            variant: variant, weightsURL: weightsURL, width: width, height: height,
            cacheDirectory: cacheDirectory
        ).0
    }

    private static func compiledModelURLAndVersion(
        variant: VideoUpscaleOptions.Variant,
        weightsURL: URL? = nil,
        width: Int,
        height: Int,
        cacheDirectory: URL? = nil
    ) throws -> (URL, Int) {
        let (weights, hash) = try loadWeightsAndFingerprint(for: variant, weightsURL: weightsURL)
        let dir = cacheDirectory ?? defaultCacheDirectory()
        let key = "\(variant.rawValue)_v\(weights.version)_\(hash.prefix(12))_\(width)x\(height)_\(cacheVersion).mlmodelc"
        let cachedURL = dir.appendingPathComponent(key, isDirectory: true)
        let fm = FileManager.default

        let exists: Bool = cacheLock.withLock {
            guard fm.fileExists(atPath: cachedURL.path) else { return false }
            try? fm.setAttributes([.modificationDate: Date()], ofItemAtPath: cachedURL.path)
            return true
        }
        if exists { return (cachedURL, weights.version) }

        let proto = try serializeMLModel(weights: weights, width: width, height: height)

        let tmpDir = fm.temporaryDirectory.appendingPathComponent("AetherTomori-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let mlmodelURL = tmpDir.appendingPathComponent("\(variant.rawValue).mlmodel")
        try proto.write(to: mlmodelURL, options: .atomic)

        let compiledTemp: URL
        do {
            compiledTemp = try MLModel.compileModel(at: mlmodelURL)
        } catch {
            throw BuildError.compileFailed(error)
        }

        let finalURL: URL = cacheLock.withLock {
            if fm.fileExists(atPath: cachedURL.path) {
                try? fm.removeItem(at: compiledTemp)
                return cachedURL
            }
            do {
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                try fm.moveItem(at: compiledTemp, to: cachedURL)
                pruneCacheLocked(in: dir)
                return cachedURL
            } catch {
                return compiledTemp
            }
        }
        return (finalURL, weights.version)
    }

    static func defaultCacheDirectory() -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("AetherEngine/Tomori", isDirectory: true)
    }

    private static func pruneCacheLocked(in dir: URL) {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]
        ) else { return }
        let models = urls.filter { $0.pathExtension == "mlmodelc" }
        guard models.count > maxCachedModels else { return }
        let sorted = models.sorted { a, b in
            let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return da > db
        }
        for stale in sorted.dropFirst(maxCachedModels) {
            try? fm.removeItem(at: stale)
        }
    }

    // MARK: - Minimal Protobuf Wire Encoding (CoreML NeuralNetwork Spec v7)

    private static func encodeVarint(_ value: UInt64) -> Data {
        var v = value
        var out = Data()
        while true {
            var b = UInt8(v & 0x7F)
            v >>= 7
            if v != 0 {
                b |= 0x80
                out.append(b)
            } else {
                out.append(b)
                break
            }
        }
        return out
    }

    private static func protoVarint(_ field: UInt64, _ value: UInt64) -> Data {
        var d = encodeVarint((field << 3) | 0)
        d.append(encodeVarint(value))
        return d
    }

    private static func protoFloat(_ field: UInt64, _ value: Float) -> Data {
        var d = encodeVarint((field << 3) | 5)
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { d.append(contentsOf: $0) }
        return d
    }

    private static func protoBytes(_ field: UInt64, _ payload: Data) -> Data {
        var d = encodeVarint((field << 3) | 2)
        d.append(encodeVarint(UInt64(payload.count)))
        d.append(payload)
        return d
    }

    private static func protoString(_ field: UInt64, _ string: String) -> Data {
        protoBytes(field, Data(string.utf8))
    }

    private static func protoPackedVarints(_ field: UInt64, _ values: [Int]) -> Data {
        var packed = Data()
        for v in values { packed.append(encodeVarint(UInt64(v))) }
        return protoBytes(field, packed)
    }

    private static func featureDesc(name: String, shape: [Int]) -> Data {
        var arr = Data()
        arr.append(protoPackedVarints(1, shape))
        arr.append(protoVarint(2, 65552)) // FLOAT16
        let ftype = protoBytes(5, arr)
        var desc = Data()
        desc.append(protoString(1, name))
        desc.append(protoBytes(3, ftype))
        return desc
    }

    private static func convLayer(
        name: String,
        input: String,
        output: String,
        layer l: LayerWeights,
        stride: Int = 1,
        outputShape: [Int]? = nil
    ) -> Data {
        var p = Data()
        p.append(protoVarint(1, UInt64(l.cout)))
        p.append(protoVarint(2, UInt64(l.cin)))
        p.append(protoVarint(10, 1))
        p.append(protoPackedVarints(20, [l.kernelSize, l.kernelSize]))
        p.append(protoPackedVarints(30, [stride, stride]))
        if l.isDeconv {
            p.append(protoVarint(60, 1)) // isDeconvolution = true
        }
        // ValidPadding (50) for k=2 stride=2 conv/deconv; SamePadding (51) for k=3 stride=1 convs
        if l.kernelSize == 2 && stride == 2 {
            p.append(protoBytes(50, Data()))
        } else {
            p.append(protoBytes(51, Data()))
        }
        p.append(protoVarint(70, 1)) // hasBias
        p.append(protoBytes(90, protoBytes(2, l.weights)))
        p.append(protoBytes(91, protoBytes(2, l.bias)))
        if let outputShape {
            p.append(protoPackedVarints(100, outputShape))
        }

        var node = Data()
        node.append(protoString(1, name))
        node.append(protoString(2, input))
        node.append(protoString(3, output))
        node.append(protoBytes(100, p))
        return node
    }

    private static func lreluLayer(name: String, input: String, output: String, alpha: Float = 0.1) -> Data {
        // ActivationParams: 15=leakyReLU -> ActivationLeakyReLU: 1=alpha (float)
        let act = protoBytes(15, protoFloat(1, alpha))
        var node = Data()
        node.append(protoString(1, name))
        node.append(protoString(2, input))
        node.append(protoString(3, output))
        node.append(protoBytes(130, act))
        return node
    }

    private static func addLayer(name: String, input1: String, input2: String, output: String) -> Data {
        var node = Data()
        node.append(protoString(1, name))
        node.append(protoString(2, input1))
        node.append(protoString(2, input2))
        node.append(protoString(3, output))
        node.append(protoBytes(230, Data()))
        return node
    }
}
