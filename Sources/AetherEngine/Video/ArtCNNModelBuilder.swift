import CoreML
import Foundation

/// Builds and disk-caches CoreML `.mlmodelc` bundles for any ArtCNN C4 variant and input spatial size
/// directly from the compact bundled FP16 weight blobs (`Resources/ArtCNN/*.bin`).
///
/// Why build dynamically: ArtCNN's weights are only 24 KB (C4F16) or 93 KB (C4F32) in FP16, while the
/// Apple Neural Engine executes fastest with static shapes matched to the exact video resolution
/// (1920x1080, 1920x800, 1440x1080, 1280x720, etc.). Generating the CoreML Spec v7 NeuralNetwork
/// protobuf in-process takes ~1 ms and `MLModel.compileModel(at:)` takes ~6 ms; compiled `.mlmodelc`
/// directories are cached in Caches so subsequent loads of the same `(variant, width, height)` skip
/// compilation completely.
enum ArtCNNModelBuilder {

    struct Weights: Sendable {
        let filters: Int
        /// 7 layers: `(1->F)`, `(F->F)` x5, `(F->4)`. Each entry holds raw IEEE-754 little-endian FP16 bytes.
        let layers: [(weights: Data, bias: Data)]
    }

    enum BuildError: Error, CustomStringConvertible {
        case missingResource(String)
        case invalidWeights(String)
        case compileFailed(Error)

        var description: String {
            switch self {
            case .missingResource(let name): "ArtCNN weights resource missing: \(name)"
            case .invalidWeights(let msg): "ArtCNN weights invalid: \(msg)"
            case .compileFailed(let err): "ArtCNN CoreML compile failed: \(err)"
            }
        }
    }

    private static let cacheVersion = "v1"
    private static let maxCachedModels = 16
    private static let cacheLock = NSLock()

    /// Loads and validates the bundled FP16 weight binary for `variant`.
    static func loadWeights(for variant: VideoUpscaleOptions.Variant) throws -> Weights {
        let resource = variant.resourceName
        let url = Bundle.module.url(forResource: resource, withExtension: "bin", subdirectory: "ArtCNN")
            ?? Bundle.module.url(forResource: resource, withExtension: "bin")
        guard let url else { throw BuildError.missingResource("\(resource).bin") }
        let data = try Data(contentsOf: url)
        return try parseWeights(data, expectedFilters: variant.filters)
    }

    /// Parses an `"ACNN"` v1 FP16 weight blob (internal for tests).
    static func parseWeights(_ data: Data, expectedFilters: Int) throws -> Weights {
        guard data.count >= 16 else { throw BuildError.invalidWeights("header truncated") }
        guard data[0] == 0x41, data[1] == 0x43, data[2] == 0x4E, data[3] == 0x4E else {
            throw BuildError.invalidWeights("bad magic")
        }
        func readU32(_ offset: Int) -> Int {
            var v: UInt32 = 0
            _ = withUnsafeMutableBytes(of: &v) { dst in
                data.copyBytes(to: dst, from: offset..<(offset + 4))
            }
            return Int(UInt32(littleEndian: v))
        }
        let version = readU32(4)
        let filters = readU32(8)
        let layerCount = readU32(12)
        guard version == 1 else { throw BuildError.invalidWeights("unsupported version \(version)") }
        guard filters == expectedFilters else {
            throw BuildError.invalidWeights("filters \(filters) != expected \(expectedFilters)")
        }
        guard layerCount == 7 else { throw BuildError.invalidWeights("layerCount \(layerCount) != 7") }

        let shapes: [(ci: Int, co: Int)] = [
            (1, filters),
            (filters, filters),
            (filters, filters),
            (filters, filters),
            (filters, filters),
            (filters, filters),
            (filters, 4),
        ]
        var cursor = 16
        var layers: [(weights: Data, bias: Data)] = []
        layers.reserveCapacity(7)
        for (ci, co) in shapes {
            let wBytes = co * ci * 9 * 2
            let bBytes = co * 2
            guard cursor + wBytes + bBytes <= data.count else {
                throw BuildError.invalidWeights("payload truncated at offset \(cursor)")
            }
            let w = data.subdata(in: cursor..<(cursor + wBytes))
            cursor += wBytes
            let b = data.subdata(in: cursor..<(cursor + bBytes))
            cursor += bBytes
            layers.append((w, b))
        }
        guard cursor == data.count else {
            throw BuildError.invalidWeights("trailing bytes: \(data.count - cursor)")
        }
        return Weights(filters: filters, layers: layers)
    }

    /// Serializes a CoreML Spec v7 `NeuralNetwork` `.mlmodel` for `weights` at input shape `[1, height, width]`
    /// and output shape `[4, height, width]`, both FP16.
    ///
    /// Exact ArtCNN C4 topology:
    /// - `conv0` (1 -> F, 3x3, no ReLU) -> `c0`
    /// - `conv1..conv4` (F -> F, 3x3 + ReLU) -> `c1..c4`
    /// - `conv5` (F -> F, 3x3, no ReLU) -> `c5`
    /// - `skip` = `Add(c5, c0)` -> `s`
    /// - `conv6` (F -> 4, 3x3, no ReLU) -> `y`
    static func serializeMLModel(weights: Weights, width: Int, height: Int) -> Data {
        let f = weights.filters
        var layers: [Data] = []
        layers.reserveCapacity(12)

        layers.append(convLayer(name: "conv0", input: "x", output: "c0", ci: 1, co: f,
                                weights: weights.layers[0].weights, bias: weights.layers[0].bias))

        var prev = "c0"
        for i in 1...4 {
            let raw = "c\(i)_raw"
            let out = "c\(i)"
            layers.append(convLayer(name: "conv\(i)", input: prev, output: raw, ci: f, co: f,
                                    weights: weights.layers[i].weights, bias: weights.layers[i].bias))
            layers.append(reluLayer(name: "relu\(i)", input: raw, output: out))
            prev = out
        }

        layers.append(convLayer(name: "conv5", input: prev, output: "c5", ci: f, co: f,
                                weights: weights.layers[5].weights, bias: weights.layers[5].bias))
        layers.append(addLayer(name: "skip", input1: "c5", input2: "c0", output: "s"))
        layers.append(convLayer(name: "conv6", input: "s", output: "y", ci: f, co: 4,
                                weights: weights.layers[6].weights, bias: weights.layers[6].bias))

        var desc = Data()
        desc.append(protoBytes(1, featureDesc(name: "x", shape: [1, height, width])))
        desc.append(protoBytes(10, featureDesc(name: "y", shape: [4, height, width])))

        var nn = Data()
        for layer in layers { nn.append(protoBytes(1, layer)) }

        var model = Data()
        model.append(protoVarint(1, 7)) // specificationVersion = 7 (FP16 MultiArray I/O)
        model.append(protoBytes(2, desc))
        model.append(protoBytes(500, nn))
        return model
    }

    /// Returns a loaded `MLModel` configured for Apple Neural Engine execution for `(variant, width, height)`,
    /// reusing the on-disk `.mlmodelc` cache when present.
    static func loadModel(
        variant: VideoUpscaleOptions.Variant,
        width: Int,
        height: Int,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        cacheDirectory: URL? = nil
    ) throws -> MLModel {
        let compiledURL = try compiledModelURL(variant: variant, width: width, height: height,
                                               cacheDirectory: cacheDirectory)
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        do {
            return try MLModel(contentsOf: compiledURL, configuration: config)
        } catch {
            // A corrupted cache entry should not poison future loads: rebuild once.
            try? FileManager.default.removeItem(at: compiledURL)
            let rebuiltURL = try compiledModelURL(variant: variant, width: width, height: height,
                                                  cacheDirectory: cacheDirectory)
            return try MLModel(contentsOf: rebuiltURL, configuration: config)
        }
    }

    /// Returns the URL of a compiled `.mlmodelc` for `(variant, width, height)`, compiling and caching it if needed.
    static func compiledModelURL(
        variant: VideoUpscaleOptions.Variant,
        width: Int,
        height: Int,
        cacheDirectory: URL? = nil
    ) throws -> URL {
        let dir = cacheDirectory ?? defaultCacheDirectory()
        let key = "\(variant.rawValue)_\(width)x\(height)_\(cacheVersion).mlmodelc"
        let cachedURL = dir.appendingPathComponent(key, isDirectory: true)
        let fm = FileManager.default

        let exists: Bool = cacheLock.withLock {
            guard fm.fileExists(atPath: cachedURL.path) else { return false }
            try? fm.setAttributes([.modificationDate: Date()], ofItemAtPath: cachedURL.path)
            return true
        }
        if exists { return cachedURL }

        let weights = try loadWeights(for: variant)
        let proto = serializeMLModel(weights: weights, width: width, height: height)

        let tmpDir = fm.temporaryDirectory.appendingPathComponent("AetherArtCNN-\(UUID().uuidString)", isDirectory: true)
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

        return cacheLock.withLock {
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
                // Fall back to the temp compiled copy if the cache directory isn't writable.
                return compiledTemp
            }
        }
    }

    static func defaultCacheDirectory() -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("AetherEngine/ArtCNN", isDirectory: true)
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
        // ArrayFeatureType: 1=shape (packed int64), 2=dataType (FLOAT16 = 65552)
        var arr = Data()
        arr.append(protoPackedVarints(1, shape))
        arr.append(protoVarint(2, 65552))
        // FeatureType: 5=multiArrayType
        let ftype = protoBytes(5, arr)
        // FeatureDescription: 1=name, 3=type
        var desc = Data()
        desc.append(protoString(1, name))
        desc.append(protoBytes(3, ftype))
        return desc
    }

    private static func convLayer(
        name: String, input: String, output: String, ci: Int, co: Int, weights: Data, bias: Data
    ) -> Data {
        // ConvolutionLayerParams:
        // 1=outputChannels, 2=kernelChannels, 10=nGroups, 20=kernelSize, 30=stride,
        // 51=same (SamePadding), 70=hasBias, 90=weights (WeightParams.float16Value=2), 91=bias
        var p = Data()
        p.append(protoVarint(1, UInt64(co)))
        p.append(protoVarint(2, UInt64(ci)))
        p.append(protoVarint(10, 1))
        p.append(protoPackedVarints(20, [3, 3]))
        p.append(protoPackedVarints(30, [1, 1]))
        p.append(protoBytes(51, Data()))
        p.append(protoVarint(70, 1))
        p.append(protoBytes(90, protoBytes(2, weights)))
        p.append(protoBytes(91, protoBytes(2, bias)))

        var layer = Data()
        layer.append(protoString(1, name))
        layer.append(protoString(2, input))
        layer.append(protoString(3, output))
        layer.append(protoBytes(100, p))
        return layer
    }

    private static func reluLayer(name: String, input: String, output: String) -> Data {
        // NeuralNetworkLayer: 130=activation -> ActivationParams: 10=ReLU {}
        var layer = Data()
        layer.append(protoString(1, name))
        layer.append(protoString(2, input))
        layer.append(protoString(3, output))
        layer.append(protoBytes(130, protoBytes(10, Data())))
        return layer
    }

    private static func addLayer(name: String, input1: String, input2: String, output: String) -> Data {
        // NeuralNetworkLayer: 230=add (AddLayerParams {})
        var layer = Data()
        layer.append(protoString(1, name))
        layer.append(protoString(2, input1))
        layer.append(protoString(2, input2))
        layer.append(protoString(3, output))
        layer.append(protoBytes(230, Data()))
        return layer
    }
}
