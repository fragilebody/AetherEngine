import CoreML
import CoreVideo
import Foundation
import IOSurface
import Metal

/// Real-time 2x neural upscaling options (ArtCNN or Tomori) executed on the Apple Neural Engine.
public struct VideoUpscaleOptions: Sendable, Equatable, Hashable {

    /// The neural upscaler model variant.
    public enum Variant: String, Sendable, CaseIterable, Hashable {
        /// 4 layers, 16 filters (~12k params): fast, 60 fps capable at 1080p -> 4K.
        case c4f16
        /// C4F16 trained to denoise and sharpen.
        case c4f16DS
        /// C4F16 trained to denoise and soften.
        case c4f16DN
        /// 4 layers, 32 filters (~48k params): higher quality 2x luma doubler (24+ fps at 1080p -> 4K on ANE).
        case c4f32
        /// C4F32 trained to denoise and sharpen.
        case c4f32DS
        /// C4F32 trained to denoise and soften.
        case c4f32DN
        /// Tomori Ultra (RGB 3-scale UNet 64/128/192, ~1.53M params).
        case tomoriUltra
        /// Tomori Quality (RGB 3-scale UNet 64/96/160, ~1.05M params, ~26 ms on M2 Pro ANE).
        case tomoriQuality
        /// Tomori Fast (RGB 3-scale UNet 48/96/128, ~0.78M params, ~21 ms on M2 Pro ANE).
        case tomoriFast

        /// True for full-RGB Tomori UNet variants (vs luma-only ArtCNN variants).
        public var isTomori: Bool {
            switch self {
            case .tomoriUltra, .tomoriQuality, .tomoriFast: true
            case .c4f16, .c4f16DS, .c4f16DN, .c4f32, .c4f32DS, .c4f32DN: false
            }
        }

        /// Filter count per hidden layer for ArtCNN variants (16 or 32; 0 for Tomori).
        public var filters: Int {
            switch self {
            case .c4f16, .c4f16DS, .c4f16DN: 16
            case .c4f32, .c4f32DS, .c4f32DN: 32
            case .tomoriUltra, .tomoriQuality, .tomoriFast: 0
            }
        }

        /// Channel widths `(c1, c2, c3)` for Tomori UNet variants; nil for ArtCNN.
        public var tomoriChannels: (Int, Int, Int)? {
            switch self {
            case .tomoriUltra: (64, 128, 192)
            case .tomoriQuality: (64, 96, 160)
            case .tomoriFast: (48, 96, 128)
            case .c4f16, .c4f16DS, .c4f16DN, .c4f32, .c4f32DS, .c4f32DN: nil
            }
        }

        /// Lightweight sibling for automatic step-down when a heavy variant overruns (e.g., 60 fps sources).
        public var stepDownVariant: Variant? {
            stepDownVariant(fallbackWeightsURL: nil)
        }

        /// Lightweight sibling for automatic step-down, checking an optional external `fallbackWeightsURL`
        /// for externally bundled Tomori weights.
        public func stepDownVariant(fallbackWeightsURL: URL?) -> Variant? {
            switch self {
            case .tomoriUltra:
                if TomoriModelBuilder.isBundled(.tomoriQuality, weightsURL: fallbackWeightsURL) {
                    return .tomoriQuality
                }
                if TomoriModelBuilder.isBundled(.tomoriFast, weightsURL: fallbackWeightsURL) {
                    return .tomoriFast
                }
                return .c4f16
            case .tomoriQuality:
                return TomoriModelBuilder.isBundled(.tomoriFast, weightsURL: fallbackWeightsURL) ? .tomoriFast : .c4f16
            case .tomoriFast:
                return .c4f16
            case .c4f32: return .c4f16
            case .c4f32DS: return .c4f16DS
            case .c4f32DN: return .c4f16DN
            case .c4f16, .c4f16DS, .c4f16DN: return nil
            }
        }

        var resourceName: String {
            switch self {
            case .c4f16: "ArtCNN_C4F16"
            case .c4f16DS: "ArtCNN_C4F16_DS"
            case .c4f16DN: "ArtCNN_C4F16_DN"
            case .c4f32: "ArtCNN_C4F32"
            case .c4f32DS: "ArtCNN_C4F32_DS"
            case .c4f32DN: "ArtCNN_C4F32_DN"
            case .tomoriUltra: "Tomori_Ultra"
            case .tomoriQuality: "Tomori_Quality"
            case .tomoriFast: "Tomori_Fast"
            }
        }
    }

    public var variant: Variant
    /// Optional external path to a `.bin` weights file (used when weights are bundled outside AetherEngine).
    public var weightsURL: URL?
    /// Optional external path to a lighter `.bin` weights file used if `variant` steps down (e.g. Quality -> Fast).
    public var fallbackWeightsURL: URL?

    public init(variant: Variant = .c4f32, weightsURL: URL? = nil, fallbackWeightsURL: URL? = nil) {
        self.variant = variant
        self.weightsURL = weightsURL
        self.fallbackWeightsURL = fallbackWeightsURL
    }
}

/// Zero-copy IOSurface Metal + CoreML ANE ArtCNN 2x luma upscaler.
///
/// Pipeline for one frame (`width` x `height` -> `2*width` x `2*height` normalized `[0, 1]` luma):
/// 1. Metal compute `artcnn_prep_luma` normalizes the 8/10-bit Y plane to `[0, 1]` FP16 with an
///    8-pixel edge-replicated border into an IOSurface-backed `OneComponent16Half` buffer.
/// 2. CoreML ANE runs ArtCNN directly on that IOSurface (`MLMultiArray(pixelBuffer:shape:)`) and
///    writes `[4, H+16, W+16]` FP16 into an IOSurface-backed `outputBackings` buffer.
/// 3. Metal compute `artcnn_depth_to_space` crops the 8-pixel border, interleaves the 2x2 subpixels
///    in DCR order, clamps to `[0, 1]`, and writes a private `2W x 2H` `.r16Float` texture.
///
/// Thread-safe: calls are serialized internally. Model compilation/loading happens off the calling thread
/// by default so playback never stalls on the first frame of a new resolution.
final class ArtCNNUpscaler: @unchecked Sendable {

    /// Maximum source dimensions eligible for 2x ArtCNN upscaling (1080p -> 4K).
    static let maxSourceWidth = 1920
    static let maxSourceHeight = 1080
    /// Edge-replication margin on each side to eliminate zero-padding border darkening across 7 conv layers.
    static let edgePad = 8
    /// Rolling frame window for automatic overrun detection.
    static let budgetWindow = 48
    /// Overrun threshold as a fraction of the live frame interval.
    static let budgetFraction = 0.88

    enum Status: Equatable, Sendable {
        case warmingUp(VideoUpscaleOptions.Variant)
        case active(VideoUpscaleOptions.Variant)
        case steppedDown(from: VideoUpscaleOptions.Variant, to: VideoUpscaleOptions.Variant)
        case bypassed(String)
    }

    struct Output {
        let texture: MTLTexture
        let width: Int
        let height: Int
        let aneSeconds: Double
        let gpuSeconds: Double
        let cached: Bool
        let variant: VideoUpscaleOptions.Variant
    }

    private struct ModelKey: Equatable, Hashable {
        let variant: VideoUpscaleOptions.Variant
        let width: Int
        let height: Int
    }

    private struct LoadedSession {
        let key: ModelKey
        let model: MLModel
        let inputBuffer: CVPixelBuffer
        let outputBuffer: CVPixelBuffer
        let inputTexture: MTLTexture
        let outputTexture: MTLTexture
        let provider: MLDictionaryFeatureProvider
        let options: MLPredictionOptions
    }

    private struct CachedLuma {
        let surfaceID: IOSurfaceID
        let variant: VideoUpscaleOptions.Variant
        let width: Int
        let height: Int
        let texture: MTLTexture
    }

    let requestedVariant: VideoUpscaleOptions.Variant
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let prepPipeline: MTLComputePipelineState
    private let d2sPipeline: MTLComputePipelineState
    private let synchronousBuild: Bool
    private let computeUnits: MLComputeUnits
    private let cacheDirectory: URL?
    private let buildQueue = DispatchQueue(label: "AetherEngine.ArtCNNUpscaler.build", qos: .userInitiated)

    private let lock = NSLock()
    private var activeVariant: VideoUpscaleOptions.Variant
    private var _status: Status
    private var session: LoadedSession?
    private var buildingKey: ModelKey?
    private var buildGeneration: UInt64 = 0
    private var failedKeys: Set<ModelKey> = []
    private var recentTimes: [Double] = []
    private var consecutiveFailures = 0
    private var bypassedReason: String?
    /// 2-slot cache of upscaled 2x luma textures keyed by `IOSurfaceID`, so ASS subtitle recomposition
    /// on the same video frame skips the ANE pass completely.
    private var lumaCache: [CachedLuma] = []
    private var described = false

    var status: Status { lock.withLock { _status } }

    /// Whether a source of `sourceSize` shown at `outputSize` should engage 2x ArtCNN upscaling.
    static func shouldUpscale(sourceWidth: Int, sourceHeight: Int, outputWidth: Int, outputHeight: Int) -> Bool {
        guard sourceWidth > 0, sourceHeight > 0,
              sourceWidth <= maxSourceWidth, sourceHeight <= maxSourceHeight,
              outputWidth > 0, outputHeight > 0 else { return false }
        return Double(outputWidth) > Double(sourceWidth) * 1.05 || Double(outputHeight) > Double(sourceHeight) * 1.05
    }

    init?(
        options: VideoUpscaleOptions,
        device: MTLDevice,
        queue: MTLCommandQueue,
        synchronousBuild: Bool = false,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        cacheDirectory: URL? = nil
    ) {
        guard let library = try? device.makeLibrary(source: Self.shaderSource, options: nil),
              let prepFn = library.makeFunction(name: "artcnn_prep_luma"),
              let d2sFn = library.makeFunction(name: "artcnn_depth_to_space"),
              let prepPipeline = try? device.makeComputePipelineState(function: prepFn),
              let d2sPipeline = try? device.makeComputePipelineState(function: d2sFn)
        else { return nil }

        self.requestedVariant = options.variant
        self.activeVariant = options.variant
        self._status = .warmingUp(options.variant)
        self.device = device
        self.queue = queue
        self.prepPipeline = prepPipeline
        self.d2sPipeline = d2sPipeline
        self.synchronousBuild = synchronousBuild
        self.computeUnits = computeUnits
        self.cacheDirectory = cacheDirectory
    }

    /// Upscales `luma` (`width` x `height`) by 2x to normalized `[0, 1]` FP16 luma (`2*width` x `2*height`).
    /// Returns `nil` while the ANE model is warming up, when bypassed after overrun/failure, or on error.
    func upscale(
        luma: MTLTexture,
        surfaceID: IOSurfaceID?,
        width: Int,
        height: Int,
        yScale: Float,
        yOffset: Float,
        frameInterval: Double? = nil
    ) -> Output? {
        guard width > 0, height > 0, width <= Self.maxSourceWidth, height <= Self.maxSourceHeight else { return nil }

        lock.lock()
        defer { lock.unlock() }

        guard bypassedReason == nil else { return nil }
        let variant = activeVariant

        if let surfaceID,
           let idx = lumaCache.firstIndex(where: {
               $0.surfaceID == surfaceID && $0.variant == variant && $0.width == width && $0.height == height
           }) {
            let hit = lumaCache.remove(at: idx)
            lumaCache.append(hit)
            return Output(texture: hit.texture, width: width * 2, height: height * 2,
                          aneSeconds: 0, gpuSeconds: 0, cached: true, variant: variant)
        }

        let key = ModelKey(variant: variant, width: width, height: height)
        guard let activeSession = resolveSessionLocked(for: key) else { return nil }

        let started = DispatchTime.now().uptimeNanoseconds

        // 1. Metal prep: normalize Y plane -> [0, 1] FP16 with 8-px edge-replicated pad into ANE input IOSurface.
        guard let prepCB = queue.makeCommandBuffer(),
              let prepEnc = prepCB.makeComputeCommandEncoder() else {
            return recordFailureLocked("no Metal command buffer for prep")
        }
        var prepParams = PrepParams(
            srcWidth: UInt32(width), srcHeight: UInt32(height),
            pad: Int32(Self.edgePad), yScale: yScale, yOffset: yOffset
        )
        prepEnc.setComputePipelineState(prepPipeline)
        prepEnc.setBytes(&prepParams, length: MemoryLayout<PrepParams>.size, index: 0)
        prepEnc.setTexture(luma, index: 0)
        prepEnc.setTexture(activeSession.inputTexture, index: 1)
        dispatch(prepEnc, pipeline: prepPipeline,
                 width: activeSession.inputTexture.width, height: activeSession.inputTexture.height)
        prepEnc.endEncoding()
        prepCB.commit()
        prepCB.waitUntilCompleted()
        guard prepCB.status == .completed else {
            return recordFailureLocked("prep command buffer failed: \(prepCB.error?.localizedDescription ?? "unknown")")
        }
        let prepGPU = max(0, prepCB.gpuEndTime - prepCB.gpuStartTime)

        // 2. CoreML ANE inference (zero-copy IOSurface input & outputBackings).
        let aneStart = DispatchTime.now().uptimeNanoseconds
        do {
            _ = try activeSession.model.prediction(from: activeSession.provider, options: activeSession.options)
        } catch {
            return recordFailureLocked("ANE prediction failed: \(error.localizedDescription)")
        }
        let aneSeconds = Double(DispatchTime.now().uptimeNanoseconds - aneStart) / 1_000_000_000

        // 3. Metal depth-to-space: unpad 8 px + 2x DCR interleave -> private 2W x 2H r16Float texture.
        guard let outTexture = acquireOutputTextureLocked(width: width * 2, height: height * 2),
              let d2sCB = queue.makeCommandBuffer(),
              let d2sEnc = d2sCB.makeComputeCommandEncoder() else {
            return recordFailureLocked("no Metal output texture or command buffer for depth-to-space")
        }
        var d2sParams = D2SParams(
            outWidth: UInt32(width * 2), outHeight: UInt32(height * 2),
            paddedHeight: UInt32(height + Self.edgePad * 2), pad: UInt32(Self.edgePad)
        )
        d2sEnc.setComputePipelineState(d2sPipeline)
        d2sEnc.setBytes(&d2sParams, length: MemoryLayout<D2SParams>.size, index: 0)
        d2sEnc.setTexture(activeSession.outputTexture, index: 0)
        d2sEnc.setTexture(outTexture, index: 1)
        dispatch(d2sEnc, pipeline: d2sPipeline, width: width * 2, height: height * 2)
        d2sEnc.endEncoding()
        d2sCB.commit()
        d2sCB.waitUntilCompleted()
        guard d2sCB.status == .completed else {
            return recordFailureLocked("depth-to-space command buffer failed: \(d2sCB.error?.localizedDescription ?? "unknown")")
        }
        let d2sGPU = max(0, d2sCB.gpuEndTime - d2sCB.gpuStartTime)
        let totalSeconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000_000

        consecutiveFailures = 0
        if !described {
            described = true
            EngineLog.emit(String(format: "[Upscale] ArtCNN %@ active: %dx%d -> %dx%d (ANE %.1f ms, GPU %.2f ms)",
                                  variant.rawValue, width, height, width * 2, height * 2,
                                  aneSeconds * 1000, (prepGPU + d2sGPU) * 1000),
                           category: .engine)
        }
        if case .warmingUp = _status {
            _status = variant == requestedVariant ? .active(variant) : .steppedDown(from: requestedVariant, to: variant)
        }

        if let surfaceID {
            lumaCache.append(CachedLuma(surfaceID: surfaceID, variant: variant,
                                        width: width, height: height, texture: outTexture))
            if lumaCache.count > 2 { lumaCache.removeFirst() }
        }

        recordTimingLocked(totalSeconds, frameInterval: frameInterval, width: width, height: height)

        return Output(texture: outTexture, width: width * 2, height: height * 2,
                      aneSeconds: aneSeconds, gpuSeconds: prepGPU + d2sGPU, cached: false, variant: variant)
    }

    // MARK: - Session lifecycle & budget watchdog

    private func resolveSessionLocked(for key: ModelKey) -> LoadedSession? {
        if let session, session.key == key { return session }
        guard !failedKeys.contains(key) else { return nil }
        if synchronousBuild {
            do {
                let built = try buildSession(for: key)
                session = built
                return built
            } catch {
                failedKeys.insert(key)
                bypassedReason = "build failed: \(error)"
                _status = .bypassed(bypassedReason!)
                EngineLog.emit("[Upscale] ArtCNN \(key.variant.rawValue) failed to build: \(error)", category: .engine)
                return nil
            }
        }
        if buildingKey != key {
            buildingKey = key
            buildGeneration &+= 1
            let gen = buildGeneration
            let units = computeUnits
            let cacheDir = cacheDirectory
            let dev = device
            buildQueue.async { [weak self] in
                guard let self else { return }
                let t0 = DispatchTime.now().uptimeNanoseconds
                do {
                    let built = try Self.makeSession(for: key, device: dev, computeUnits: units, cacheDirectory: cacheDir)
                    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000
                    self.lock.withLock {
                        guard self.buildGeneration == gen else { return }
                        self.session = built
                        self.buildingKey = nil
                        self._status = key.variant == self.requestedVariant
                            ? .active(key.variant)
                            : .steppedDown(from: self.requestedVariant, to: key.variant)
                    }
                    EngineLog.emit(String(format: "[Upscale] ArtCNN %@ ready for %dx%d in %.0f ms",
                                          key.variant.rawValue, key.width, key.height, ms),
                                   category: .engine)
                } catch {
                    self.lock.withLock {
                        guard self.buildGeneration == gen else { return }
                        self.buildingKey = nil
                        self.failedKeys.insert(key)
                        self.bypassedReason = "build failed: \(error)"
                        self._status = .bypassed(self.bypassedReason!)
                    }
                    EngineLog.emit("[Upscale] ArtCNN \(key.variant.rawValue) unavailable: \(error)", category: .engine)
                }
            }
        }
        // While a stepped-down model is still loading, pass frames through cleanly.
        return nil
    }

    private func buildSession(for key: ModelKey) throws -> LoadedSession {
        try Self.makeSession(for: key, device: device, computeUnits: computeUnits, cacheDirectory: cacheDirectory)
    }

    private static func makeSession(
        for key: ModelKey, device: MTLDevice, computeUnits: MLComputeUnits, cacheDirectory: URL?
    ) throws -> LoadedSession {
        let paddedW = key.width + edgePad * 2
        let paddedH = key.height + edgePad * 2
        let model = try ArtCNNModelBuilder.loadModel(
            variant: key.variant, width: paddedW, height: paddedH,
            computeUnits: computeUnits, cacheDirectory: cacheDirectory
        )
        let inPB = try makeHalfPixelBuffer(width: paddedW, height: paddedH)
        let outPB = try makeHalfPixelBuffer(width: paddedW, height: paddedH * 4)
        let inArr = MLMultiArray(pixelBuffer: inPB, shape: [1, NSNumber(value: paddedH), NSNumber(value: paddedW)])
        let outArr = MLMultiArray(pixelBuffer: outPB, shape: [4, NSNumber(value: paddedH), NSNumber(value: paddedW)])

        guard let inSurface = CVPixelBufferGetIOSurface(inPB)?.takeUnretainedValue(),
              let outSurface = CVPixelBufferGetIOSurface(outPB)?.takeUnretainedValue() else {
            throw ArtCNNModelBuilder.BuildError.invalidWeights("no IOSurface on FP16 buffer")
        }
        let inDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: paddedW, height: paddedH, mipmapped: false
        )
        inDesc.usage = [.shaderRead, .shaderWrite]
        let outDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: paddedW, height: paddedH * 4, mipmapped: false
        )
        outDesc.usage = [.shaderRead]
        guard let inTex = device.makeTexture(descriptor: inDesc, iosurface: inSurface, plane: 0),
              let outTex = device.makeTexture(descriptor: outDesc, iosurface: outSurface, plane: 0) else {
            throw ArtCNNModelBuilder.BuildError.invalidWeights("Metal texture over IOSurface failed")
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: inArr)])
        let options = MLPredictionOptions()
        options.outputBackings = ["y": outArr]

        // Warm up the ANE plan off the playback thread so frame #1 avoids the ~100 ms cold page-in.
        _ = try? model.prediction(from: provider, options: options)

        return LoadedSession(
            key: key, model: model, inputBuffer: inPB, outputBuffer: outPB,
            inputTexture: inTex, outputTexture: outTex, provider: provider, options: options
        )
    }

    private static func makeHalfPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &buffer
        )
        guard status == kCVReturnSuccess, let buffer else {
            throw ArtCNNModelBuilder.BuildError.invalidWeights("CVPixelBufferCreate failed: \(status)")
        }
        return buffer
    }

    /// Reuses an existing texture when we don't need to keep a cached entry alive, otherwise allocates a fresh one.
    private func acquireOutputTextureLocked(width: Int, height: Int) -> MTLTexture? {
        // Keep at most 2 cached textures; if cache is full and matches size, recycle the oldest entry's texture.
        if lumaCache.count >= 2, lumaCache[0].width == width / 2, lumaCache[0].height == height / 2 {
            return lumaCache.removeFirst().texture
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: width, height: height, mipmapped: false
        )
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    private func recordFailureLocked(_ reason: String) -> Output? {
        consecutiveFailures += 1
        if consecutiveFailures >= 3 {
            bypassedReason = reason
            _status = .bypassed(reason)
            EngineLog.emit("[Upscale] ArtCNN bypassed after 3 failures: \(reason)", category: .engine)
        }
        return nil
    }

    /// Test seam: feeds a synthetic frame duration into the rolling overrun watchdog.
    func recordFrameDurationForTesting(_ seconds: Double, frameInterval: Double, width: Int, height: Int) {
        lock.withLock {
            recordTimingLocked(seconds, frameInterval: frameInterval, width: width, height: height)
        }
    }

    private func recordTimingLocked(_ seconds: Double, frameInterval: Double?, width: Int, height: Int) {
        guard let frameInterval, frameInterval > 0 else { return }
        recentTimes.append(seconds)
        guard recentTimes.count >= Self.budgetWindow else { return }
        let sorted = recentTimes.sorted()
        let median = sorted[sorted.count / 2]
        recentTimes.removeAll(keepingCapacity: true)
        let budget = frameInterval * Self.budgetFraction
        guard median > budget else { return }

        if let next = activeVariant.stepDownVariant {
            let from = activeVariant
            activeVariant = next
            _status = .steppedDown(from: requestedVariant, to: next)
            lumaCache.removeAll()
            described = false
            EngineLog.emit(String(
                format: "[Upscale] ArtCNN %@ overran (median %.1f ms > %.1f ms budget for %.1f ms interval at %dx%d), stepping down to %@",
                from.rawValue, median * 1000, budget * 1000, frameInterval * 1000, width, height, next.rawValue),
                           category: .engine)
            // Kick off async load for the lighter variant right away.
            _ = resolveSessionLocked(for: ModelKey(variant: next, width: width, height: height))
        } else {
            let reason = String(format: "over budget (median %.1f ms > %.1f ms)", median * 1000, budget * 1000)
            bypassedReason = reason
            _status = .bypassed(reason)
            session = nil
            lumaCache.removeAll()
            EngineLog.emit("[Upscale] ArtCNN \(activeVariant.rawValue) bypassed: \(reason)", category: .engine)
        }
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / w))
        let tg = MTLSize(width: w, height: h, depth: 1)
        if device.supportsFamily(.apple4) {
            encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg)
        } else {
            encoder.dispatchThreadgroups(
                MTLSize(width: (width + w - 1) / w, height: (height + h - 1) / h, depth: 1),
                threadsPerThreadgroup: tg
            )
        }
    }

    // MARK: - Metal Prep & Depth-to-Space Shaders

    private struct PrepParams {
        var srcWidth: UInt32
        var srcHeight: UInt32
        var pad: Int32
        var yScale: Float
        var yOffset: Float
    }

    private struct D2SParams {
        var outWidth: UInt32
        var outHeight: UInt32
        var paddedHeight: UInt32
        var pad: UInt32
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct PrepParams {
        uint srcWidth;
        uint srcHeight;
        int pad;
        float yScale;
        float yOffset;
    };

    struct D2SParams {
        uint outWidth;
        uint outHeight;
        uint paddedHeight;
        uint pad;
    };

    // Normalizes 8/10-bit luma plane into [0, 1] FP16 with edge-replicated padding for CoreML ANE.
    kernel void artcnn_prep_luma(
        constant PrepParams &p [[buffer(0)]],
        texture2d<float, access::read> yIn [[texture(0)]],
        texture2d<half, access::write> yOut [[texture(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= yOut.get_width() || gid.y >= yOut.get_height()) { return; }
        int2 srcCoord = clamp(int2(gid) - int2(p.pad), int2(0), int2(int(p.srcWidth) - 1, int(p.srcHeight) - 1));
        float y = saturate(yIn.read(uint2(srcCoord)).r * p.yScale + p.yOffset);
        yOut.write(half4(half(y), 0.0h, 0.0h, 1.0h), gid);
    }

    // Crops the edge-replicated margin and performs 2x DCR depth-to-space into [0, 1] FP16 luma.
    kernel void artcnn_depth_to_space(
        constant D2SParams &p [[buffer(0)]],
        texture2d<half, access::read> y4 [[texture(0)]],
        texture2d<half, access::write> outY [[texture(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= p.outWidth || gid.y >= p.outHeight) { return; }
        uint sx = (gid.x >> 1) + p.pad;
        uint sy = (gid.y >> 1) + p.pad;
        uint sub = ((gid.y & 1) << 1) | (gid.x & 1);
        half y = clamp(y4.read(uint2(sx, sub * p.paddedHeight + sy)).r, half(0.0h), half(1.0h));
        outY.write(half4(y, 0.0h, 0.0h, 1.0h), gid);
    }
    """
}
