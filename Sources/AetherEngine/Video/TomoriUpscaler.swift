import CoreML
import CoreVideo
import Foundation
import IOSurface
import Metal

/// Zero-copy IOSurface Metal + CoreML ANE full-RGB 2x residual upscaler for **Tomori**
/// (3-scale full-RGB UNet).
///
/// Pipeline for one frame (`width` x `height` Y'CbCr -> fused 4K RGB render in `VideoDitherer`):
/// 1. Metal compute `tomori_prep_s2d` decodes Y'CbCr using `VideoDitherer`'s exact colour matrix/range/chromaOffset
///    (and optional 4-tap deband threshold average at source resolution), edge-replicates to optimal 64B-aligned
///    s2d dimensions (`548x992` for 1080p: 8px V / 32px H pad, `29.29 ms` ANE on M2 Pro), and writes Space-to-Depth
///    2x FP16 directly into an IOSurface-backed `MTLBuffer(bytesNoCopy:)` (`[1, 12, hS2D, wS2D]`).
/// 2. CoreML ANE (`.cpuAndNeuralEngine`) executes the 15-layer UNet into one of two cached IOSurface-backed
///    output buffers (`[1, 48, hS2D, wS2D]`, `MTLBuffer(bytesNoCopy:)`).
/// 3. `VideoDitherer` fuses `4x Depth-to-Space delta + hardware bilinear 2x base_rgb + ASS overlay + debandGrain
///    + fruit dither` into a single 4K render pass — zero intermediate `3840x2160` RGBA16F texture (saving
///    `133 MB/frame`), while the 2-slot `IOSurfaceID` cache skips Prep + ANE on 60fps ASS redraws.
final class TomoriUpscaler: @unchecked Sendable {

    static let maxSourceWidth = 1920
    static let maxSourceHeight = 1080
    static let minEdgePad = 8
    static let budgetWindow = 48
    /// Slightly higher ceiling than ArtCNN because the timed block includes Prep + ANE + final 4K fused pass.
    static let budgetFraction = 0.92

    struct PadLayout: Equatable, Sendable {
        let srcWidth: Int
        let srcHeight: Int
        let padLeft: Int
        let padRight: Int
        let padTop: Int
        let padBottom: Int
        let s2dWidth: Int
        let s2dHeight: Int

        /// Computes optimal stride-8 phase-aligned, 64B-row-aligned s2d dimensions:
        /// - `padTop = 8`, `padLeft >= 8` and both `padLeft % 8 == 0`, `padTop % 8 == 0`
        /// - `s2dHeight` divisible by 4; `s2dWidth` divisible by 32 (64 bytes in FP16 -> optimal ANE SRAM tiling,
        ///   e.g. `1920x1080` -> `548x992` with `padTop=8, padLeft=32`, ~3.4 ms faster than `548x968`).
        static func forSource(width: Int, height: Int) -> PadLayout {
            let padTop = minEdgePad
            let padBottom = minEdgePad + (8 - (height + minEdgePad * 2) % 8) % 8
            let paddedH = height + padTop + padBottom
            let s2dH = paddedH / 2

            let minWS2D = ((width + minEdgePad * 2 + 7) / 8) * 4
            let s2dW = ((minWS2D + 31) / 32) * 32
            let paddedW = s2dW * 2
            let totalHPad = paddedW - width
            let padLeft = max(minEdgePad, ((totalHPad / 2) / 8) * 8)
            let padRight = totalHPad - padLeft

            return PadLayout(
                srcWidth: width, srcHeight: height,
                padLeft: padLeft, padRight: padRight,
                padTop: padTop, padBottom: padBottom,
                s2dWidth: s2dW, s2dHeight: s2dH
            )
        }
    }

    enum Status: Equatable, Sendable {
        case warmingUp(VideoUpscaleOptions.Variant)
        case active(VideoUpscaleOptions.Variant)
        case steppedDown(from: VideoUpscaleOptions.Variant, to: VideoUpscaleOptions.Variant)
        case bypassed(String)
    }

    struct Output {
        /// Zero-copy `MTLBuffer` backing FP16 output (`[1, 12, padH, padW]` for v2 or `[1, 48, s2dH, s2dW]` for v1).
        let deltaBuffer: MTLBuffer
        let layout: PadLayout
        let outHeight: Int
        let d2sShift: UInt32
        let outRowStrideHalfs: Int
        let aneSeconds: Double
        let gpuSeconds: Double
        let cached: Bool
        let variant: VideoUpscaleOptions.Variant
        /// Keeps the backing `CVPixelBuffer` alive for the duration of the GPU merge pass.
        let backingOwner: CVPixelBuffer
    }

    private struct ModelKey: Equatable, Hashable {
        let variant: VideoUpscaleOptions.Variant
        let width: Int
        let height: Int
    }

    private final class OutputSlot {
        let pixelBuffer: CVPixelBuffer
        let multiArray: MLMultiArray
        let metalBuffer: MTLBuffer
        let rowStrideHalfs: Int
        var surfaceID: IOSurfaceID?
        var debandSignature: UInt64 = 0
        var lastUsedStamp: UInt64 = 0

        init(pixelBuffer: CVPixelBuffer, multiArray: MLMultiArray, metalBuffer: MTLBuffer, rowStrideHalfs: Int) {
            self.pixelBuffer = pixelBuffer
            self.multiArray = multiArray
            self.metalBuffer = metalBuffer
            self.rowStrideHalfs = rowStrideHalfs
        }
    }

    private struct LoadedSession {
        let key: ModelKey
        let layout: PadLayout
        let model: MLModel
        let outHeight: Int
        let d2sShift: UInt32
        let inputBuffer: CVPixelBuffer
        let inputMetalBuffer: MTLBuffer
        let inRowStrideHalfs: Int
        let provider: MLDictionaryFeatureProvider
        /// 2 reusable output slots keyed by `IOSurfaceID` so 60fps ASS redraws skip Prep + ANE cleanly.
        let outputSlots: [OutputSlot]
    }

    let requestedVariant: VideoUpscaleOptions.Variant
    private let weightsURL: URL?
    private let fallbackWeightsURL: URL?
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let prepPipeline: MTLComputePipelineState
    private let synchronousBuild: Bool
    private let computeUnits: MLComputeUnits
    private let cacheDirectory: URL?
    private let buildQueue = DispatchQueue(label: "AetherEngine.TomoriUpscaler.build", qos: .userInitiated)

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
    /// Non-nil once Tomori stepped down to a non-Tomori ArtCNN variant (e.g. `.c4f16`).
    private var _fallbackArtCNNVariant: VideoUpscaleOptions.Variant?
    private var cacheStamp: UInt64 = 0
    private var described = false

    var status: Status { lock.withLock { _status } }
    var fallbackArtCNNVariant: VideoUpscaleOptions.Variant? { lock.withLock { _fallbackArtCNNVariant } }

    static func shouldUpscale(sourceWidth: Int, sourceHeight: Int, outputWidth: Int, outputHeight: Int) -> Bool {
        ArtCNNUpscaler.shouldUpscale(sourceWidth: sourceWidth, sourceHeight: sourceHeight,
                                     outputWidth: outputWidth, outputHeight: outputHeight)
    }

    init?(
        options: VideoUpscaleOptions,
        device: MTLDevice,
        queue: MTLCommandQueue,
        synchronousBuild: Bool = false,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        cacheDirectory: URL? = nil
    ) {
        guard options.variant.isTomori else { return nil }
        guard let library = try? device.makeLibrary(source: Self.shaderSource, options: nil),
              let prepFn = library.makeFunction(name: "tomori_prep_s2d"),
              let prepPipeline = try? device.makeComputePipelineState(function: prepFn)
        else { return nil }

        // Never use .cpuAndGPU for Tomori: 48 * hS2D > 16384 aborts Metal validation inside CoreML.
        let safeUnits: MLComputeUnits = (computeUnits == .cpuAndGPU) ? .cpuAndNeuralEngine : computeUnits
        self.requestedVariant = options.variant
        self.weightsURL = options.weightsURL
        self.fallbackWeightsURL = options.fallbackWeightsURL
        self.activeVariant = options.variant
        self._status = .warmingUp(options.variant)
        self.device = device
        self.queue = queue
        self.prepPipeline = prepPipeline
        self.synchronousBuild = synchronousBuild
        self.computeUnits = safeUnits
        self.cacheDirectory = cacheDirectory
    }

    /// Runs Prep + CoreML ANE for one Y'CbCr frame, returning the zero-copy FP16 delta `MTLBuffer`
    /// for `VideoDitherer`'s fused single-pass 4K render.
    func upscale(
        luma: MTLTexture,
        chroma: MTLTexture,
        surfaceID: IOSurfaceID?,
        width: Int,
        height: Int,
        params: DitherShaderParams,
        debandRangeSourcePx: Float,
        frameInterval: Double? = nil
    ) -> Output? {
        guard width > 0, height > 0, width <= Self.maxSourceWidth, height <= Self.maxSourceHeight else { return nil }

        lock.lock()
        defer { lock.unlock() }

        guard bypassedReason == nil, _fallbackArtCNNVariant == nil else { return nil }
        let variant = activeVariant
        let key = ModelKey(variant: variant, width: width, height: height)
        guard let activeSession = resolveSessionLocked(for: key) else { return nil }

        // Deband signature (iterations + threshold + range) invalidates cache if filter settings change live.
        let debandSig = (UInt64(params.debandIterations) << 48)
            ^ UInt64(params.debandThreshold.x.bitPattern)
            ^ (UInt64(debandRangeSourcePx.bitPattern) << 16)

        if let surfaceID,
           let hit = activeSession.outputSlots.first(where: {
               $0.surfaceID == surfaceID && $0.debandSignature == debandSig
           }) {
            cacheStamp &+= 1
            hit.lastUsedStamp = cacheStamp
            return Output(
                deltaBuffer: hit.metalBuffer,
                layout: activeSession.layout,
                outHeight: activeSession.outHeight,
                d2sShift: activeSession.d2sShift,
                outRowStrideHalfs: hit.rowStrideHalfs,
                aneSeconds: 0,
                gpuSeconds: 0,
                cached: true,
                variant: variant,
                backingOwner: hit.pixelBuffer
            )
        }

        // Pick the least-recently-used output slot (2 slots keep current + previous frame alive).
        let slot = activeSession.outputSlots.min(by: { $0.lastUsedStamp < $1.lastUsedStamp })!

        // 1. Metal Prep: Y'CbCr (+ optional 1080p deband threshold average) -> RGB [0,1] -> padded S2D FP16 buffer.
        guard let prepCB = queue.makeCommandBuffer(),
              let prepEnc = prepCB.makeComputeCommandEncoder() else {
            return recordFailureLocked("no Metal command buffer for Tomori prep")
        }
        var prepParams = TomoriPrepParams(
            srcWidth: UInt32(width),
            srcHeight: UInt32(height),
            s2dWidth: UInt32(activeSession.layout.s2dWidth),
            s2dHeight: UInt32(activeSession.layout.s2dHeight),
            padLeft: Int32(activeSession.layout.padLeft),
            padTop: Int32(activeSession.layout.padTop),
            inRowStrideHalfs: UInt32(activeSession.inRowStrideHalfs),
            debandIterations: params.debandIterations,
            yScale: params.yScale,
            yOffset: params.yOffset,
            cScale: params.cScale,
            cOffset: params.cOffset,
            kr: params.kr,
            kb: params.kb,
            debandRange: debandRangeSourcePx,
            frameIndex: params.frameIndex,
            chromaOffset: params.chromaOffset,
            debandThreshold: params.debandThreshold
        )
        prepEnc.setComputePipelineState(prepPipeline)
        prepEnc.setBytes(&prepParams, length: MemoryLayout<TomoriPrepParams>.stride, index: 0)
        prepEnc.setBuffer(activeSession.inputMetalBuffer, offset: 0, index: 1)
        prepEnc.setTexture(luma, index: 0)
        prepEnc.setTexture(chroma, index: 1)
        dispatch(prepEnc, pipeline: prepPipeline,
                 width: activeSession.layout.s2dWidth, height: activeSession.layout.s2dHeight)
        prepEnc.endEncoding()
        prepCB.commit()
        prepCB.waitUntilCompleted()
        guard prepCB.status == .completed else {
            return recordFailureLocked("Tomori prep failed: \(prepCB.error?.localizedDescription ?? "unknown")")
        }
        let prepGPU = max(0, prepCB.gpuEndTime - prepCB.gpuStartTime)

        // 2. CoreML ANE inference (zero-copy IOSurface input & outputBackings).
        let predOptions = MLPredictionOptions()
        predOptions.outputBackings = ["y": slot.multiArray]
        let aneStart = DispatchTime.now().uptimeNanoseconds
        do {
            _ = try activeSession.model.prediction(from: activeSession.provider, options: predOptions)
        } catch {
            return recordFailureLocked("Tomori ANE prediction failed: \(error.localizedDescription)")
        }
        let aneSeconds = Double(DispatchTime.now().uptimeNanoseconds - aneStart) / 1_000_000_000

        cacheStamp &+= 1
        slot.surfaceID = surfaceID
        slot.debandSignature = debandSig
        slot.lastUsedStamp = cacheStamp
        consecutiveFailures = 0

        if !described {
            described = true
            EngineLog.emit(String(
                format: "[Upscale] Tomori %@ active: %dx%d (s2d %dx%d, stride %d) -> %dx%d (ANE %.1f ms, prep %.2f ms)",
                variant.rawValue, width, height,
                activeSession.layout.s2dWidth, activeSession.layout.s2dHeight, slot.rowStrideHalfs,
                width * 2, height * 2, aneSeconds * 1000, prepGPU * 1000
            ), category: .engine)
        }
        if case .warmingUp = _status {
            _status = variant == requestedVariant ? .active(variant) : .steppedDown(from: requestedVariant, to: variant)
        }

        return Output(
            deltaBuffer: slot.metalBuffer,
            layout: activeSession.layout,
            outHeight: activeSession.outHeight,
            d2sShift: activeSession.d2sShift,
            outRowStrideHalfs: slot.rowStrideHalfs,
            aneSeconds: aneSeconds,
            gpuSeconds: prepGPU,
            cached: false,
            variant: variant,
            backingOwner: slot.pixelBuffer
        )
    }

    /// Feeds total frame upscale + fused-merge wall time into the rolling 48-frame overrun watchdog.
    func recordFrameDuration(_ totalSeconds: Double, frameInterval: Double?, width: Int, height: Int) {
        lock.withLock {
            recordTimingLocked(totalSeconds, frameInterval: frameInterval, width: width, height: height)
        }
    }

    // MARK: - Session lifecycle & budget watchdog

    private func weightsURL(for variant: VideoUpscaleOptions.Variant) -> URL? {
        if variant == requestedVariant { return weightsURL }
        if let fallbackWeightsURL, TomoriModelBuilder.isBundled(variant, weightsURL: fallbackWeightsURL) {
            return fallbackWeightsURL
        }
        return nil
    }

    private func resolveSessionLocked(for key: ModelKey) -> LoadedSession? {
        if let session, session.key == key { return session }
        guard !failedKeys.contains(key) else { return nil }
        let resolvedWeightsURL = weightsURL(for: key.variant)
        if synchronousBuild {
            do {
                let built = try Self.makeSession(for: key, weightsURL: resolvedWeightsURL, device: device,
                                                 computeUnits: computeUnits, cacheDirectory: cacheDirectory)
                session = built
                return built
            } catch {
                failedKeys.insert(key)
                bypassedReason = "build failed: \(error)"
                _status = .bypassed(bypassedReason!)
                EngineLog.emit("[Upscale] Tomori \(key.variant.rawValue) failed to build: \(error)", category: .engine)
                return nil
            }
        }
        if buildingKey != key {
            buildingKey = key
            buildGeneration &+= 1
            let gen = buildGeneration
            let units = computeUnits
            let cacheDir = cacheDirectory
            let wURL = resolvedWeightsURL
            let dev = device
            buildQueue.async { [weak self] in
                guard let self else { return }
                let t0 = DispatchTime.now().uptimeNanoseconds
                do {
                    let built = try Self.makeSession(for: key, weightsURL: wURL, device: dev,
                                                     computeUnits: units, cacheDirectory: cacheDir)
                    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000
                    self.lock.withLock {
                        guard self.buildGeneration == gen else { return }
                        self.session = built
                        self.buildingKey = nil
                        self._status = key.variant == self.requestedVariant
                            ? .active(key.variant)
                            : .steppedDown(from: self.requestedVariant, to: key.variant)
                    }
                    EngineLog.emit(String(format: "[Upscale] Tomori %@ ready for %dx%d (s2d %dx%d) in %.0f ms",
                                          key.variant.rawValue, key.width, key.height,
                                          built.layout.s2dWidth, built.layout.s2dHeight, ms),
                                   category: .engine)
                } catch {
                    self.lock.withLock {
                        guard self.buildGeneration == gen else { return }
                        self.buildingKey = nil
                        self.failedKeys.insert(key)
                        self.bypassedReason = "build failed: \(error)"
                        self._status = .bypassed(self.bypassedReason!)
                    }
                    EngineLog.emit("[Upscale] Tomori \(key.variant.rawValue) unavailable: \(error)", category: .engine)
                }
            }
        }
        return nil
    }

    private static func makeSession(
        for key: ModelKey, weightsURL: URL?, device: MTLDevice, computeUnits: MLComputeUnits, cacheDirectory: URL?
    ) throws -> LoadedSession {
        let layout = PadLayout.forSource(width: key.width, height: key.height)
        let loaded = try TomoriModelBuilder.loadModel(
            variant: key.variant, weightsURL: weightsURL, width: layout.s2dWidth, height: layout.s2dHeight,
            computeUnits: computeUnits, cacheDirectory: cacheDirectory
        )

        let inPB = try makeHalfPixelBuffer(width: layout.s2dWidth, height: layout.s2dHeight * 12)
        let inArr = MLMultiArray(
            pixelBuffer: inPB,
            shape: [1, 12, NSNumber(value: layout.s2dHeight), NSNumber(value: layout.s2dWidth)]
        )
        let (inBuf, inStride) = try wrapBuffer(inPB, device: device)

        let outW = layout.s2dWidth * loaded.outSpatialScale
        let outH = layout.s2dHeight * loaded.outSpatialScale
        let outC = loaded.outChannels
        var slots: [OutputSlot] = []
        slots.reserveCapacity(2)
        for _ in 0..<2 {
            let outPB = try makeHalfPixelBuffer(width: outW, height: outH * outC)
            let outArr = MLMultiArray(
                pixelBuffer: outPB,
                shape: [1, NSNumber(value: outC), NSNumber(value: outH), NSNumber(value: outW)]
            )
            let (outBuf, outStride) = try wrapBuffer(outPB, device: device)
            slots.append(OutputSlot(pixelBuffer: outPB, multiArray: outArr, metalBuffer: outBuf, rowStrideHalfs: outStride))
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: inArr)])
        let warmOpts = MLPredictionOptions()
        warmOpts.outputBackings = ["y": slots[0].multiArray]
        // Warm up the ANE plan off the playback thread so frame #1 avoids cold page-in latency.
        _ = try? loaded.model.prediction(from: provider, options: warmOpts)

        return LoadedSession(
            key: key,
            layout: layout,
            model: loaded.model,
            outHeight: outH,
            d2sShift: loaded.d2sShift,
            inputBuffer: inPB,
            inputMetalBuffer: inBuf,
            inRowStrideHalfs: inStride,
            provider: provider,
            outputSlots: slots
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
            throw TomoriModelBuilder.BuildError.invalidWeights("CVPixelBufferCreate failed: \(status)")
        }
        return buffer
    }

    private static func wrapBuffer(_ pixelBuffer: CVPixelBuffer, device: MTLDevice) throws -> (MTLBuffer, Int) {
        guard let surface = CVPixelBufferGetIOSurface(pixelBuffer)?.takeUnretainedValue() else {
            throw TomoriModelBuilder.BuildError.invalidWeights("no IOSurface on FP16 buffer")
        }
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let allocSize = IOSurfaceGetAllocSize(surface)
        let baseAddr = IOSurfaceGetBaseAddress(surface)
        guard bpr > 0, bpr % 2 == 0, allocSize > 0,
              let mtlBuf = device.makeBuffer(bytesNoCopy: baseAddr, length: allocSize,
                                             options: .storageModeShared, deallocator: nil) else {
            throw TomoriModelBuilder.BuildError.invalidWeights("MTLBuffer(bytesNoCopy:) over IOSurface failed")
        }
        return (mtlBuf, bpr / 2)
    }

    private func recordFailureLocked(_ reason: String) -> Output? {
        consecutiveFailures += 1
        if consecutiveFailures >= 3 {
            bypassedReason = reason
            _status = .bypassed(reason)
            EngineLog.emit("[Upscale] Tomori bypassed after 3 failures: \(reason)", category: .engine)
        }
        return nil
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

        if let next = activeVariant.stepDownVariant(fallbackWeightsURL: fallbackWeightsURL) {
            let from = activeVariant
            if next.isTomori {
                activeVariant = next
                _status = .steppedDown(from: requestedVariant, to: next)
                described = false
                EngineLog.emit(String(
                    format: "[Upscale] Tomori %@ overran (median %.1f ms > %.1f ms budget for %.1f ms interval at %dx%d), stepping down to %@",
                    from.rawValue, median * 1000, budget * 1000, frameInterval * 1000, width, height, next.rawValue),
                               category: .engine)
                _ = resolveSessionLocked(for: ModelKey(variant: next, width: width, height: height))
            } else {
                // Hand off to ArtCNN Fast (`.c4f16`) in `VideoDitherer` for high-fps streams (e.g. 60fps).
                _fallbackArtCNNVariant = next
                _status = .steppedDown(from: requestedVariant, to: next)
                session = nil
                EngineLog.emit(String(
                    format: "[Upscale] Tomori %@ overran (median %.1f ms > %.1f ms budget for %.1f ms interval at %dx%d), stepping down to ArtCNN %@",
                    from.rawValue, median * 1000, budget * 1000, frameInterval * 1000, width, height, next.rawValue),
                               category: .engine)
            }
        } else {
            let reason = String(format: "over budget (median %.1f ms > %.1f ms)", median * 1000, budget * 1000)
            bypassedReason = reason
            _status = .bypassed(reason)
            session = nil
            EngineLog.emit("[Upscale] Tomori \(activeVariant.rawValue) bypassed: \(reason)", category: .engine)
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

    // MARK: - Metal Prep Shader (Y'CbCr + optional 1080p deband avg -> padded S2D FP16 buffer)

    private struct TomoriPrepParams {
        var srcWidth: UInt32
        var srcHeight: UInt32
        var s2dWidth: UInt32
        var s2dHeight: UInt32
        var padLeft: Int32
        var padTop: Int32
        var inRowStrideHalfs: UInt32
        var debandIterations: UInt32
        var yScale: Float
        var yOffset: Float
        var cScale: Float
        var cOffset: Float
        var kr: Float
        var kb: Float
        var debandRange: Float
        var frameIndex: UInt32
        var chromaOffset: SIMD2<Float>
        var debandThreshold: SIMD2<Float>
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct TomoriPrepParams {
        uint srcWidth;
        uint srcHeight;
        uint s2dWidth;
        uint s2dHeight;
        int padLeft;
        int padTop;
        uint inRowStrideHalfs;
        uint debandIterations;
        float yScale;
        float yOffset;
        float cScale;
        float cOffset;
        float kr;
        float kb;
        float debandRange;
        uint frameIndex;
        float2 chromaOffset;
        float2 debandThreshold;
    };

    static uint3 pcg3d(uint3 v) {
        v = v * 1664525u + 1013904223u;
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        v ^= v >> 16u;
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        return v;
    }

    static float3 prng(thread uint3 &state) {
        state = pcg3d(state);
        return float3(state) * (1.0 / 4294967295.0);
    }

    static float3 sampleSourceYCC(float2 pos, constant TomoriPrepParams &p,
                                  texture2d<float> yTex, texture2d<float> cTex,
                                  float2 srcSize, float2 chromaSize) {
        constexpr sampler linearSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 q = clamp(pos, float2(0.0), srcSize - 0.5);
        float y = yTex.read(uint2(q)).r * p.yScale + p.yOffset;
        float2 uv = q / srcSize + p.chromaOffset / chromaSize;
        float2 c = cTex.sample(linearSampler, uv).rg * p.cScale + p.cOffset;
        return float3(y, c);
    }

    static float3 readRGBPixel(int2 paddedCoord, constant TomoriPrepParams &p,
                               texture2d<float> yTex, texture2d<float> cTex,
                               float2 srcSize, float2 chromaSize) {
        int2 sc = clamp(paddedCoord - int2(p.padLeft, p.padTop),
                        int2(0), int2(int(p.srcWidth) - 1, int(p.srcHeight) - 1));
        float2 centerPos = float2(sc) + 0.5;
        float3 ycc = sampleSourceYCC(centerPos, p, yTex, cTex, srcSize, chromaSize);

        // Run 4-tap deband threshold averaging at source resolution (before ANE) so Tomori doesn't
        // sharpen 8-bit bands into false edges; PRNG grain is added at 4K in the fused merge pass.
        if (p.debandIterations > 0u) {
            uint3 state = uint3(uint2(sc), p.frameIndex);
            float3 threshold = float3(p.debandThreshold.x, p.debandThreshold.y, p.debandThreshold.y);
            for (uint i = 1u; i <= p.debandIterations; i++) {
                float2 d = prng(state).xy * float2(float(i) * p.debandRange, 2.0 * M_PI_F);
                d = d.x * float2(cos(d.y), sin(d.y));
                float3 avg = sampleSourceYCC(centerPos + float2( d.x,  d.y), p, yTex, cTex, srcSize, chromaSize)
                           + sampleSourceYCC(centerPos + float2(-d.x,  d.y), p, yTex, cTex, srcSize, chromaSize)
                           + sampleSourceYCC(centerPos + float2(-d.x, -d.y), p, yTex, cTex, srcSize, chromaSize)
                           + sampleSourceYCC(centerPos + float2( d.x, -d.y), p, yTex, cTex, srcSize, chromaSize);
                avg *= 0.25;
                ycc = select(avg, ycc, abs(ycc - avg) > threshold / float(i));
            }
        }

        float y = ycc.x;
        float2 c = ycc.yz;
        float kg = 1.0 - p.kr - p.kb;
        float r = y + 2.0 * (1.0 - p.kr) * c.y;
        float b = y + 2.0 * (1.0 - p.kb) * c.x;
        float g = (y - p.kr * r - p.kb * b) / kg;
        return saturate(float3(r, g, b));
    }

    // Space-to-Depth 2x directly into CoreML's [1, 12, s2dHeight, s2dWidth] FP16 IOSurface buffer,
    // indexing with exact `inRowStrideHalfs = CVPixelBufferGetBytesPerRow(pb) / 2`.
    kernel void tomori_prep_s2d(
        constant TomoriPrepParams &p [[buffer(0)]],
        device half *inBuf [[buffer(1)]],
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> cTex [[texture(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= p.s2dWidth || gid.y >= p.s2dHeight) { return; }
        float2 srcSize = float2(p.srcWidth, p.srcHeight);
        float2 chromaSize = float2(cTex.get_width(), cTex.get_height());
        uint planeStride = p.s2dHeight * p.inRowStrideHalfs;
        uint baseIdx = gid.y * p.inRowStrideHalfs + gid.x;

        for (uint dy = 0u; dy < 2u; dy++) {
            for (uint dx = 0u; dx < 2u; dx++) {
                int2 pCoord = int2(int(gid.x * 2u + dx), int(gid.y * 2u + dy));
                float3 rgb = readRGBPixel(pCoord, p, yTex, cTex, srcSize, chromaSize);
                uint sub = (dy << 1u) | dx;
                inBuf[sub * planeStride + baseIdx] = half(rgb.r);
                inBuf[(4u + sub) * planeStride + baseIdx] = half(rgb.g);
                inBuf[(8u + sub) * planeStride + baseIdx] = half(rgb.b);
            }
        }
    }
    """
}
