import CoreMedia
import CoreVideo
import Foundation
import IOSurface
import Metal

/// How `VideoDitherer` (and `LoadOptions.videoDither`) dithers SDR video, after mpv's options of the same names.
public struct VideoDitherOptions: Sendable, Equatable {

    /// The threshold matrix, mpv's `--dither`.
    public enum Algorithm: String, Sendable, CaseIterable {
        /// A blue-noise matrix, mpv's default: no visible structure.
        case fruit
        /// A 16x16 Bayer matrix: a regular cross-hatch, cheaper to build.
        case ordered
        /// No dither, plain rounding to the output depth: for a pass that only debands.
        case none
    }

    /// The bit depth the picture is dithered to, mpv's `--dither-depth`.
    public enum Depth: Sendable, Equatable {
        /// 10 bits. The system does not report a panel's depth, so this is the depth of the frames handed
        /// to it, which is also where mpv's `auto` ends up on Apple platforms.
        case auto
        /// 8 or 10; anything below 10 is 8, anything above is 10.
        case bits(Int)
    }

    public var algorithm: Algorithm
    public var depth: Depth
    /// The fruit matrix is `2^fruitSizeLog2` on a side (mpv's `--dither-size-fruit`), 2 to 8. Default 6.
    public var fruitSizeLog2: Int
    /// Turn and mirror the matrix from frame to frame (mpv's `--temporal-dither`). Can flicker on LCD panels.
    public var temporal: Bool
    /// Frames each orientation is kept for with `temporal` (mpv's `--temporal-dither-period`).
    public var temporalPeriod: Int

    public init(algorithm: Algorithm = .fruit, depth: Depth = .auto, fruitSizeLog2: Int = 6,
                temporal: Bool = false, temporalPeriod: Int = 1) {
        self.algorithm = algorithm
        self.depth = depth
        self.fruitSizeLog2 = fruitSizeLog2
        self.temporal = temporal
        self.temporalPeriod = temporalPeriod
    }

    /// The depth frames are dithered to: 8 or 10.
    public var resolvedBits: Int {
        switch depth {
        case .auto: 10
        case .bits(let bits): bits >= 10 ? 10 : 8
        }
    }
}

/// How `VideoDitherer` (and `LoadOptions.videoDeband`) removes banding that is already in the video, after
/// mpv's `--deband` options of the same names and with their defaults. Each iteration averages four samples
/// at a random distance and angle, and a component that is within the threshold of that average takes it;
/// grain then covers what is left.
public struct VideoDebandOptions: Sendable, Equatable {
    /// Rounds per pixel, each reaching further with a tighter threshold (`--deband-iterations`), 0 to 16.
    /// Default 1. 0 adds grain only.
    public var iterations: Int
    /// How close a sample must be to the average to be replaced by it (`--deband-threshold`), 0 to 4096.
    /// Default 48. Higher removes more banding and more fine detail.
    public var threshold: Double
    /// The first iteration's radius in source pixels (`--deband-range`), 1 to 64. Default 16.
    public var range: Double
    /// Noise added afterwards (`--deband-grain`), 0 to 4096. Default 32. Black and neutral chroma stay clean.
    public var grain: Double

    public init(iterations: Int = 1, threshold: Double = 48, range: Double = 16, grain: Double = 32) {
        self.iterations = iterations
        self.threshold = threshold
        self.range = range
        self.grain = grain
    }
}

/// A picture `VideoDitherer` blends over a frame before it dithers: a subtitle, say. The pass knows
/// nothing about what it shows.
public struct VideoDitherOverlay {
    /// Premultiplied RGBA, on the ditherer's `device`.
    public var texture: MTLTexture
    /// Where the picture goes on the frame, in frame pixels from the top-left corner. It is scaled to fit.
    public var frameRect: CGRect
    /// The part of `texture` the picture covers, from its top-left corner (1, 1 is all of it).
    public var uvScale: SIMD2<Float>

    public init(texture: MTLTexture, frameRect: CGRect, uvScale: SIMD2<Float> = SIMD2(1, 1)) {
        self.texture = texture
        self.frameRect = frameRect
        self.uvScale = uvScale
    }
}

/// mpv's dither as one Metal pass: a decoded SDR frame (bi-planar Y'CbCr, 8 or 10 bit) is converted to
/// R'G'B' at full precision and quantised to 8 or 10 bits through a threshold matrix tiled over the
/// picture, so the rounding becomes fine noise instead of bands. With `deband` the same pass first removes
/// banding the encoder left in the frame, as mpv's `--deband` does, before the conversion.
///
/// The engine runs it on the software path when `LoadOptions.videoDither` or `LoadOptions.videoDeband` is set. A host that takes
/// AVPlayer's frames itself (an `AVPlayerItemVideoOutput`) can run the same pass on them; ask the output
/// for `kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange` so the pass sees the source's full depth.
///
/// Safe to call from any thread; calls are serialised.
public final class VideoDitherer: @unchecked Sendable {

    public let options: VideoDitherOptions
    /// The deband stage in front of the dither; nil is none.
    public let deband: VideoDebandOptions?
    /// The ArtCNN 2x luma upscale stage in front of the dither; nil is none.
    public let upscale: VideoUpscaleOptions?

    /// The depth of the frames `dither(_:)` returns: 8 or 10.
    public var outputBits: Int { options.resolvedBits }

    /// The format of the frames `dither(_:)` returns: `kCVPixelFormatType_ARGB2101010LEPacked` at 10 bits,
    /// `kCVPixelFormatType_32BGRA` at 8.
    public var outputPixelFormat: OSType { Self.pixelFormat(bits: outputBits) }

    static func pixelFormat(bits: Int) -> OSType {
        bits >= 10 ? kCVPixelFormatType_ARGB2101010LEPacked : kCVPixelFormatType_32BGRA
    }

    /// The device the pass runs on; an overlay's texture must be made on it.
    public let device: MTLDevice
    /// GPU time of the last frame's command buffer(s), in seconds (0 before the first).
    public var lastGPUSeconds: Double { lock.lock(); defer { lock.unlock() }; return _lastGPUSeconds }
    private var _lastGPUSeconds = 0.0
    /// ANE inference time of the last frame, in seconds (0 when upscaling did not run or hit cache).
    public var lastANESeconds: Double { lock.lock(); defer { lock.unlock() }; return _lastANESeconds }
    private var _lastANESeconds = 0.0
    /// True when the last frame was upscaled by ArtCNN.
    public var lastUpscaleActive: Bool { lock.lock(); defer { lock.unlock() }; return _lastUpscaleActive }
    private var _lastUpscaleActive = false
    /// Bound when a frame has no overlay: the shader always has one.
    private let noOverlay: MTLTexture
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let tomoriPipeline: MTLRenderPipelineState
    /// Optional ArtCNN ANE 2x luma upscaler (or fallback when Tomori steps down on high-fps streams).
    private(set) var upscaler: ArtCNNUpscaler?
    /// Optional Tomori ANE 2x full-RGB residual upscaler.
    let tomoriUpscaler: TomoriUpscaler?
    private let synchronousUpscaler: Bool
    /// The frame's planes and the output, kept per surface (`SurfaceTextureCache`): CoreVideo's cache
    /// made new ones every frame.
    private let textures: SurfaceTextureCache
    private let lock = NSLock()
    /// The threshold matrix in use. A fruit matrix the process has not built yet is built in the
    /// background; the ordered one stands in until then, so no frame waits for it or goes undithered.
    private var matrix: MTLTexture
    private var matrixSize: Int
    private var matrixIsFruit: Bool
    private var pool: CVPixelBufferPool?
    private var poolSize: (width: Int, height: Int) = (0, 0)
    private var frameIndex = 0
    private var described = false
    private var failureNoted = false

    /// Nil without a Metal device, or when the pass cannot be compiled. `device` nil is the system's
    /// default; a host that hands the pass an overlay gives the device its textures are on.
    public convenience init?(options: VideoDitherOptions = VideoDitherOptions(), deband: VideoDebandOptions? = nil,
                             upscale: VideoUpscaleOptions? = nil, device: MTLDevice? = nil) {
        self.init(options: options, deband: deband, upscale: upscale, device: device,
                  synchronousMatrix: false, synchronousUpscaler: false)
    }

    /// `synchronousMatrix` builds a missing fruit matrix before returning (tests).
    /// `synchronousUpscaler` compiles/loads the ArtCNN CoreML model synchronously on first frame (tests/benchmarks).
    init?(options: VideoDitherOptions, deband: VideoDebandOptions? = nil, upscale: VideoUpscaleOptions? = nil,
          device: MTLDevice? = nil, synchronousMatrix: Bool, synchronousUpscaler: Bool = false) {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
        self.options = options
        self.deband = deband
        self.upscale = upscale
        let bits = options.resolvedBits

        let descriptor = MTLRenderPipelineDescriptor()
        guard let library = try? device.makeLibrary(source: DitherShaderSource.source, options: nil) else { return nil }
        descriptor.vertexFunction = library.makeFunction(name: "dither_vertex")
        descriptor.fragmentFunction = library.makeFunction(name: "dither_fragment")
        descriptor.colorAttachments[0].pixelFormat = bits >= 10 ? .bgr10a2Unorm : .bgra8Unorm
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor) else { return nil }

        let tomoriDesc = MTLRenderPipelineDescriptor()
        tomoriDesc.vertexFunction = library.makeFunction(name: "dither_vertex")
        tomoriDesc.fragmentFunction = library.makeFunction(name: "tomori_dither_fragment")
        tomoriDesc.colorAttachments[0].pixelFormat = bits >= 10 ? .bgr10a2Unorm : .bgra8Unorm
        guard let tomoriPipeline = try? device.makeRenderPipelineState(descriptor: tomoriDesc) else { return nil }

        var fruit: [Float]?
        if options.algorithm == .fruit {
            fruit = synchronousMatrix ? DitherMatrix.cachedFruit(sizeLog2: options.fruitSizeLog2)
                                      : DitherMatrix.builtFruit(sizeLog2: options.fruitSizeLog2)
        }
        // `.none` reads no matrix, but the shader still has one bound.
        let values = options.algorithm == .none ? [0] : fruit ?? DitherMatrix.bayer(size: DitherMatrix.orderedSize)
        guard let first = Self.matrixTexture(values, device: device) else { return nil }
        let clear = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        clear.usage = [.shaderRead]
        guard let noOverlay = device.makeTexture(descriptor: clear) else { return nil }
        var transparent: UInt32 = 0
        noOverlay.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &transparent, bytesPerRow: 4)
        self.noOverlay = noOverlay

        self.device = device
        self.queue = queue
        self.pipeline = pipeline
        self.tomoriPipeline = tomoriPipeline
        self.synchronousUpscaler = synchronousUpscaler
        if let upscale, upscale.variant.isTomori {
            self.tomoriUpscaler = TomoriUpscaler(options: upscale, device: device, queue: queue,
                                                 synchronousBuild: synchronousUpscaler)
            self.upscaler = nil
        } else {
            self.tomoriUpscaler = nil
            self.upscaler = upscale.flatMap {
                ArtCNNUpscaler(options: $0, device: device, queue: queue, synchronousBuild: synchronousUpscaler)
            }
        }
        self.textures = SurfaceTextureCache(device: device)
        self.matrix = first.texture
        self.matrixSize = first.size
        self.matrixIsFruit = fruit != nil

        if options.algorithm == .fruit, fruit == nil {
            let sizeLog2 = options.fruitSizeLog2
            DitherMatrix.buildQueue.async { [weak self] in
                let values = DitherMatrix.cachedFruit(sizeLog2: sizeLog2)
                guard let self, let built = Self.matrixTexture(values, device: device) else { return }
                self.lock.lock()
                self.matrix = built.texture
                self.matrixSize = built.size
                self.matrixIsFruit = true
                self.lock.unlock()
            }
        }
    }

    private static func matrixTexture(_ values: [Float], device: MTLDevice) -> (texture: MTLTexture, size: Int)? {
        let size = Int(Double(values.count).squareRoot().rounded())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: size, height: size, mipmapped: false)
        descriptor.usage = [.shaderRead]
        guard size > 0, size * size == values.count, let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        values.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0,
                            withBytes: raw.baseAddress!, bytesPerRow: size * MemoryLayout<Float>.stride)
        }
        return (texture, size)
    }

    /// Whether ArtCNN upscaling should engage for a source of `(sourceWidth, sourceHeight)` rendered into
    /// `(targetWidth, targetHeight)`.
    public static func shouldUpscale(sourceWidth: Int, sourceHeight: Int, targetWidth: Int, targetHeight: Int) -> Bool {
        ArtCNNUpscaler.shouldUpscale(sourceWidth: sourceWidth, sourceHeight: sourceHeight,
                                     outputWidth: targetWidth, outputHeight: targetHeight)
    }

    /// `buffer` dithered (and optionally upscaled via ArtCNN on ANE) into a new RGB buffer (`outputPixelFormat`),
    /// carrying its colour tags and pixel aspect. Nil when the frame is not one this pass takes (HDR or Dolby
    /// Vision transfer, a format that is not 8 or 10 bit bi-planar Y'CbCr) or the GPU failed: show `buffer` then.
    ///
    /// - Parameters:
    ///   - outputSize: Desired RGB output pixel dimensions; `nil` keeps `buffer`'s dimensions (or 2x when
    ///     `upscale` is set and the source is <= 1080p).
    ///   - debandRangeScale: Multiplies the deband radius: a caller whose frames were scaled up from the source
    ///     passes the factor (frame height over source height) so the radius stays in source pixels. When
    ///     `outputSize` enlarges `buffer`, the pass scales the radius automatically.
    ///   - frameInterval: Live frame interval in seconds for the ArtCNN overrun watchdog; `nil` disables step-down.
    ///   - overlay: Gives a picture to blend over the frame before it is dithered, or nil for none.
    public func dither(_ buffer: CVPixelBuffer,
                       outputSize: (width: Int, height: Int)? = nil,
                       debandRangeScale: Double = 1,
                       frameInterval: Double? = nil,
                       overlay: ((MTLCommandBuffer) -> VideoDitherOverlay?)? = nil) -> CVPixelBuffer? {
        guard let layout = Self.layout(of: CVPixelBufferGetPixelFormatType(buffer)), Self.isSDR(buffer) else { return nil }
        lock.lock(); defer { lock.unlock() }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        guard width > 0, height > 0 else { return failed("empty frame \(width)x\(height)") }

        let targetW: Int
        let targetH: Int
        if let outputSize, outputSize.width > 0, outputSize.height > 0 {
            targetW = max(2, outputSize.width & ~1)
            targetH = max(2, outputSize.height & ~1)
        } else if (upscaler != nil || tomoriUpscaler != nil),
                  width <= ArtCNNUpscaler.maxSourceWidth, height <= ArtCNNUpscaler.maxSourceHeight {
            targetW = width * 2
            targetH = height * 2
        } else {
            targetW = width
            targetH = height
        }

        guard let output = makeOutput(width: targetW, height: targetH),
              let nativeLuma = textures.texture(buffer, plane: 0, format: layout.bits > 8 ? .r16Unorm : .r8Unorm),
              let chroma = textures.texture(buffer, plane: 1, format: layout.bits > 8 ? .rg16Unorm : .rg8Unorm),
              let target = textures.texture(output, format: outputBits >= 10 ? .bgr10a2Unorm : .bgra8Unorm,
                                            usage: [.renderTarget, .shaderRead])
        else { return failed("no buffer or texture for a \(width)x\(height) -> \(targetW)x\(targetH) frame") }

        let effectiveDebandScale = max(debandRangeScale, Double(targetH) / Double(height))
        var params = Self.params(layout: layout, matrix: UpscaleMatrix.of(buffer), bits: outputBits,
                                 matrixSize: options.algorithm == .none ? 0 : matrixSize,
                                 chromaOffset: Self.chromaOffset(of: buffer, luma: (width, height),
                                                                 chroma: (chroma.width, chroma.height)),
                                 phase: Self.phase(frame: frameIndex, options: options),
                                 deband: deband, debandRangeScale: effectiveDebandScale,
                                 frameIndex: UInt32(truncatingIfNeeded: frameIndex),
                                 outputSize: SIMD2(Float(targetW), Float(targetH)))

        var activeLuma = nativeLuma
        var upscaleGPU = 0.0
        var upscaleANE = 0.0
        var upscaleRan = false
        var tomoriOut: TomoriUpscaler.Output?
        var tomoriWallStart: UInt64 = 0

        let wantUpscale = ArtCNNUpscaler.shouldUpscale(sourceWidth: width, sourceHeight: height,
                                                       outputWidth: targetW, outputHeight: targetH)
        let surfaceID = wantUpscale
            ? CVPixelBufferGetIOSurface(buffer).map { IOSurfaceGetID($0.takeUnretainedValue()) }
            : nil

        if wantUpscale, let tomoriUpscaler {
            // If Tomori stepped down to ArtCNN Fast (e.g. 60fps stream), lazily promote the ArtCNN fallback.
            if let fallbackVariant = tomoriUpscaler.fallbackArtCNNVariant {
                if upscaler == nil {
                    upscaler = ArtCNNUpscaler(options: VideoUpscaleOptions(variant: fallbackVariant),
                                              device: device, queue: queue,
                                              synchronousBuild: synchronousUpscaler)
                }
            } else {
                tomoriWallStart = DispatchTime.now().uptimeNanoseconds
                let sourceDebandRange = Float(deband.map { min(max($0.range, 1), 64) } ?? 0)
                if let out = tomoriUpscaler.upscale(
                    luma: nativeLuma, chroma: chroma, surfaceID: surfaceID,
                    width: width, height: height, params: params,
                    debandRangeSourcePx: sourceDebandRange, frameInterval: frameInterval
                ) {
                    tomoriOut = out
                    upscaleGPU = out.gpuSeconds
                    upscaleANE = out.aneSeconds
                    upscaleRan = true
                }
            }
        }

        if wantUpscale, tomoriOut == nil, let upscaler {
            if let upscaled = upscaler.upscale(luma: nativeLuma, surfaceID: surfaceID,
                                               width: width, height: height,
                                               yScale: params.yScale, yOffset: params.yOffset,
                                               frameInterval: frameInterval) {
                activeLuma = upscaled.texture
                // Upscaled luma is already decoded to normalized [0, 1] Y'.
                params.yScale = 1
                params.yOffset = 0
                upscaleGPU = upscaled.gpuSeconds
                upscaleANE = upscaled.aneSeconds
                upscaleRan = true
            }
        }

        guard let commands = queue.makeCommandBuffer() else {
            return failed("no command buffer for a \(targetW)x\(targetH) frame")
        }

        let placed = overlay?(commands).flatMap { $0.frameRect.width > 0 && $0.frameRect.height > 0 ? $0 : nil }
        if let placed {
            params.overlayRect = SIMD4(Float(placed.frameRect.minX), Float(placed.frameRect.minY),
                                       Float(placed.frameRect.maxX), Float(placed.frameRect.maxY))
            params.overlayUVScale = placed.uvScale
            params.overlayEnabled = 1
        }
        frameIndex &+= 1

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return failed("no render encoder") }
        if let tomoriOut {
            var mergeParams = TomoriMergeShaderParams(
                srcSize: SIMD2(Float(width), Float(height)),
                outHeight: UInt32(tomoriOut.outHeight),
                outRowStrideHalfs: UInt32(tomoriOut.outRowStrideHalfs),
                pad4kLeft: UInt32(tomoriOut.layout.padLeft * 2),
                pad4kTop: UInt32(tomoriOut.layout.padTop * 2),
                d2sShift: tomoriOut.d2sShift
            )
            encoder.setRenderPipelineState(tomoriPipeline)
            encoder.setFragmentBytes(&params, length: MemoryLayout<DitherShaderParams>.stride, index: 0)
            encoder.setFragmentBytes(&mergeParams, length: MemoryLayout<TomoriMergeShaderParams>.stride, index: 1)
            encoder.setFragmentBuffer(tomoriOut.deltaBuffer, offset: 0, index: 2)
            encoder.setFragmentTexture(nativeLuma, index: 0)
            encoder.setFragmentTexture(chroma, index: 1)
            encoder.setFragmentTexture(matrix, index: 2)
            encoder.setFragmentTexture(placed?.texture ?? noOverlay, index: 3)
        } else {
            encoder.setRenderPipelineState(pipeline)
            encoder.setFragmentBytes(&params, length: MemoryLayout<DitherShaderParams>.stride, index: 0)
            encoder.setFragmentTexture(activeLuma, index: 0)
            encoder.setFragmentTexture(chroma, index: 1)
            encoder.setFragmentTexture(matrix, index: 2)
            encoder.setFragmentTexture(placed?.texture ?? noOverlay, index: 3)
        }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        commands.commit()
        // Waited for here, so `buffer`, `output`, and `tomoriOut.backingOwner` outlive GPU use.
        commands.waitUntilCompleted()
        if let tomoriOut, !tomoriOut.cached, let tomoriUpscaler {
            let totalWall = Double(DispatchTime.now().uptimeNanoseconds - tomoriWallStart) / 1_000_000_000
            tomoriUpscaler.recordFrameDuration(totalWall, frameInterval: frameInterval, width: width, height: height)
        }
        _ = tomoriOut?.backingOwner
        _lastGPUSeconds = upscaleGPU + max(0, commands.gpuEndTime - commands.gpuStartTime)
        _lastANESeconds = upscaleANE
        _lastUpscaleActive = upscaleRan
        guard commands.status == .completed else {
            return failed("command buffer \(commands.status.rawValue): \(commands.error.map { "\($0)" } ?? "no error")")
        }

        Self.carryAttachments(from: buffer, to: output, scaled: targetW != width || targetH != height)
        if !described {
            described = true
            let matrixName = switch options.algorithm {
            case .none: "no matrix (rounding)"
            case .ordered: "ordered \(matrixSize)x\(matrixSize)"
            case .fruit: matrixIsFruit ? "fruit \(matrixSize)x\(matrixSize)" : "fruit (ordered until its matrix is built)"
            }
            let temporal = options.temporal && options.algorithm != .none ? ", temporal" : ""
            let debanded = deband.map { ", deband (iterations \($0.iterations), threshold \(Self.format($0.threshold)), "
                + "range \(Self.format($0.range)), grain \(Self.format($0.grain)))" } ?? ""
            let upscaledNote = upscale.map { ", upscale (\($0.variant.rawValue))" } ?? ""
            let sizeText = (targetW != width || targetH != height) ? "\(width)x\(height) -> \(targetW)x\(targetH)" : "\(width)x\(height)"
            EngineLog.emit("[Dither] \(matrixName)\(temporal)\(debanded)\(upscaledNote) to \(outputBits) bits, "
                           + "from \(layout.bits)-bit \(sizeText)", category: .engine)
        }
        return output
    }

    private static func format(_ value: Double) -> String {
        value.rounded() == value ? String(Int(value)) : String(value)
    }

    private func failed(_ reason: String) -> CVPixelBuffer? {
        if !failureNoted {
            failureNoted = true
            EngineLog.emit("[Dither] frame passed through: \(reason)", category: .engine)
        }
        return nil
    }

    // MARK: - Frame description

    /// What a bi-planar Y'CbCr format holds.
    struct Layout: Equatable {
        var bits: Int
        var videoRange: Bool
    }

    static func layout(of format: OSType) -> Layout? {
        switch format {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange:
            Layout(bits: 8, videoRange: true)
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
             kCVPixelFormatType_444YpCbCr8BiPlanarFullRange:
            Layout(bits: 8, videoRange: false)
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
             kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange:
            Layout(bits: 10, videoRange: true)
        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange, kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
             kCVPixelFormatType_444YpCbCr10BiPlanarFullRange:
            Layout(bits: 10, videoRange: false)
        default:
            nil
        }
    }

    /// False for PQ and HLG: this pass has no tone mapping, and those frames keep the system's path.
    static func isSDR(_ buffer: CVPixelBuffer) -> Bool {
        guard let transfer = CVBufferCopyAttachment(buffer, kCVImageBufferTransferFunctionKey, nil) as? String else { return true }
        return transfer != kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String
            && transfer != kCVImageBufferTransferFunction_ITU_R_2100_HLG as String
    }

    /// The shader's constants for one frame. A 10-bit plane holds its code in the high bits of 16, so a
    /// sample of 1.0 is code 65535 / 64, not 1023. `matrixSize` 0 is no matrix (plain rounding).
    static func params(layout: Layout, matrix: UpscaleMatrix, bits: Int, matrixSize: Int,
                       chromaOffset: SIMD2<Float>, phase: UInt32, deband: VideoDebandOptions? = nil,
                       debandRangeScale: Double = 1, frameIndex: UInt32 = 0,
                       overlayRect: CGRect? = nil, overlayUVScale: SIMD2<Float> = SIMD2(1, 1),
                       outputSize: SIMD2<Float> = .zero) -> DitherShaderParams {
        let codeScale: Float = layout.bits > 8 ? 65535.0 / 64.0 : 255.0
        let unit: Float = layout.bits > 8 ? 4 : 1
        let maxCode: Float = layout.bits > 8 ? 1023 : 255
        let yScale, yOffset, cScale, cOffset: Float
        if layout.videoRange {
            yScale = codeScale / (219 * unit)
            yOffset = -16 / 219
            cScale = codeScale / (224 * unit)
            cOffset = -128 / 224
        } else {
            yScale = codeScale / maxCode
            yOffset = 0
            cScale = codeScale / maxCode
            cOffset = -128 * unit / maxCode
        }
        // libplacebo takes the threshold and grain as fractions of the plane's code range (code / maxCode);
        // here a unit of Y' is 219 codes (224 for chroma) in video range, so they are scaled to match.
        let lumaUnit: Float = layout.videoRange ? maxCode / (219 * unit) : 1
        let chromaUnit: Float = layout.videoRange ? maxCode / (224 * unit) : 1
        var debandThreshold = SIMD2<Float>.zero, debandGrain = SIMD2<Float>.zero
        var debandIterations: UInt32 = 0, debandRange: Float = 0
        if let deband {
            // mpv's option scales, as vo=gpu-next hands them to libplacebo (which divides by 1000 again).
            let threshold = Float(min(max(deband.threshold, 0), 4096) / 16.384 / 1000)
            let grain = Float(min(max(deband.grain, 0), 4096) / 8.192 / 1000)
            debandThreshold = SIMD2(threshold * lumaUnit, threshold * chromaUnit)
            debandGrain = SIMD2(grain * lumaUnit, grain * chromaUnit)
            debandIterations = UInt32(min(max(deband.iterations, 0), 16))
            debandRange = Float(min(max(deband.range, 1), 64) * max(debandRangeScale, 1))
        }
        return DitherShaderParams(
            yScale: yScale, yOffset: yOffset, cScale: cScale, cOffset: cOffset,
            kr: matrix.kr, kb: matrix.kb,
            steps: Float((1 << (bits >= 10 ? 10 : 8)) - 1),
            biasCentre: matrixSize > 0 ? 0.5 / Float(matrixSize * matrixSize) : 0.5,
            chromaOffset: chromaOffset, debandThreshold: debandThreshold, debandGrain: debandGrain,
            matrixSize: UInt32(matrixSize), phase: phase,
            debandIterations: debandIterations, frameIndex: frameIndex, debandRange: debandRange,
            overlayRect: overlayRect.map { SIMD4(Float($0.minX), Float($0.minY), Float($0.maxX), Float($0.maxY)) } ?? .zero,
            overlayUVScale: overlayUVScale, outputSize: outputSize, overlayEnabled: overlayRect == nil ? 0 : 1)
    }

    /// Where the chroma samples sit, in chroma texels to add to a centred lookup. Untagged is left-sited,
    /// what H.264, HEVC and AV1 4:2:0 use by default. No offset along an axis that is not subsampled.
    static func chromaOffset(of buffer: CVPixelBuffer, luma: (Int, Int), chroma: (Int, Int)) -> SIMD2<Float> {
        let location = CVBufferCopyAttachment(buffer, kCVImageBufferChromaLocationTopFieldKey, nil) as? String
        let horizontal = luma.0 > 0 ? 0.5 * (1 - Float(chroma.0) / Float(luma.0)) : 0
        let vertical = luma.1 > 0 ? 0.5 * (1 - Float(chroma.1) / Float(luma.1)) : 0
        func at(_ key: CFString) -> Bool { location == key as String }
        if at(kCVImageBufferChromaLocation_Center) { return SIMD2(0, 0) }
        if at(kCVImageBufferChromaLocation_TopLeft) { return SIMD2(horizontal, vertical) }
        if at(kCVImageBufferChromaLocation_Top) { return SIMD2(0, vertical) }
        if at(kCVImageBufferChromaLocation_BottomLeft) { return SIMD2(horizontal, -vertical) }
        if at(kCVImageBufferChromaLocation_Bottom) { return SIMD2(0, -vertical) }
        return SIMD2(horizontal, 0)
    }

    /// mpv's temporal dither: eight orientations of the matrix, one per `temporalPeriod` frames.
    static func phase(frame: Int, options: VideoDitherOptions) -> UInt32 {
        guard options.temporal, options.algorithm != .none else { return 0 }
        return UInt32((frame / max(1, options.temporalPeriod)) % 8)
    }

    /// Tags that describe Y'CbCr samples, which the RGB output no longer has.
    static let droppedAttachmentKeys: Set<String> = [
        kCVImageBufferYCbCrMatrixKey as String,
        kCVImageBufferChromaLocationTopFieldKey as String, kCVImageBufferChromaLocationBottomFieldKey as String,
        kCVImageBufferChromaSubsamplingKey as String,
    ]

    /// The output keeps the input's colour primaries and transfer (the values are the same R'G'B'), and its
    /// pixel aspect. When `scaled` is true, clean aperture is dropped because the pixel grid changed size.
    /// An untagged input is BT.709, as it is decoded.
    static func carryAttachments(from source: CVPixelBuffer, to output: CVPixelBuffer, scaled: Bool = false) {
        CVBufferRemoveAllAttachments(output)
        var carried = (CVBufferCopyAttachments(source, .shouldPropagate) as? [String: Any]) ?? [:]
        for key in droppedAttachmentKeys { carried[key] = nil }
        if scaled {
            carried[kCVImageBufferCleanApertureKey as String] = nil
        }
        if carried[kCVImageBufferColorPrimariesKey as String] == nil {
            carried[kCVImageBufferColorPrimariesKey as String] = kCVImageBufferColorPrimaries_ITU_R_709_2
        }
        if carried[kCVImageBufferTransferFunctionKey as String] == nil {
            carried[kCVImageBufferTransferFunctionKey as String] = kCVImageBufferTransferFunction_ITU_R_709_2
        }
        CVBufferSetAttachments(output, carried as CFDictionary, .shouldPropagate)
    }

    // MARK: - Buffers

    private func makeOutput(width: Int, height: Int) -> CVPixelBuffer? {
        if pool == nil || poolSize != (width, height) {
            // Frames of another size: neither the old input surfaces nor the old pool's come back.
            textures.removeAll()
            let attributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: outputPixelFormat,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            var created: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attributes as CFDictionary, &created)
            pool = created
            poolSize = (width, height)
        }
        guard let pool else { return nil }
        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer)
        return buffer
    }
}
