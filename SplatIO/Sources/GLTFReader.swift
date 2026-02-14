import Foundation
import GLTFKit2

/// A reader for Gaussian Splats stored as primitives in GL Transmission Format (.gltf/.glb)
public class GLTFSceneReader: SplatSceneReader {
    public enum Error: Swift.Error {
        case cannotOpenSource(URL)
        case readError(Swift.Error)
        case invalidAsset(String)
    }

    public enum Constants {
        /// Number of points to unpack and yield per batch.
        public static let batchSize = 10_000
    }

    private let source: Source

    private enum Source {
        case url(URL)
        case data(Data)
    }

    public init(_ url: URL) throws {
        guard url.isFileURL else {
            throw Error.cannotOpenSource(url)
        }
        self.source = .url(url)
    }

    public init(_ data: Data) throws {
        self.source = .data(data)
    }

    public func read() throws -> AsyncThrowingStream<[SplatPoint], Swift.Error> {
        let asset: GLTFAsset
        do {
            switch source {
            case .url(let url):
                asset = try GLTFAsset(url: url)
            case .data(let data):
                asset = try GLTFAsset(data: data)
            }
        } catch {
            throw Error.readError(error)
        }

        // Gather nodes whose mesh contains splats
        let splatNodes: [(GLTFNode, GLTFPrimitive)] = asset.nodes.compactMap { node in
            guard let mesh = node.mesh else { return nil }
            guard let prim = mesh.primitives.first(where: { $0.gaussianSplatting != nil }) else { return nil }
            return (node, prim)
        }

        // Stream unpacked points in batches
        return AsyncThrowingStream { continuation in
            for (node, prim) in splatNodes {
                let pointCount = prim.attributes.first?.accessor.count ?? 0
                guard let shDegree = shDegreeForPrimitive(prim) else {
                    continuation.finish(throwing: Error.invalidAsset("Primitive missing SH coefficients")); return
                }
                var offset = 0
                while offset < pointCount {
                    let end = min(offset + Constants.batchSize, pointCount)
                    do {
                        // TODO: Handle world matrix of containing node
                        let batch = try convertSplats(in: prim, range: offset..<end, shDegree: shDegree)
                        continuation.yield(batch)
                    } catch {
                        continuation.finish(throwing: error); return
                    }
                    offset = end
                }
            }
            continuation.finish()
        }
    }

    private func convertSplats(in prim: GLTFPrimitive, range: Range<Int>, shDegree: Int) throws -> [SplatPoint] {
        guard let positionAttr = prim.attribute(forName: "POSITION"),
              let rotationAttr = prim.attribute(forName: "KHR_gaussian_splatting:ROTATION"),
              let scaleAttr = prim.attribute(forName: "KHR_gaussian_splatting:SCALE"),
              let opacityAttr = prim.attribute(forName: "KHR_gaussian_splatting:OPACITY") else
        {
            throw GLTFSceneReader.Error.invalidAsset("Required splat attributes (position, rotation, scale, opacity) not found in glTF primitive")
        }
        var splats: [SplatPoint] = []
        splats.reserveCapacity(range.count)
        let positionReader = GLTFVec3AttributeReader(positionAttr)
        let rotationReader = GLTFVec4AttributeReader(rotationAttr)
        let scaleReader = GLTFVec3AttributeReader(scaleAttr)
        let opacityReader = GLTFScalarAttributeReader(opacityAttr)

        var shReaders = [GLTFVec3AttributeReader]()
        if let sh0Attr = prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0") {
            shReaders.append(GLTFVec3AttributeReader(sh0Attr))
        }
        if shDegree > 0 {
            shReaders.append(contentsOf: (0..<3).compactMap { coeff in
                prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_1_COEF_\(coeff)").map { GLTFVec3AttributeReader($0) }
            })
        }
        if shDegree > 1 {
            shReaders.append(contentsOf: (0..<5).compactMap { coeff in
                prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_2_COEF_\(coeff)").map { GLTFVec3AttributeReader($0) }
            })
        }
        if shDegree > 2 {
            shReaders.append(contentsOf: (0..<7).compactMap { coeff in
                prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_3_COEF_\(coeff)").map { GLTFVec3AttributeReader($0) }
            })
        }

        for i in stride(from: range.lowerBound, to: range.upperBound, by: 1) {
            var sh = [SIMD3<Float>]()
            for reader in shReaders {
                sh.append(reader[i])
            }
            let point = SplatPoint(
                position: positionReader[i],
                color: .sphericalHarmonicFloat(sh),
                opacity: .linearFloat(opacityReader[i]),
                scale: .exponent(scaleReader[i]),
                rotation: simd_quatf(vector: rotationReader[i])
            )
            splats.append(point)
        }

        return splats
    }

    private func shDegreeForPrimitive(_ prim: GLTFPrimitive) -> Int? {
        // Infer maximum SH degree based on which coefficient attributes are present
        let hasDC = prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0") != nil
        let hasSH1 = (0..<3).compactMap { prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_1_COEF_\($0)") }.count == 3
        let hasSH2 = (0..<5).compactMap { prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_2_COEF_\($0)") }.count == 5
        let hasSH3 = (0..<7).compactMap { prim.attribute(forName: "KHR_gaussian_splatting:SH_DEGREE_3_COEF_\($0)") }.count == 7
        if hasDC {
            if hasSH1 {
                if hasSH2 {
                    if hasSH3 {
                        return 3
                    }
                    return 2
                }
                return 1
            }
            return 0
        }
        return nil
    }
}

// A utility class for reading scalar types from a GLTF attribute.
// Supported types: FLOAT, UNSIGNED BYTE (normalized), UNSIGNED SHORT (normalized)
fileprivate class GLTFScalarAttributeReader {
    let accessor: GLTFAccessor
    let bufferView: GLTFBufferView!
    let buffer: GLTFBuffer!
    let count: Int

    init(_ attribute: GLTFAttribute) {
        self.accessor = attribute.accessor
        precondition(accessor.dimension == .scalar)
        self.count = accessor.count
        self.bufferView = accessor.bufferView
        self.buffer = bufferView.buffer
        precondition(buffer.data != nil)
    }

    subscript(_ index: Int) -> Float {
        precondition(index >= 0 && index < count)
        precondition(accessor.componentType == .float || accessor.isNormalized)

        let byteOffset = accessor.offset + bufferView.offset
        let byteStride = bufferView.stride > 0 ? bufferView.stride : packedStride(for: accessor)
        let elementOffset = byteOffset + (index * byteStride)
        return buffer.data!.withUnsafeBytes { (basePtr: UnsafeRawBufferPointer) -> Float in
            let elementPtr = basePtr.baseAddress!.advanced(by: elementOffset)
            switch accessor.componentType {
            case .unsignedByte:
                return Float(elementPtr.load(as: UInt8.self)) / 255.0
            case .unsignedShort:
                return Float(elementPtr.load(as: UInt16.self)) / 65535.0
            case .float:
                return elementPtr.load(as: Float.self)
            @unknown default:
                return 0.0
            }
        }
    }
}

// A utility class for reading three-component vector types from a GLTF attribute.
// Supported types: FLOAT, BYTE (normalized), BYTE (non-normalized), SHORT (normalized), SHORT (non-normalized)
fileprivate class GLTFVec3AttributeReader {
    let accessor: GLTFAccessor
    let bufferView: GLTFBufferView!
    let buffer: GLTFBuffer!
    let count: Int

    init(_ attribute: GLTFAttribute) {
        self.accessor = attribute.accessor
        precondition(accessor.dimension == .vector3)
        self.count = accessor.count
        self.bufferView = accessor.bufferView
        self.buffer = bufferView.buffer
        precondition(buffer.data != nil)
    }

    subscript(_ index: Int) -> SIMD3<Float> {
        precondition(index >= 0 && index < count)

        let byteOffset = accessor.offset + bufferView.offset
        let byteStride = bufferView.stride > 0 ? bufferView.stride : packedStride(for: accessor)
        let elementOffset = byteOffset + (index * byteStride)
        return buffer.data!.withUnsafeBytes { (basePtr: UnsafeRawBufferPointer) -> SIMD3<Float> in
            let elementPtr = basePtr.baseAddress!.advanced(by: elementOffset)
            switch accessor.componentType {
            case .byte:
                let v = elementPtr.bindMemory(to: Int8.self, capacity: 3)
                if accessor.isNormalized {
                    return SIMD3<Float>(Float(v[0]) / 127, Float(v[1]) / 127, Float(v[2]) / 127)
                } else {
                    return SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2]))
                }
            case .short:
                let v = elementPtr.bindMemory(to: Int16.self, capacity: 3)
                if accessor.isNormalized {
                    return SIMD3<Float>(Float(v[0]) / 32767, Float(v[1]) / 32767, Float(v[2]) / 32767)
                } else {
                    return SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2]))
                }
            case .float:
                let v = elementPtr.bindMemory(to: Float.self, capacity: 3)
                return SIMD3<Float>(v[0], v[1], v[2])
            @unknown default:
                return SIMD3<Float>()
            }
        }
    }
}

// A utility class for reading four-component vector types from a GLTF attribute.
// Supported types: FLOAT, BYTE (normalized), SHORT (normalized)
fileprivate class GLTFVec4AttributeReader {
    let accessor: GLTFAccessor
    let bufferView: GLTFBufferView!
    let buffer: GLTFBuffer!
    let count: Int

    init(_ attribute: GLTFAttribute) {
        self.accessor = attribute.accessor
        precondition(accessor.dimension == .vector4)
        self.count = accessor.count
        self.bufferView = accessor.bufferView
        self.buffer = bufferView.buffer
        precondition(buffer.data != nil)
    }

    subscript(_ index: Int) -> SIMD4<Float> {
        precondition(index >= 0 && index < count)

        let byteOffset = accessor.offset + bufferView.offset
        let byteStride = bufferView.stride > 0 ? bufferView.stride : packedStride(for: accessor)
        let elementOffset = byteOffset + (index * byteStride)
        return buffer.data!.withUnsafeBytes { (basePtr: UnsafeRawBufferPointer) -> SIMD4<Float> in
            let elementPtr = basePtr.baseAddress!.advanced(by: elementOffset)
            switch accessor.componentType {
            case .byte:
                let v = elementPtr.bindMemory(to: Int8.self, capacity: 4)
                return SIMD4<Float>(Float(v[0]) / 127, Float(v[1]) / 127, Float(v[2]) / 127, Float(v[3]) / 127)
            case .short:
                let v = elementPtr.bindMemory(to: Int16.self, capacity: 4)
                return SIMD4<Float>(Float(v[0]) / 32767, Float(v[1]) / 32767, Float(v[2]) / 32767, Float(v[3]) / 32767)
            case .float:
                let v = elementPtr.bindMemory(to: Float.self, capacity: 4)
                return SIMD4<Float>(v[0], v[1], v[2], v[3])
            @unknown default:
                return SIMD4<Float>()
            }
        }
    }
}

fileprivate func packedStride(for accessor: GLTFAccessor) -> Int {
    var size = 0
    switch accessor.componentType {
    case .byte: fallthrough
    case .unsignedByte:
        size = 1
    case .short: fallthrough
    case .unsignedShort:
        size = 2
    case .unsignedInt: fallthrough
    case .float:
        size = 4
    default:
        break
    }
    switch accessor.dimension {
    case .scalar:
        break
    case .vector2:
        size *= 2
    case .vector3:
        size *= 3
    case .vector4:
        size *= 4
    default:
        break
    }
    return size
}
