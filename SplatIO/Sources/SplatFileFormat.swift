import Foundation

public enum SplatFileFormat {
    case ply
    case dotSplat
    case spz
    case gltf

    public init?(for url: URL) {
        switch url.pathExtension.lowercased() {
        case "ply": self = .ply
        case "splat": self = .dotSplat
        case "spz": self = .spz
        case "gltf": self = .gltf
        case "glb": self = .gltf
        default: return nil
        }
    }
}
