import AVFoundation
import Combine
import UIKit

protocol CameraManagerDelegate: AnyObject {
    func cameraManager(_ manager: CameraManager, didOutput pixelBuffer: CVPixelBuffer)
}

/// Modos de la camara frontal en iPads con camara ultra gran angular.
enum FrontLensMode {
    case normal // 1x: como la app siempre se ha visto
    case ultraWide // 0.5x: se aleja y se ve mucho mas (como en la app de Camara)
}

class CameraManager: NSObject, ObservableObject {

    weak var delegate: CameraManagerDelegate?

    let session = AVCaptureSession()
    private var currentInput: AVCaptureDeviceInput?
    private let videoOutput  = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "lsm.camera.session", qos: .userInteractive)
    private let outputQueue  = DispatchQueue(label: "lsm.camera.output",  qos: .userInteractive)

    @Published var isRunning    = false
    @Published var isAuthorized = false
    @Published var isFrontCamera = true
    /// Bumps after each session configuration so the preview can reapply mirroring.
    @Published private(set) var configurationToken = 0
    /// La imagen de la camara que se ve en pantalla. El esqueleto la usa para girar igual.
    weak var previewLayer: AVCaptureVideoPreviewLayer? // weak: no la guardamos para siempre
    /// true solo si la camara frontal tiene modo 0.5x (iPads con camara frontal ultra gran angular).
    @Published private(set) var supportsLensModes = false
    /// El modo que se usa ahora. Empieza en normal (1x), como la app siempre se ha visto.
    @Published private(set) var lensMode: FrontLensMode = .normal
    /// Cuantos grados ve la camara frontal en modo normal. Sirve para saber si existe un 0.5x que vea mas.
    private var normalFrontFieldOfView: Float = 0

    override init() {
        super.init()
        checkAuthorization()
    }

    // MARK: - Authorization

    private func checkAuthorization() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            isAuthorized = true
            setupSession(position: .front)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    self?.isAuthorized = granted
                    if granted { self?.setupSession(position: .front) }
                }
            }
        default:
            isAuthorized = false
        }
    }

    // MARK: - Setup

    private func setupSession(position: AVCaptureDevice.Position) {
        let wantsUltraWide = position == .front && lensMode == .ultraWide // 0.5x solo con la camara frontal
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720

            // Remove existing input
            if let existing = self.currentInput {
                self.session.removeInput(existing)
            }

            guard let device = Self.camera(at: position, ultraWide: wantsUltraWide), // Elegimos la camara
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                return
            }

            Self.turnOffCenterStage(on: device) // Apagamos Center Stage ANTES de conectar la camara

            self.session.addInput(input)
            self.currentInput = input
            if wantsUltraWide {
                Self.useWidestFormat(on: device) // 0.5x: usamos el formato que ve mas
            }

            // Output (only add once)
            if self.session.outputs.isEmpty {
                self.videoOutput.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
                ]
                self.videoOutput.alwaysDiscardsLateVideoFrames = true
                self.videoOutput.setSampleBufferDelegate(self, queue: self.outputQueue)
                if self.session.canAddOutput(self.videoOutput) {
                    self.session.addOutput(self.videoOutput)
                }
            }

            // Portrait buffers for Vision. Do not mirror this connection:
            // training landmarks come from unmirrored video files, and a
            // mirrored front-camera buffer swaps hand chirality.
            if let connection = self.videoOutput.connection(with: .video) {
                if connection.isVideoRotationAngleSupported(90) {
                    connection.videoRotationAngle = 90
                }
                if connection.isVideoMirroringSupported {
                    connection.automaticallyAdjustsVideoMirroring = false
                    connection.isVideoMirrored = false
                }
            }

            self.session.commitConfiguration()

            var hasModes = false // Si la camara tiene 0.5x
            if position == .front {
                Self.resetZoom(on: device) // Sin zoom: vemos todo lo que da el formato
                if !wantsUltraWide {
                    self.normalFrontFieldOfView = device.activeFormat.videoFieldOfView // Grados que ve en 1x
                }
                // Hay 0.5x si el formato mas abierto ve al menos 5 grados mas que el normal
                hasModes = Self.widestFieldOfView(at: position) > self.normalFrontFieldOfView + 5
                let size = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription) // Para revisar en la consola
                print("📷 Camara frontal: \(wantsUltraWide ? "0.5x" : "1x") \(size.width)x\(size.height), \(device.activeFormat.videoFieldOfView) grados (1x: \(self.normalFrontFieldOfView), mas abierto: \(Self.widestFieldOfView(at: position)))")
            }
            DispatchQueue.main.async {
                self.supportsLensModes = hasModes // Mostramos u ocultamos el boton
                self.configurationToken += 1
            }
        }
    }

    // MARK: - Camera flip

    func flipCamera() {
        isFrontCamera.toggle()
        let position: AVCaptureDevice.Position = isFrontCamera ? .front : .back
        setupSession(position: position)
    }

    // MARK: - Lens mode (normal 1x / ultra gran angular 0.5x)

    /// Cambia entre normal (1x) y ultra gran angular (0.5x). Solo hace algo si la camara tiene 0.5x.
    func toggleLensMode() {
        guard supportsLensModes, isFrontCamera else { return } // Si esta camara no tiene 0.5x, no hacemos nada
        lensMode = lensMode == .normal ? .ultraWide : .normal // Pasamos al otro modo
        setupSession(position: .front) // Volvemos a configurar la camara con el modo nuevo
    }

    /// La camara a usar. Para 0.5x preferimos la ultra gran angular si el dispositivo la tiene aparte.
    nonisolated private static func camera(at position: AVCaptureDevice.Position, ultraWide: Bool) -> AVCaptureDevice? {
        if ultraWide, let wide = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: position) {
            return wide // Camara ultra gran angular
        }
        return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) // Camara de siempre
    }

    /// El formato 16:9 que ve mas grados (el 0.5x). Usamos 16:9 porque el modelo se entreno con videos 9:16.
    nonisolated private static func widestFormat(on device: AVCaptureDevice) -> AVCaptureDevice.Format? {
        let candidates = device.formats.filter { format in
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription) // Ancho y alto del formato
            let isWideScreen = abs(Double(size.width) / Double(size.height) - 16.0 / 9.0) < 0.02 // Es 16:9
            let isLight = size.width >= 1280 && size.width <= 1920 // Ni muy chico ni muy pesado (de 720p a 1080p)
            let hasThirtyFPS = format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 } // Llega a 30 fps
            return isWideScreen && isLight && hasThirtyFPS
        }
        return candidates.max { a, b in
            if a.videoFieldOfView != b.videoFieldOfView {
                return a.videoFieldOfView < b.videoFieldOfView // Gana el que ve mas grados
            }
            // Si ven igual, gana el mas chico (menos trabajo para el iPad)
            let widthA = CMVideoFormatDescriptionGetDimensions(a.formatDescription).width
            let widthB = CMVideoFormatDescriptionGetDimensions(b.formatDescription).width
            return widthA > widthB
        }
    }

    /// Cuantos grados ve el formato mas abierto de la camara (0 si no hay).
    nonisolated private static func widestFieldOfView(at position: AVCaptureDevice.Position) -> Float {
        guard let device = camera(at: position, ultraWide: true) else { return 0 } // La camara del 0.5x
        return widestFormat(on: device)?.videoFieldOfView ?? 0 // Sus grados
    }

    /// Pone la camara en el formato mas abierto (0.5x).
    nonisolated private static func useWidestFormat(on device: AVCaptureDevice) {
        guard let format = widestFormat(on: device) else { return } // Si no hay, se queda en normal
        guard (try? device.lockForConfiguration()) != nil else { return } // Pedimos permiso para cambiar la camara
        device.activeFormat = format // Cambiamos al formato que ve mas
        device.unlockForConfiguration() // Soltamos el permiso
    }

    /// Apaga Center Stage. Center Stage mueve y acerca la imagen solo, y mientras esta prendido
    /// no deja quitar el zoom (por eso no se veia el gran angular completo).
    nonisolated private static func turnOffCenterStage(on device: AVCaptureDevice) {
        guard device.formats.contains(where: { $0.isCenterStageSupported }) else { return } // Solo si la camara lo tiene
        AVCaptureDevice.centerStageControlMode = .app // La app decide, no el Centro de control
        if AVCaptureDevice.isCenterStageEnabled { // Si estaba prendido...
            AVCaptureDevice.isCenterStageEnabled = false // ...lo apagamos
        }
    }

    /// Quita el zoom para ver todo lo que da el formato.
    nonisolated private static func resetZoom(on device: AVCaptureDevice) {
        guard (try? device.lockForConfiguration()) != nil else { return } // Pedimos permiso para cambiar la camara
        device.videoZoomFactor = max(1.0, device.minAvailableVideoZoomFactor) // 1.0 = sin zoom
        device.unlockForConfiguration() // Soltamos el permiso
    }

    // MARK: - Control

    func start() {
        sessionQueue.async { [weak self] in
            guard let self, !self.session.isRunning else { return }
            self.session.startRunning()
            DispatchQueue.main.async { self.isRunning = true }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
            DispatchQueue.main.async { self.isRunning = false }
        }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        delegate?.cameraManager(self, didOutput: pixelBuffer)
    }
}
