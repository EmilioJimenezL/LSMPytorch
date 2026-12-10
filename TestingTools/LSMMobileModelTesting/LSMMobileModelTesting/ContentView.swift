import SwiftUI
import AVFoundation

struct ContentView: View {
    @StateObject private var pipeline   = LandmarkPipeline()
    @StateObject private var camera     = CameraManager()
    @StateObject private var gradingStore = GradingSessionStore()
    @State private var showDebug        = false
    @State private var showSkeleton     = true
    @State private var showOtraSearch   = false
    @State private var showDeleteAlert  = false
    @State private var exportPayload: ExportSharePayload?
    @State private var isPreparingExport = false
    @State private var lastLoggedMessage: String?
    @State private var path: [SessionRoute] = []
    private let bridge = PipelineBridgeHolder()

    var body: some View {
        NavigationStack(path: $path) {
            ModelBrowserView(
                pipeline: pipeline,
                onConfirm: { model in
                    path = [.preparing(bundleName: model.bundleName)]
                },
                onReturnToCamera: { path = [.live] }
            )
            .navigationDestination(for: SessionRoute.self) { route in
                switch route {
                case .preparing(let bundleName):
                    if let model = AVAILABLE_MODELS.first(where: { $0.bundleName == bundleName }) {
                        ModelPreparingView(
                            pipeline: pipeline,
                            camera: camera,
                            model: model,
                            onReady: { path = [.live] },
                            onCancel: { path = [] },
                            onKeepPrevious: { path = [.live] }
                        )
                    } else {
                        ContentUnavailableView(
                            "Modelo no encontrado",
                            systemImage: "questionmark.circle",
                            description: Text(bundleName)
                        )
                    }
                case .live:
                    liveSession
                }
            }
        }
        .onAppear {
            bridge.pipeline = pipeline
            camera.delegate = bridge
        }
        .onDisappear { camera.stop() }
    }

    private func submitGradingSelection(_ sign: String, source: GradingSelectionSource) {
        guard let round = pipeline.pendingGrading else { return }
        gradingStore.log(round: round, selectedSign: sign, source: source)
        pipeline.acknowledgeGradingRound()
        lastLoggedMessage = "Registrado: \(sign)"
    }

    private func beginCSVExport() {
        guard !isPreparingExport, gradingStore.entryCount > 0 else { return }
        isPreparingExport = true

        Task { @MainActor in
            let started = ContinuousClock.now
            await Task.yield()

            gradingStore.refreshCount()
            let url = await gradingStore.prepareExportCopy()

            let minDisplay: Duration = .milliseconds(500)
            let elapsed = started.duration(to: ContinuousClock.now)
            if elapsed < minDisplay {
                try? await Task.sleep(for: minDisplay - elapsed)
            }

            isPreparingExport = false

            guard let url else {
                lastLoggedMessage = "No se pudo preparar el CSV"
                return
            }

            try? await Task.sleep(for: .milliseconds(200))
            exportPayload = ExportSharePayload(url: url)
        }
    }

    private var liveSession: some View {
        ZStack {
            CameraPreview(camera: camera,
                          isFrontCamera: camera.isFrontCamera,
                          configurationToken: camera.configurationToken,
                          showsFullFrame: camera.supportsLensModes && camera.lensMode == .ultraWide) // 0.5x: se ve la imagen completa
                .ignoresSafeArea()

            if showSkeleton {
                SkeletonOverlay(skeleton: pipeline.skeleton,
                                mirrorX: camera.isFrontCamera,
                                previewLayer: camera.previewLayer) // Para girar el esqueleto igual que la camara
                    .ignoresSafeArea()
            }

            VStack(spacing: 0) {
                topBar
                    .padding(.top, 8)
                    .padding(.horizontal, 12)

                Spacer()

                if showDebug {
                    debugPanel
                        .padding(.horizontal, 12)
                        .padding(.bottom, 8)
                }

                predictionsPanel
                    .padding(.horizontal, 12)
                    .padding(.bottom, 32)
            }

            if isPreparingExport {
                ExportPreparingOverlay()
                    .zIndex(11)
            }
        }
        .toolbar(.hidden, for: .navigationBar)
        .navigationBarBackButtonHidden(true)
        .onChange(of: pipeline.pendingGrading?.id) { _, newID in
            if newID != nil { lastLoggedMessage = nil }
        }
        .sheet(isPresented: $showOtraSearch) {
            OtraSignSearchSheet(labels: pipeline.availableClassLabels) { sign in
                submitGradingSelection(sign, source: .otraSearch)
            }
        }
        .sheet(item: $exportPayload) { payload in
            ShareSheet(url: payload.url)
        }
        .alert("Eliminar registros", isPresented: $showDeleteAlert) {
            Button("No", role: .cancel) {}
            Button("Sí, eliminar", role: .destructive) {
                let n = gradingStore.deleteAllEntries()
                lastLoggedMessage = "Se eliminaron \(n) registros"
            }
        } message: {
            Text("Se eliminarán \(gradingStore.entryCount) registro(s) de prueba. Esta acción no se puede deshacer.")
        }
    }

    // MARK: - Top bar

    var topBar: some View {
        HStack(spacing: 10) {
            // Model picker
            Button {
                path = []
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "brain")
                    Text(pipeline.activeModel?.name ?? "Sin modelo")
                        .font(.caption)
                        .lineLimit(1)
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
            }
            .accessibilityLabel("Cambiar modelo")
            .accessibilityValue(pipeline.activeModel?.name ?? "Sin modelo")

            Spacer()

            // Export grading log
            Button {
                beginCSVExport()
            } label: {
                Image(systemName: "square.and.arrow.up")
                    .foregroundStyle(gradingStore.entryCount > 0 && !isPreparingExport ? .white : .white.opacity(0.35))
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .disabled(gradingStore.entryCount == 0 || isPreparingExport)

            // Delete grading log
            Button {
                gradingStore.refreshCount()
                showDeleteAlert = true
            } label: {
                Image(systemName: "trash")
                    .foregroundStyle(gradingStore.entryCount > 0 ? .white : .white.opacity(0.35))
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .disabled(gradingStore.entryCount == 0)

            // Skeleton toggle
            Button {
                withAnimation { showSkeleton.toggle() }
            } label: {
                Image(systemName: showSkeleton ? "figure.stand" : "figure.stand.line.dotted.figure.stand")
                    .foregroundStyle(showSkeleton ? .green : .white.opacity(0.5))
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: Circle())
            }

            // Debug toggle
            Button {
                withAnimation { showDebug.toggle() }
            } label: {
                Image(systemName: "info.circle")
                    .foregroundStyle(showDebug ? .yellow : .white.opacity(0.5))
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: Circle())
            }

            // Flip camera
            Button {
                pipeline.reset()
                camera.flipCamera()
            } label: {
                Image(systemName: "camera.rotate")
                    .foregroundStyle(.white)
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: Circle())
            }

            // Buffer ring
            BufferRing(progress: Double(pipeline.debug.framesInBuffer) / Double(N_FRAMES))
                .frame(width: 36, height: 36)

            // Modo de la camara (normal 1x / ultra gran angular 0.5x). Solo sale en iPads que lo tienen.
            if camera.supportsLensModes {
                lensModeButton // Va al final para quedar arriba a la derecha
            }
        }
    }

    /// Boton para cambiar entre normal (1x) y ultra gran angular (0.5x) en la camara frontal del iPad.
    private var lensModeButton: some View {
        let isUltraWide = camera.lensMode == .ultraWide // true si ahora esta en 0.5x
        return Button {
            pipeline.reset() // Borramos el buffer para no mezclar cuadros de 1x y 0.5x
            camera.toggleLensMode() // Cambia al otro modo
        } label: {
            // Solo flechitas, como la app de Camara: hacia afuera = esta en 1x (toca para abrir a 0.5x),
            // hacia adentro = esta en 0.5x (toca para regresar a 1x)
            Image(systemName: isUltraWide ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                .foregroundStyle(.white)
                .frame(width: 36, height: 36) // Mismo ancho y alto que los otros botones
                .background(.ultraThinMaterial, in: Circle()) // Mismo fondo redondo que los otros botones
        }
        .accessibilityLabel("Modo de camara") // Lo que lee VoiceOver
        .accessibilityValue(isUltraWide ? "Ultra gran angular" : "Normal") // El modo actual
        .accessibilityHint("Cambia entre normal y ultra gran angular") // Que pasa al tocarlo
    }

    // MARK: - Debug panel

    var debugPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Debug")
                    .font(.caption.bold())
                    .foregroundStyle(.yellow)
                Spacer()
            }
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                debugRow("FPS",        String(format: "%.0f", pipeline.debug.fps))
                debugRow("Inferencia", String(format: "%.1f ms", pipeline.debug.inferenceMs))
                if pipeline.debug.cosineMs > 0 {
                    debugRow("Cosine", String(format: "%.1f ms", pipeline.debug.cosineMs))
                }
                if pipeline.debug.dtwMs > 0 {
                    debugRow("DTW", String(format: "%.1f ms", pipeline.debug.dtwMs))
                }
                debugRow("Buffer",     "\(pipeline.debug.framesInBuffer)/\(N_FRAMES)")
                debugRow("Layout",     pipeline.debug.featureLayout)
                debugRow("Segmento",   pipeline.debug.segmentState)
                debugRow("Modelo",     pipeline.debug.modelName)
                debugRow("Clases",     "\(pipeline.debug.nClasses)")
                debugRow("Confianza",  String(format: "%.1f%%", pipeline.debug.topConfidence * 100))
                HStack(spacing: 8) {
                    detectionPill("L", active: pipeline.debug.handLeft,  color: .green)
                    detectionPill("R", active: pipeline.debug.handRight, color: .blue)
                    detectionPill("P", active: pipeline.debug.poseDetected, color: .cyan)
                }
            }
        }
        .padding(10)
        .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 10))
        .font(.system(.caption, design: .monospaced))
        .foregroundStyle(.white)
    }

    func debugRow(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).foregroundStyle(.white.opacity(0.6))
            Text(value).foregroundStyle(.white)
        }
    }

    func detectionPill(_ label: String, active: Bool, color: Color) -> some View {
        Text(label)
            .font(.caption2.bold())
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(active ? color.opacity(0.3) : Color.white.opacity(0.05))
            .foregroundStyle(active ? color : .white.opacity(0.3))
            .clipShape(Capsule())
            .overlay(Capsule().stroke(active ? color : .clear, lineWidth: 1))
    }

    // MARK: - Predictions panel

    var predictionsPanel: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Circle()
                    .fill(pipeline.pendingGrading != nil ? Color.green : Color.orange)
                    .frame(width: 8, height: 8)
                Text(panelStatusText)
                    .font(.subheadline.bold())
                    .foregroundStyle(.white)
                Spacer()
                if gradingStore.entryCount > 0 {
                    Text("\(gradingStore.entryCount)")
                        .font(.caption2.bold().monospacedDigit())
                        .foregroundStyle(.white.opacity(0.7))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.white.opacity(0.12), in: Capsule())
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            Divider().background(.white.opacity(0.15))

            if let error = pipeline.loadError, pipeline.activeModel == nil {
                HStack {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    Text(error).font(.caption).foregroundStyle(.white.opacity(0.8))
                }
                .padding(14)
            } else if pipeline.activeModel == nil {
                Text("Cargando modelo inicial…")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.4))
                    .multilineTextAlignment(.center)
                    .padding(14)
                    .frame(maxWidth: .infinity)
            } else if !pipeline.isBufferRecording {
                VStack(spacing: 14) {
                    Text("La cámara está activa. Cuando estés listo, inicia la captura del buffer para inferencia.")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.55))
                        .multilineTextAlignment(.center)

                    Button {
                        pipeline.commenceBufferRecording()
                    } label: {
                        Label("Comenzar captura", systemImage: "record.circle")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)
                }
                .padding(14)
            } else if let round = pipeline.pendingGrading {
                VStack(spacing: 8) {
                    Text("Selecciona la seña correcta")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.55))
                        .frame(maxWidth: .infinity, alignment: .leading)

                    ForEach(Array(round.predictions.enumerated()), id: \.element.id) { rank, pred in
                        GradingOptionButton(
                            rank: rank + 1,
                            label: pred.label,
                            confidence: pred.confidence,
                            isTop: rank == 0
                        ) {
                            submitGradingSelection(pred.label, source: .topPick)
                        }
                    }

                    Button {
                        showOtraSearch = true
                    } label: {
                        HStack {
                            Image(systemName: "magnifyingglass")
                            Text("Otra")
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.caption)
                                .opacity(0.5)
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .background(Color.white.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
                    }
                    .buttonStyle(.plain)

                    Text(String(format: "Inferencia: %.0f ms · %@", round.inferenceMs, round.modelName))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.white.opacity(0.45))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
            } else {
                VStack(spacing: 6) {
                    Text("Apunta la cámara hacia alguien haciendo una seña")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.4))
                        .multilineTextAlignment(.center)
                    if let msg = lastLoggedMessage {
                        Label(msg, systemImage: "checkmark.circle.fill")
                            .font(.caption2)
                            .foregroundStyle(.green.opacity(0.85))
                    }
                }
                .padding(14)
                .frame(maxWidth: .infinity)
            }

            if pipeline.activeModel != nil, pipeline.isBufferRecording {
                Divider().background(.white.opacity(0.15))
                resetBufferButton
                    .padding(14)
            }
        }
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var resetBufferButton: some View {
        Button {
            pipeline.stopBufferRecording() // Detiene la captura y regresa a "Comenzar captura"
        } label: {
            Label("Reiniciar buffer", systemImage: "arrow.counterclockwise")
                .font(.subheadline.weight(.semibold))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
        }
        .buttonStyle(.borderedProminent)
        .tint(.green)
        .accessibilityLabel("Reiniciar buffer y detener captura") // Lo que lee VoiceOver
    }

    private var panelStatusText: String {
        if pipeline.pendingGrading != nil {
            return "Calificar predicción"
        }
        if !pipeline.isBufferRecording {
            return "Listo para comenzar"
        }
        return pipeline.isDetecting ? "Detectando…" : "Esperando seña…"
    }
}

// MARK: - Skeleton overlay

struct SkeletonOverlay: View {
    let skeleton: SkeletonData
    /// Front-camera preview is mirrored; Vision coords are not. Flip X so the
    /// skeleton sits on the hands the user sees.
    var mirrorX: Bool = false
    /// La imagen de la camara en pantalla. Si existe, el esqueleto gira igual que ella.
    var previewLayer: AVCaptureVideoPreviewLayer? = nil

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height

            Canvas { ctx, size in
                // Vision coords: x=0 left, y=0 bottom, unmirrored (same as training).
                func toScreen(_ p: CGPoint) -> CGPoint {
                    guard p != .zero else { return .zero }
                    if let previewLayer, previewLayer.connection != nil { // Si ya hay camara en pantalla
                        // Pasamos el punto al formato del sensor de la camara (la foto sin girar)
                        let sensorPoint = CGPoint(x: 1.0 - p.y, y: 1.0 - p.x)
                        // La camara nos dice donde queda ese punto en pantalla (ya girado y en espejo)
                        return previewLayer.layerPointConverted(fromCaptureDevicePoint: sensorPoint)
                    }
                    // Si no hay camara todavia, usamos la forma de antes
                    let x = (mirrorX ? (1.0 - p.x) : p.x) * w
                    let y = (1.0 - p.y) * h
                    return CGPoint(x: x, y: y)
                }

                func drawConnections(_ points: [CGPoint],
                                     connections: [(Int, Int)],
                                     color: Color,
                                     lineWidth: CGFloat = 2) {
                    for (a, b) in connections {
                        guard a < points.count, b < points.count else { continue }
                        let pa = toScreen(points[a])
                        let pb = toScreen(points[b])
                        guard pa != .zero, pb != .zero else { continue }
                        var path = Path()
                        path.move(to: pa)
                        path.addLine(to: pb)
                        ctx.stroke(path, with: .color(color), lineWidth: lineWidth)
                    }
                }

                func drawPoints(_ points: [CGPoint],
                                color: Color,
                                radius: CGFloat = 4) {
                    for pt in points {
                        let p = toScreen(pt)
                        guard p != .zero else { continue }
                        let rect = CGRect(x: p.x - radius, y: p.y - radius,
                                          width: radius * 2, height: radius * 2)
                        ctx.fill(Path(ellipseIn: rect), with: .color(color))
                        ctx.stroke(Path(ellipseIn: rect), with: .color(.black.opacity(0.5)),
                                   lineWidth: 1)
                    }
                }

                // Pose
                if !skeleton.pose.isEmpty {
                    drawConnections(skeleton.pose, connections: POSE_CONNECTIONS,
                                    color: .cyan, lineWidth: 2)
                    drawPoints(skeleton.pose, color: .cyan, radius: 4)
                }

                // Left hand
                if !skeleton.leftHand.isEmpty {
                    drawConnections(skeleton.leftHand, connections: HAND_CONNECTIONS,
                                    color: .green, lineWidth: 2)
                    drawPoints(skeleton.leftHand, color: .green, radius: 4)
                }

                // Right hand
                if !skeleton.rightHand.isEmpty {
                    drawConnections(skeleton.rightHand, connections: HAND_CONNECTIONS,
                                    color: Color(red: 0.3, green: 0.7, blue: 1.0), lineWidth: 2)
                    drawPoints(skeleton.rightHand,
                               color: Color(red: 0.3, green: 0.7, blue: 1.0), radius: 4)
                }
            }
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Prediction Row

struct PredictionRow: View {
    let rank:       Int
    let prediction: Prediction
    let isTop:      Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text("\(rank)")
                    .font(.caption2.bold())
                    .foregroundStyle(isTop ? .yellow : .white.opacity(0.4))
                    .frame(width: 14)
                Text(prediction.label)
                    .font(isTop ? .body.bold() : .subheadline)
                    .foregroundStyle(.white)
                    .lineLimit(1)
                Spacer()
                Text(String(format: "%.1f%%", prediction.confidence * 100))
                    .font(.caption.bold())
                    .foregroundStyle(isTop ? .yellow : .white.opacity(0.6))
                    .monospacedDigit()
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3).fill(.white.opacity(0.1)).frame(height: 4)
                    RoundedRectangle(cornerRadius: 3)
                        .fill(isTop ? Color.yellow : .white.opacity(0.4))
                        .frame(width: geo.size.width * CGFloat(prediction.confidence), height: 4)
                        .animation(.easeOut(duration: 0.2), value: prediction.confidence)
                }
            }
            .frame(height: 4)
        }
        .padding(.vertical, 3)
    }
}

// MARK: - Buffer Ring

struct BufferRing: View {
    let progress: Double
    var body: some View {
        ZStack {
            Circle().stroke(.white.opacity(0.2), lineWidth: 3)
            Circle()
                .trim(from: 0, to: min(progress, 1.0))
                .stroke(progress >= 1.0 ? Color.green : Color.orange,
                        style: StrokeStyle(lineWidth: 3, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(.linear(duration: 0.1), value: progress)
            Text("\(Int(progress * 100))%")
                .font(.system(size: 8, weight: .bold))
                .foregroundStyle(.white)
        }
    }
}

// MARK: - Camera Preview

struct CameraPreview: UIViewRepresentable {
    let camera: CameraManager
    let isFrontCamera: Bool
    let configurationToken: Int
    /// true = se ve toda la imagen (con barras negras si hace falta). false = llena la pantalla recortando.
    var showsFullFrame: Bool = false

    /// Como se acomoda la imagen en la pantalla.
    private var gravity: AVLayerVideoGravity {
        showsFullFrame ? .resizeAspect : .resizeAspectFill // resizeAspect no recorta; resizeAspectFill si recorta
    }

    func makeUIView(context: Context) -> UIView {
        let view = PreviewContainerView() // Vista que sabe cuando giras el iPad
        view.backgroundColor = .black
        let layer = AVCaptureVideoPreviewLayer(session: camera.session)
        layer.videoGravity = gravity // Completa o recortada, segun el modo
        layer.frame = UIScreen.main.bounds
        view.layer.addSublayer(layer)
        context.coordinator.previewLayer = layer
        camera.previewLayer = layer // Se lo pasamos a la camara para que el esqueleto lo use
        context.coordinator.applyMirroring(isFrontCamera: isFrontCamera)
        let coordinator = context.coordinator // Lo guardamos para usarlo abajo
        view.onLayout = { [weak view] in // Esto corre cada vez que giras el iPad
            guard let view else { return } // Si la vista ya no existe, no hacemos nada
            coordinator.previewLayer?.frame = view.bounds // La camara ocupa toda la pantalla
            coordinator.applyRotation(in: view) // Giramos la camara
        }
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        let front = isFrontCamera
        context.coordinator.previewLayer?.videoGravity = gravity // Al cambiar de modo, cambia como se acomoda la imagen
        _ = configurationToken
        DispatchQueue.main.async {
            context.coordinator.previewLayer?.frame = uiView.bounds
            context.coordinator.applyMirroring(isFrontCamera: front)
            context.coordinator.applyRotation(in: uiView) // Giramos otra vez al cambiar de camara (frontal/trasera)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    class Coordinator {
        var previewLayer: AVCaptureVideoPreviewLayer?

        func applyMirroring(isFrontCamera: Bool) {
            guard let connection = previewLayer?.connection,
                  connection.isVideoMirroringSupported else { return }
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = isFrontCamera
        }

        /// Gira la imagen de la camara para que se vea derecha.
        func applyRotation(in view: UIView) {
            guard let connection = previewLayer?.connection, // La camara que se ve en pantalla
                  let orientation = view.window?.windowScene?.effectiveGeometry.interfaceOrientation // Como esta el iPad: vertical u horizontal
            else { return } // Si todavia no esta lista, salimos
            let isFront = connection.inputPorts.first?.sourceDevicePosition == .front // true si es la camara frontal
            let angle: CGFloat // Cuantos grados vamos a girar
            switch orientation { // Revisamos como esta el iPad
            case .landscapeRight: angle = isFront ? 180 : 0 // Horizontal hacia un lado (frontal y trasera van al reves)
            case .landscapeLeft: angle = isFront ? 0 : 180 // Horizontal hacia el otro lado (frontal y trasera van al reves)
            case .portraitUpsideDown: angle = 270 // Vertical al reves
            default: angle = 90 // Vertical normal
            }
            if connection.isVideoRotationAngleSupported(angle) { // Revisamos que se pueda girar
                connection.videoRotationAngle = angle // Giramos la camara
            }
        }
    }
}

/// Vista que avisa cuando giras el iPad.
final class PreviewContainerView: UIView {
    var onLayout: (() -> Void)? // Codigo que corre cuando giras el iPad

    override func layoutSubviews() { // iOS llama esto cuando la vista cambia de medida
        super.layoutSubviews() // Dejamos que iOS haga lo suyo
        onLayout?() // Avisamos que el iPad giro
    }
}

// MARK: - Bridge

// Using a class (reference type) to avoid SwiftUI re-creating it on each render
class PipelineBridgeHolder: NSObject, CameraManagerDelegate {
    var pipeline: LandmarkPipeline?

    func cameraManager(_ manager: CameraManager, didOutput pixelBuffer: CVPixelBuffer) {
        guard let pipeline else { return }
        Task { @MainActor in
            pipeline.processFrame(pixelBuffer)
        }
    }
}
