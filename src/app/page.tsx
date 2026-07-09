"use client";

import { useRef, useState } from "react";
import type { InferenceSession, Tensor } from "onnxruntime-web";

type DetectionMode = "image";
type Ort = typeof import("onnxruntime-web");

type VerificationStatus = "local" | "verified" | "rejected" | "skipped";

type Detection = {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
  classId: number;
  label: string;
  verificationStatus?: VerificationStatus;
  verificationReason?: string;
};

type VlmVerification = {
  is_bread: boolean;
  has_visible_mold: boolean;
  decision: "accept" | "reject" | "uncertain";
  reason: string;
};

type RuntimeMetrics = {
  status: string;
  count: number;
  confidence: string;
  latency: string;
  inputSize: string;
};

const MODEL_SIZE = 640;
const CONFIDENCE_THRESHOLD = 0.4;
const NMS_THRESHOLD = 0.45;
const VERIFY_LOW = 0.35;
const VERIFY_HIGH = 0.85;
const MIN_BOX_AREA_RATIO = 0.002;
const MAX_VLM_CHECKS = 3;
const CROP_PADDING_RATIO = 0.18;
const MAX_CROP_SIZE = 768;
const CLASS_NAMES = ["Bread", "Mold"];

const CLASS_COLORS: Record<
  number,
  { stroke: string; fill: string; label: string; text: string }
> = {
  0: {
    stroke: "#22c55e",
    fill: "rgba(34, 197, 94, 0.16)",
    label: "#22c55e",
    text: "#052e16",
  }, // Bread → hijau
  1: {
    stroke: "#ef4444",
    fill: "rgba(239, 68,  68,  0.16)",
    label: "#ef4444",
    text: "#fff1f2",
  }, // Mold  → merah
};

const features = [
  "Upload gambar roti untuk deteksi jamur",
  "Pratinjau gambar sebelum deteksi",
  "Bounding box, label, dan verifier VLM",
  "Confidence tertinggi hasil deteksi",
];

const initialRuntimeMetrics: RuntimeMetrics = {
  status: "Siap",
  count: 0,
  confidence: "--",
  latency: "-- ms",
  inputSize: `${MODEL_SIZE}x${MODEL_SIZE}`,
};

const getLabel = (classId: number) =>
  CLASS_NAMES[classId] ?? `Class ${classId}`;

const clamp = (value: number, min: number, max: number) =>
  Math.min(Math.max(value, min), max);

const getIou = (a: Detection, b: Detection) => {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(ax2, bx2);
  const y2 = Math.min(ay2, by2);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;

  return union ? intersection / union : 0;
};

const nms = (detections: Detection[]) => {
  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const kept: Detection[] = [];

  while (sorted.length) {
    const current = sorted.shift();
    if (!current) break;
    kept.push(current);

    for (let i = sorted.length - 1; i >= 0; i -= 1) {
      if (getIou(current, sorted[i]) > NMS_THRESHOLD) sorted.splice(i, 1);
    }
  }

  return kept;
};

const parseYoloOutput = (
  data: Float32Array,
  dims: readonly number[],
  sourceWidth: number,
  sourceHeight: number,
) => {
  if (dims.length < 2) return [];

  const first = dims[dims.length - 2];
  const second = dims[dims.length - 1];
  const transposed = first <= 200 && second > first;
  const boxes = transposed ? second : first;
  const attrs = transposed ? first : second;
  const scaleX = sourceWidth / MODEL_SIZE;
  const scaleY = sourceHeight / MODEL_SIZE;
  const detections: Detection[] = [];
  const read = (box: number, attr: number) =>
    transposed ? data[attr * boxes + box] : data[box * attrs + attr];

  for (let box = 0; box < boxes; box += 1) {
    if (attrs === 6 && boxes <= 1000) {
      const score = read(box, 4);
      if (score < CONFIDENCE_THRESHOLD) continue;

      const classId = Math.round(read(box, 5));
      const x1 = read(box, 0) * scaleX;
      const y1 = read(box, 1) * scaleY;
      const x2 = read(box, 2) * scaleX;
      const y2 = read(box, 3) * scaleY;

      detections.push({
        x: clamp(x1, 0, sourceWidth),
        y: clamp(y1, 0, sourceHeight),
        width: clamp(x2 - x1, 0, sourceWidth),
        height: clamp(y2 - y1, 0, sourceHeight),
        score,
        classId,
        label: getLabel(classId),
      });
      continue;
    }

    let score = 0;
    let classId = 0;

    for (let attr = 4; attr < attrs; attr += 1) {
      const confidence = read(box, attr);
      if (confidence > score) {
        score = confidence;
        classId = attr - 4;
      }
    }

    if (score < CONFIDENCE_THRESHOLD) continue;

    const x = read(box, 0);
    const y = read(box, 1);
    const width = read(box, 2);
    const height = read(box, 3);
    const normalized = Math.max(x, y, width, height) <= 1.5;
    const nx = normalized ? x * MODEL_SIZE : x;
    const ny = normalized ? y * MODEL_SIZE : y;
    const nw = normalized ? width * MODEL_SIZE : width;
    const nh = normalized ? height * MODEL_SIZE : height;
    const x1 = (nx - nw / 2) * scaleX;
    const y1 = (ny - nh / 2) * scaleY;

    detections.push({
      x: clamp(x1, 0, sourceWidth),
      y: clamp(y1, 0, sourceHeight),
      width: clamp(nw * scaleX, 0, sourceWidth),
      height: clamp(nh * scaleY, 0, sourceHeight),
      score,
      classId,
      label: getLabel(classId),
    });
  }

  return nms(detections);
};

export default function Home() {
  const [activeMode, setActiveMode] = useState<DetectionMode | null>(null);
  const [mediaSrc, setMediaSrc] = useState<string | null>(null);
  const [fileName, setFileName] = useState("Belum ada file");
  const [isDetecting, setIsDetecting] = useState(false);
  const [hasDetected, setHasDetected] = useState(false);
  const [runtimeMetrics, setRuntimeMetrics] = useState(initialRuntimeMetrics);

  const imageRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const sessionRef = useRef<InferenceSession | null>(null);
  const ortRef = useRef<Ort | null>(null);

  const metrics = [
    {
      label: "Status",
      value: runtimeMetrics.status,
      hint: "Kondisi inference",
    },
    {
      label: "Jumlah deteksi",
      value: String(runtimeMetrics.count),
      hint: "Objek terdeteksi",
    },
    {
      label: "Confidence",
      value: runtimeMetrics.confidence,
      hint: "Skor tertinggi",
    },
    {
      label: "Waktu deteksi",
      value: runtimeMetrics.latency,
      hint: "Latency inference",
    },
    {
      label: "Input model",
      value: runtimeMetrics.inputSize,
      hint: "Ukuran tensor",
    },
  ];

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height);
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      alert("Format file harus gambar.");
      return;
    }

    clearCanvas();
    const fileUrl = URL.createObjectURL(file);
    setMediaSrc(fileUrl);
    setFileName(file.name);
    setHasDetected(false);
    setRuntimeMetrics(initialRuntimeMetrics);
    setActiveMode("image");
  };

  const clearMedia = () => {
    clearCanvas();
    if (mediaSrc) URL.revokeObjectURL(mediaSrc);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setActiveMode(null);
    setMediaSrc(null);
    setFileName("Belum ada file");
    setHasDetected(false);
    setRuntimeMetrics(initialRuntimeMetrics);
  };

  const loadSession = async () => {
    if (sessionRef.current && ortRef.current) {
      return { session: sessionRef.current, ort: ortRef.current };
    }

    setRuntimeMetrics((current) => ({ ...current, status: "Memuat model..." }));
    const ort = await import("onnxruntime-web");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {
      wasm: "/ort-wasm-simd-threaded.wasm",
      mjs: "/ort-wasm-simd-threaded.mjs",
    };

    const session = await ort.InferenceSession.create("/best.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    ortRef.current = ort;
    sessionRef.current = session;

    return { session, ort };
  };

  const getSource = () => {
    if (activeMode === "image" && imageRef.current?.complete) {
      return {
        source: imageRef.current,
        width: imageRef.current.naturalWidth,
        height: imageRef.current.naturalHeight,
      };
    }

    return null;
  };

  const createInputTensor = (ort: Ort, source: CanvasImageSource) => {
    const inputCanvas = document.createElement("canvas");
    inputCanvas.width = MODEL_SIZE;
    inputCanvas.height = MODEL_SIZE;

    const context = inputCanvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("Canvas tidak tersedia.");

    context.drawImage(source, 0, 0, MODEL_SIZE, MODEL_SIZE);
    const pixels = context.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
    const area = MODEL_SIZE * MODEL_SIZE;
    const input = new Float32Array(area * 3);

    for (let i = 0; i < area; i += 1) {
      const pixel = i * 4;
      input[i] = pixels[pixel] / 255;
      input[area + i] = pixels[pixel + 1] / 255;
      input[area * 2 + i] = pixels[pixel + 2] / 255;
    }

    return new ort.Tensor("float32", input, [1, 3, MODEL_SIZE, MODEL_SIZE]);
  };

  const getBoxAreaRatio = (
    detection: Detection,
    sourceWidth: number,
    sourceHeight: number,
  ) => (detection.width * detection.height) / (sourceWidth * sourceHeight);

  const isInside = (inner: Detection, outer: Detection) => {
    const centerX = inner.x + inner.width / 2;
    const centerY = inner.y + inner.height / 2;

    return (
      centerX >= outer.x &&
      centerX <= outer.x + outer.width &&
      centerY >= outer.y &&
      centerY <= outer.y + outer.height
    );
  };

  const needsVlmVerification = (
    detection: Detection,
    detections: Detection[],
    topConfidence: number,
  ) => {
    if (detection.score < VERIFY_HIGH || topConfidence < VERIFY_HIGH)
      return true;

    if (detection.label === "Mold") {
      const bread = detections.find(
        (candidate) =>
          candidate.label === "Bread" &&
          (getIou(detection, candidate) > 0.05 ||
            isInside(detection, candidate)),
      );

      return !bread;
    }

    return false;
  };

  const cropDetectionToDataUrl = (
    source: CanvasImageSource,
    detection: Detection,
    sourceWidth: number,
    sourceHeight: number,
  ) => {
    const padding =
      Math.max(detection.width, detection.height) * CROP_PADDING_RATIO;
    const sx = clamp(detection.x - padding, 0, sourceWidth);
    const sy = clamp(detection.y - padding, 0, sourceHeight);
    const sw = clamp(detection.width + padding * 2, 1, sourceWidth - sx);
    const sh = clamp(detection.height + padding * 2, 1, sourceHeight - sy);
    const scale = Math.min(1, MAX_CROP_SIZE / Math.max(sw, sh));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(sw * scale));
    canvas.height = Math.max(1, Math.round(sh * scale));

    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas crop tidak tersedia.");

    context.drawImage(
      source,
      sx,
      sy,
      sw,
      sh,
      0,
      0,
      canvas.width,
      canvas.height,
    );

    return canvas.toDataURL("image/jpeg", 0.82);
  };

  const verifyDetection = async (
    source: CanvasImageSource,
    detection: Detection,
    sourceWidth: number,
    sourceHeight: number,
  ): Promise<VlmVerification> => {
    const response = await fetch("/api/verify-detection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: cropDetectionToDataUrl(
          source,
          detection,
          sourceWidth,
          sourceHeight,
        ),
        label: detection.label,
        score: detection.score,
      }),
    });

    if (!response.ok) throw new Error("Verifier VLM gagal.");

    return (await response.json()) as VlmVerification;
  };

  const filterAndVerifyDetections = async (
    source: CanvasImageSource,
    detections: Detection[],
    sourceWidth: number,
    sourceHeight: number,
  ) => {
    const validDetections = detections.filter(
      (detection) =>
        detection.score >= VERIFY_LOW &&
        getBoxAreaRatio(detection, sourceWidth, sourceHeight) >=
          MIN_BOX_AREA_RATIO,
    );
    const topConfidence = validDetections[0]?.score ?? 0;
    const pending = validDetections
      .filter((detection) =>
        needsVlmVerification(detection, validDetections, topConfidence),
      )
      .slice(0, MAX_VLM_CHECKS);
    const pendingSet = new Set(pending);
    let verifierFailed = false;
    let rejectedCount = detections.length - validDetections.length;
    const verified: Detection[] = [];

    for (const detection of validDetections) {
      if (!pendingSet.has(detection)) {
        verified.push({ ...detection, verificationStatus: "local" });
        continue;
      }

      try {
        const result = await verifyDetection(
          source,
          detection,
          sourceWidth,
          sourceHeight,
        );

        if (result.decision === "accept") {
          verified.push({
            ...detection,
            verificationStatus: "verified",
            verificationReason: result.reason,
          });
        } else {
          rejectedCount += 1;
        }
      } catch (error) {
        console.error("Verifier VLM gagal:", error);
        verifierFailed = true;
        verified.push({ ...detection, verificationStatus: "skipped" });
      }
    }

    return {
      detections: verified,
      verifierUsed: pending.length > 0,
      verifierFailed,
      rejectedCount,
    };
  };

  // const drawDetections = (
  //   detections: Detection[],
  //   sourceWidth: number,
  //   sourceHeight: number,
  // ) => {
  //   const canvas = canvasRef.current;
  //   const context = canvas?.getContext("2d");
  //   if (!canvas || !context) return;

  //   canvas.width = sourceWidth;
  //   canvas.height = sourceHeight;
  //   context.clearRect(0, 0, sourceWidth, sourceHeight);
  //   context.lineWidth = Math.max(2, sourceWidth / 240);
  //   context.font = `${Math.max(14, sourceWidth / 45)}px Arial`;
  //   context.textBaseline = "top";

  //   for (const detection of detections) {
  //     const text = `${detection.label} ${(detection.score * 100).toFixed(1)}%`;
  //     const textWidth = context.measureText(text).width + 12;
  //     const textHeight = Math.max(24, sourceWidth / 32);
  //     const labelY = Math.max(0, detection.y - textHeight);

  //     context.strokeStyle = "#22c55e";
  //     context.fillStyle = "rgba(34, 197, 94, 0.16)";
  //     context.strokeRect(
  //       detection.x,
  //       detection.y,
  //       detection.width,
  //       detection.height,
  //     );
  //     context.fillRect(
  //       detection.x,
  //       detection.y,
  //       detection.width,
  //       detection.height,
  //     );
  //     context.fillStyle = "#22c55e";
  //     context.fillRect(detection.x, labelY, textWidth, textHeight);
  //     context.fillStyle = "#052e16";
  //     context.fillText(text, detection.x + 6, labelY + 4);
  //   }
  // };

  const drawDetections = (
    detections: Detection[],
    sourceWidth: number,
    sourceHeight: number,
  ) => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;

    canvas.width = sourceWidth;
    canvas.height = sourceHeight;
    context.clearRect(0, 0, sourceWidth, sourceHeight);
    context.lineWidth = Math.max(2, sourceWidth / 240);
    context.font = `${Math.max(14, sourceWidth / 45)}px Arial`;
    context.textBaseline = "top";

    for (const detection of detections) {
      const color = CLASS_COLORS[detection.classId] ?? CLASS_COLORS[0];
      const text = `${detection.label} ${(detection.score * 100).toFixed(1)}%`;
      const textWidth = context.measureText(text).width + 12;
      const textHeight = Math.max(24, sourceWidth / 32);
      const labelY = Math.max(0, detection.y - textHeight);

      context.strokeStyle = color.stroke;
      context.fillStyle = color.fill;
      context.strokeRect(
        detection.x,
        detection.y,
        detection.width,
        detection.height,
      );
      context.fillRect(
        detection.x,
        detection.y,
        detection.width,
        detection.height,
      );
      context.fillStyle = color.label;
      context.fillRect(detection.x, labelY, textWidth, textHeight);
      context.fillStyle = color.text;
      context.fillText(text, detection.x + 6, labelY + 4);
    }
  };

  const runDetection = async () => {
    const source = getSource();
    if (!source || source.width === 0 || source.height === 0) {
      setRuntimeMetrics((current) => ({
        ...current,
        status: "Media belum siap",
      }));
      return false;
    }

    try {
      const { session, ort } = await loadSession();
      const startedAt = performance.now();
      const tensor = createInputTensor(ort, source.source);
      const results = await session.run({ [session.inputNames[0]]: tensor });
      const output = results[session.outputNames[0]] as Tensor;
      const rawDetections = parseYoloOutput(
        output.data as Float32Array,
        output.dims,
        source.width,
        source.height,
      );
      const verification = await filterAndVerifyDetections(
        source.source,
        rawDetections,
        source.width,
        source.height,
      );
      const latency = performance.now() - startedAt;
      const detections = verification.detections;
      const topConfidence = detections[0]?.score ?? 0;
      const status = detections.length
        ? verification.verifierUsed
          ? verification.verifierFailed
            ? "Terdeteksi (verifier dilewati)"
            : "Terverifikasi VLM"
          : "Terdeteksi"
        : verification.rejectedCount
          ? "Ditolak verifier"
          : "Tidak terdeteksi";

      drawDetections(detections, source.width, source.height);
      setRuntimeMetrics({
        status,
        count: detections.length,
        confidence: detections.length
          ? `${(topConfidence * 100).toFixed(1)}%`
          : "--",
        latency: `${latency.toFixed(0)} ms`,
        inputSize: `${MODEL_SIZE}x${MODEL_SIZE}`,
      });
      return true;
    } catch (error) {
      console.error("Deteksi gagal:", error);
      setIsDetecting(false);
      setRuntimeMetrics((current) => ({
        ...current,
        status: "Deteksi gagal. Cek console.",
      }));
      return false;
    }
  };

  const startDetection = async () => {
    if (!activeMode || hasDetected) return;

    setIsDetecting(true);
    await new Promise(requestAnimationFrame);
    const detected = await runDetection();
    setHasDetected(detected);
    setIsDetecting(false);
  };

  return (
    <main className="min-h-screen bg-[#f7fbf4] text-slate-950">
      <nav className="sticky top-0 z-50 border-b border-emerald-100 bg-white/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-4">
          <a href="#hero" className="flex items-center gap-2 font-bold">
            <span className="grid size-9 place-items-center rounded-2xl bg-emerald-600 text-white">
              B
            </span>
            <span>BreadSafe</span>
          </a>

          <div className="hidden items-center gap-6 text-sm font-medium text-slate-600 md:flex">
            <a href="#about" className="hover:text-emerald-700">
              About
            </a>
            <a href="#features" className="hover:text-emerald-700">
              Fitur
            </a>
            <a href="#deteksi" className="hover:text-emerald-700">
              Deteksi
            </a>
          </div>

          <a
            href="#deteksi"
            className="rounded-full bg-emerald-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-emerald-700"
          >
            Coba Deteksi
          </a>
        </div>
      </nav>

      <section id="hero" className="overflow-hidden px-5 py-20 sm:py-28">
        <div className="mx-auto grid max-w-7xl items-center gap-12 lg:grid-cols-[1.1fr_0.9fr]">
          <div>
            <p className="mb-4 inline-flex rounded-full bg-emerald-100 px-4 py-2 text-sm font-semibold text-emerald-800">
              Analisis performa YOLOv11 untuk deteksi jamur roti
            </p>
            <h1 className="max-w-4xl text-5xl font-black tracking-tight text-slate-950 sm:text-6xl">
              BreadSafe bantu deteksi jamur roti dari upload gambar.
            </h1>
            {/* <p className="mt-6 max-w-2xl text-lg leading-8 text-slate-600">
              Website penelitian untuk menampilkan performa YOLOv11 memakai
              metrik akurasi, presisi, recall, mAP, F1-score, FPS, dan waktu
              deteksi.
            </p> */}
            <div className="mt-8 flex flex-col gap-3 sm:flex-row">
              <a
                href="#deteksi"
                className="rounded-full bg-emerald-600 px-6 py-3 text-center font-bold text-white shadow-lg shadow-emerald-200 hover:bg-emerald-700"
              >
                Mulai Deteksi
              </a>
              <a
                href="#about"
                className="rounded-full border border-emerald-200 bg-white px-6 py-3 text-center font-bold text-emerald-800 hover:bg-emerald-50"
              >
                Lihat Penelitian
              </a>
            </div>
          </div>

          <div className="rounded-[2rem] border border-emerald-100 bg-white p-4 shadow-2xl shadow-emerald-100">
            <div className="rounded-[1.5rem] bg-gradient-to-br from-emerald-600 to-lime-500 p-6 text-white">
              <p className="text-sm font-semibold uppercase tracking-[0.25em] text-emerald-50">
                YOLOv11 Model
              </p>
              <div className="mt-16 rounded-3xl bg-white/15 p-5 backdrop-blur">
                <p className="text-sm text-emerald-50">Target deteksi</p>
                <h2 className="mt-2 text-3xl font-black">Jamur pada roti</h2>
                <div className="mt-6 grid grid-cols-2 gap-3 text-sm">
                  <span className="rounded-2xl bg-white/20 p-3">
                    Bounding box
                  </span>
                  <span className="rounded-2xl bg-white/20 p-3">
                    Confidence
                  </span>
                  <span className="rounded-2xl bg-white/20 p-3">
                    Class label
                  </span>
                  <span className="rounded-2xl bg-white/20 p-3">
                    Kecepatan Deteksi
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="about" className="px-5 py-16">
        <div className="mx-auto grid max-w-7xl gap-8 rounded-[2rem] bg-white p-8 shadow-sm md:grid-cols-[0.8fr_1.2fr] md:p-12">
          <div>
            <p className="font-bold text-emerald-700">About</p>
            <h2 className="mt-3 text-3xl font-black text-slate-950">
              Sistem pendukung penelitian performa YOLOv11.
            </h2>
          </div>
          <div>
            <p className="font-bold text-white">About</p>
            <p className="mt-3 text-lg leading-8 text-slate-600">
              BreadSafe dirancang sebagai antarmuka untuk menguji dan
              menampilkan hasil deteksi jamur pada roti. Fokus utama halaman ini
              adalah input media dalam bentuk gambar, dan hasil deteksi.
            </p>
          </div>
        </div>
      </section>

      <section id="features" className="px-5 py-16">
        <div className="mx-auto max-w-7xl">
          <div className="max-w-2xl">
            <p className="font-bold text-emerald-700">Features</p>
            <h2 className="mt-3 text-3xl font-black text-slate-950">
              Fitur utama BreadSafe
            </h2>
          </div>

          <div className="mt-8 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {features.map((feature, index) => (
              <article
                key={feature}
                className="rounded-3xl border border-emerald-100 bg-white p-6 shadow-sm"
              >
                <span className="grid size-11 place-items-center rounded-2xl bg-emerald-100 font-black text-emerald-700">
                  {index + 1}
                </span>
                <p className="mt-5 font-semibold leading-7 text-slate-700">
                  {feature}
                </p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section id="deteksi" className="px-5 py-16">
        <div className="mx-auto max-w-7xl">
          <div className="mb-8 flex flex-col justify-between gap-4 md:flex-row md:items-end">
            <div>
              <p className="font-bold text-emerald-700">Deteksi</p>
              <h2 className="mt-3 text-3xl font-black text-slate-950">
                Upload gambar roti untuk mulai deteksi.
              </h2>
            </div>
            {/* <p className="max-w-xl text-slate-600">
              Model <strong>best.onnx</strong> berjalan di browser dengan ONNX
              Runtime Web. Metrik dataset seperti akurasi, presisi, recall, mAP,
              dan F1-score perlu data uji berlabel.
            </p> */}
          </div>

          <div className="grid gap-6 lg:grid-cols-[1.25fr_0.75fr]">
            <div className="rounded-[2rem] border border-emerald-100 bg-white p-4 shadow-sm">
              <div className="mb-4 flex flex-col gap-3 sm:flex-row">
                <label
                  className={`rounded-full px-5 py-3 text-center font-bold text-white ${
                    hasDetected || isDetecting
                      ? "cursor-not-allowed bg-slate-300"
                      : "cursor-pointer bg-emerald-600 hover:bg-emerald-700"
                  }`}
                >
                  Upload Gambar
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    disabled={hasDetected || isDetecting}
                    onChange={handleFileUpload}
                  />
                </label>
              </div>

              <div className="relative grid aspect-video min-h-[320px] place-items-center overflow-hidden rounded-[1.5rem] border-2 border-dashed border-emerald-200 bg-slate-950">
                {!activeMode && (
                  <div className="px-6 text-center text-slate-300">
                    <p className="text-xl font-bold text-white">
                      Belum ada input
                    </p>
                    <p className="mt-2 text-sm">
                      Upload gambar untuk mulai tampilan deteksi.
                    </p>
                  </div>
                )}

                {activeMode === "image" && mediaSrc && (
                  // User-uploaded blob preview. next/image cannot optimize local object URLs.
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    ref={imageRef}
                    src={mediaSrc}
                    alt="Media roti yang diunggah"
                    className="absolute inset-0 size-full object-contain"
                  />
                )}

                <canvas
                  ref={canvasRef}
                  className="pointer-events-none absolute inset-0 z-10 size-full object-contain"
                />

                {/* {activeMode && (
                  <div className="absolute left-4 top-4 z-20 rounded-2xl bg-black/60 px-4 py-2 text-sm font-semibold text-white backdrop-blur">
                    {fileName}
                  </div>
                )} */}

                {isDetecting && (
                  <div className="absolute inset-0 z-30 grid place-items-center bg-black/45 text-white backdrop-blur-sm">
                    <div className="flex flex-col items-center gap-3 rounded-3xl bg-black/60 px-6 py-5">
                      <span className="size-10 animate-spin rounded-full border-4 border-white/30 border-t-white" />
                      <span className="text-sm font-bold">
                        Mendeteksi gambar...
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-end">
                {/* <p className="text-sm text-slate-500">
                  Output: bounding box, label jamur, confidence, FPS, dan waktu
                  deteksi.
                </p> */}
                {activeMode && (
                  <button
                    onClick={clearMedia}
                    disabled={isDetecting}
                    className="rounded-full border border-emerald-200 bg-white px-6 py-3 font-bold text-emerald-800 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-400"
                  >
                    Clear
                  </button>
                )}

                <button
                  onClick={startDetection}
                  disabled={!activeMode || isDetecting || hasDetected}
                  className="inline-flex items-center justify-center gap-2 rounded-full bg-emerald-600 px-6 py-3 font-bold text-white shadow-lg shadow-emerald-100 hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300"
                  aria-busy={isDetecting}
                >
                  {isDetecting && (
                    <span className="size-5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  )}
                  {isDetecting ? "Sedang Mendeteksi..." : "Mulai Deteksi"}
                </button>
              </div>
            </div>

            <aside className="rounded-[2rem] border border-emerald-100 bg-white p-6 shadow-sm">
              <h3 className="text-xl font-black text-slate-950">
                Hasil Deteksi
              </h3>
              {/* <p className="mt-2 text-sm text-slate-500">
                Nilai runtime dihitung dari media yang sedang diproses.
              </p> */}

              <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                {metrics.map((metric) => (
                  <div
                    key={metric.label}
                    className="rounded-2xl bg-emerald-50 p-4"
                  >
                    <p className="text-sm font-semibold text-emerald-800">
                      {metric.label}
                    </p>
                    <p className="mt-2 text-2xl font-black text-slate-950">
                      {metric.value}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">{metric.hint}</p>
                  </div>
                ))}
              </div>

              {/* <div className="mt-6 rounded-2xl border border-dashed border-emerald-200 p-4">
                <p className="font-bold text-slate-800">Catatan model</p>
                <p className="mt-2 text-sm leading-6 text-slate-600">
                  Threshold confidence: {CONFIDENCE_THRESHOLD}. Jika label model
                  lebih dari satu kelas, tambahkan nama kelas ke konstanta
                  CLASS_NAMES.
                </p>
              </div> */}
            </aside>
          </div>
        </div>
      </section>

      <footer className="mt-16 border-t border-emerald-100 bg-white px-5 py-8">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 text-sm text-slate-500 md:flex-row md:items-center md:justify-between">
          <p className="font-bold text-slate-800">BreadSafe</p>
          <p>Penelitian YOLOv11 untuk deteksi jamur roti.</p>
          <p>© 2026 BreadSafe</p>
        </div>
      </footer>
    </main>
  );
}
