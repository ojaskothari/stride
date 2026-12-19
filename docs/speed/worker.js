// Whisper runs here, off the main thread, so the page stays responsive while it works.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

env.allowLocalModels = false;
const DTYPES = {
  wasm: { encoder_model: "q8", decoder_model_merged: "q8" },
  webgpu: { encoder_model: "fp16", decoder_model_merged: "q4" },  // the fp16 decoder fails to load
};
let asr = null;

// The library defaults to the Asyncify build of the runtime, which makes Safari use several GB and
// kills the tab on an iPhone (onnxruntime issue 33516). Use the lighter builds instead.
function pickRuntime(device, threads) {
  const { wasm, versions } = env.backends.onnx;
  const build = device === "wasm" ? "" : "Suspending" in WebAssembly ? ".jspi" : ".asyncify";
  const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${versions.web}/dist/ort-wasm-simd-threaded${build}`;
  wasm.wasmPaths = { mjs: `${base}.mjs`, wasm: `${base}.wasm` };
  if (threads) wasm.numThreads = threads;
  return build.slice(1) || "plain";
}

async function transcribe(audio) {
  const t0 = performance.now();
  const out = await asr(audio, { max_new_tokens: 40 });
  return { text: out.text.trim(), ms: performance.now() - t0 };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      if (asr) { await asr.dispose(); asr = null; }
      const t0 = performance.now();
      const runtime = pickRuntime(data.device, data.threads);
      const files = {};
      asr = await pipeline("automatic-speech-recognition", `onnx-community/whisper-${data.model}.en`, {
        device: data.device,
        dtype: DTYPES[data.device],
        progress_callback: (p) => {
          if (p.status !== "progress" || !p.total) return;
          files[p.file] = [p.loaded, p.total];
          const [loaded, total] = Object.values(files).reduce((a, f) => [a[0] + f[0], a[1] + f[1]], [0, 0]);
          self.postMessage({ type: "progress", loaded, total });
        },
      });
      const loadMs = performance.now() - t0;
      self.postMessage({ type: "stage", stage: "first run" });
      // The first run pays one-off setup costs; pay them now, not on the first command.
      const warm = await transcribe(new Float32Array(16000));
      const threads = data.device === "wasm" ? env.backends.onnx.wasm?.numThreads ?? null : null;
      self.postMessage({ type: "ready", loadMs, warmMs: warm.ms, threads, runtime });
    } else if (data.type === "run") {
      self.postMessage({ type: "result", id: data.id, ...(await transcribe(data.audio)) });
    }
  } catch (err) {
    self.postMessage({ type: "error", during: data.type, message: String(err?.message ?? err) });
  }
};
