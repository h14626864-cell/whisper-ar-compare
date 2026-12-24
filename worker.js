import { pipeline, env, WhisperTextStreamer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let pipe = null;

async function ensurePipe(model, dtype) {
  if (!pipe) {
    pipe = await pipeline('automatic-speech-recognition', model, {
      dtype: dtype || 'q8',
      device: 'wasm',
      progress_callback: (p) => {
        self.postMessage({
          type: 'progress',
          status: p.status,
          file: p.file,
          progress: p.progress,
          loaded: p.loaded,
          total: p.total,
        });
      },
    });
  }
  return pipe;
}

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.type !== 'run' && msg.type !== 'preload') return;

  try {
    const t0 = performance.now();
    await ensurePipe(msg.model, msg.dtype);
    const loadMs = performance.now() - t0;

    if (msg.type === 'preload') {
      self.postMessage({ type: 'ready', loadMs });
      return;
    }

    self.postMessage({ type: 'loaded', loadMs });
    const onText = (text) => self.postMessage({ type: 'partial', text });

    let out;
    const t1 = performance.now();
    if (msg.kind === 'whisper') {
      const streamer = new WhisperTextStreamer(pipe.tokenizer, {
        callback_function: onText,
        skip_prompt: true,
      });
      out = await pipe(msg.audio, {
        language: 'ar',
        task: 'transcribe',
        chunk_length_s: 30,
        stride_length_s: 5,
        streamer,
      });
    } else {
      out = await pipe(msg.audio, {
        chunk_length_s: 30,
        stride_length_s: 5,
      });
    }
    const inferMs = performance.now() - t1;
    self.postMessage({ type: 'done', text: out.text || '', loadMs, inferMs });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
