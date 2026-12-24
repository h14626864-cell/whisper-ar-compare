import { pipeline, env, WhisperTextStreamer, TextStreamer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let pipe = null;

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.type !== 'run') return;

  try {
    const t0 = performance.now();
    if (!pipe) {
      pipe = await pipeline('automatic-speech-recognition', msg.model, {
        dtype: 'q8',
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
    const loadMs = performance.now() - t0;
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
      const streamer = new TextStreamer(pipe.tokenizer, {
        callback_function: onText,
        skip_prompt: true,
        skip_special_tokens: true,
      });
      out = await pipe(msg.audio, {
        chunk_length_s: 30,
        stride_length_s: 5,
        streamer,
      });
    }
    const inferMs = performance.now() - t1;
    self.postMessage({ type: 'done', text: out.text || '', loadMs, inferMs });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
