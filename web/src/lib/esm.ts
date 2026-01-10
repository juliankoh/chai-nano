export interface Prediction {
  position: number
  token: string
  probability: number
}

export interface PredictionResult {
  predictions: Prediction[]
}

interface EsmWasmClass {
  free(): void
  load_model(model_bytes: Uint8Array): void
  vocab_size(): number
  embedding_dim(): number
  load_model_8m(model_bytes: Uint8Array): void
  mask_token_id(): number
  load_model_35m(model_bytes: Uint8Array): void
  predict_masked(sequence: string): PredictionResult
  embed(sequence: string): Float32Array
  tokenize(sequence: string): Uint32Array
  is_loaded(): boolean
}

let esmInstance: EsmWasmClass | null = null
let initPromise: Promise<EsmWasmClass> | null = null

export type LoadingStatus =
  | { state: 'idle' }
  | { state: 'loading-wasm' }
  | { state: 'loading-model'; model: string }
  | { state: 'ready' }
  | { state: 'error'; message: string }

const ESM2_8M_URL =
  'https://huggingface.co/facebook/esm2_t6_8M_UR50D/resolve/main/model.safetensors'

async function loadWasmModule(): Promise<{
  default: () => Promise<void>
  EsmWasm: new () => EsmWasmClass
}> {
  return import('../../pkg/esm_wasm.js')
}

export async function initEsmWasm(
  onStatus: (status: LoadingStatus) => void
): Promise<EsmWasmClass> {
  if (esmInstance) return esmInstance
  if (initPromise) return initPromise

  initPromise = (async () => {
    try {
      onStatus({ state: 'loading-wasm' })

      const wasmModule = await loadWasmModule()
      await wasmModule.default()
      const esm = new wasmModule.EsmWasm()

      // Fetch 8M model from HuggingFace
      onStatus({ state: 'loading-model', model: 'ESM-2 8M' })
      const resp = await fetch(ESM2_8M_URL)
      if (!resp.ok) throw new Error('Failed to fetch model from HuggingFace')
      const bytes = new Uint8Array(await resp.arrayBuffer())
      esm.load_model_8m(bytes)

      esmInstance = esm
      onStatus({ state: 'ready' })
      return esm
    } catch (e) {
      const message = e instanceof Error ? e.message : 'Unknown error'
      onStatus({ state: 'error', message })
      throw e
    }
  })()

  return initPromise
}

export function getEsmWasm(): EsmWasmClass | null {
  return esmInstance
}

export function embed(sequence: string): Float32Array {
  if (!esmInstance) throw new Error('esm.wasm not initialized')
  return esmInstance.embed(sequence)
}

export function predictMasked(sequence: string): PredictionResult {
  if (!esmInstance) throw new Error('esm.wasm not initialized')
  return esmInstance.predict_masked(sequence)
}

export function embeddingDim(): number {
  if (!esmInstance) throw new Error('esm.wasm not initialized')
  return esmInstance.embedding_dim()
}
