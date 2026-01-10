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

      // Try 8M model first (smaller), fall back to 35M
      let modelLoaded = false

      try {
        const resp8m = await fetch('/models/esm2_t6_8M_UR50D.safetensors')
        if (resp8m.ok) {
          onStatus({ state: 'loading-model', model: 'ESM-2 8M' })
          const bytes = new Uint8Array(await resp8m.arrayBuffer())
          esm.load_model_8m(bytes)
          modelLoaded = true
        }
      } catch {
        console.log('8M model not found, trying 35M...')
      }

      if (!modelLoaded) {
        const resp35m = await fetch('/models/esm2_t12_35M_UR50D.safetensors')
        if (!resp35m.ok) throw new Error('No ESM-2 model found')
        onStatus({ state: 'loading-model', model: 'ESM-2 35M' })
        const bytes = new Uint8Array(await resp35m.arrayBuffer())
        esm.load_model_35m(bytes)
      }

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
