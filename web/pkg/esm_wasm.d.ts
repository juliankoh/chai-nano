/* tslint:disable */
/* eslint-disable */

export class EsmWasm {
  free(): void;
  [Symbol.dispose](): void;
  /**
   * Load the ESM-2 model from safetensors bytes
   */
  load_model(model_bytes: Uint8Array): void;
  /**
   * Get vocab size
   */
  vocab_size(): number;
  /**
   * Get the embedding dimension of the loaded model
   */
  embedding_dim(): number;
  /**
   * Load the ESM-2 8M model
   */
  load_model_8m(model_bytes: Uint8Array): void;
  /**
   * Get mask token ID
   */
  mask_token_id(): number;
  /**
   * Load the ESM-2 35M model
   */
  load_model_35m(model_bytes: Uint8Array): void;
  /**
   * Predict masked tokens in a sequence
   * Use '*' to represent mask tokens in the input
   * Returns: { predictions: [{ position, token, probability }] }
   */
  predict_masked(sequence: string): any;
  /**
   * Create a new EsmWasm instance
   */
  constructor();
  /**
   * Generate embeddings for an amino acid sequence
   */
  embed(sequence: string): Float32Array;
  /**
   * Tokenize a sequence (for debugging)
   */
  tokenize(sequence: string): Uint32Array;
  /**
   * Check if model is loaded
   */
  is_loaded(): boolean;
}

/**
 * Initialize panic hook for better error messages in console
 */
export function init(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
  readonly memory: WebAssembly.Memory;
  readonly __wbg_esmwasm_free: (a: number, b: number) => void;
  readonly esmwasm_embed: (a: number, b: number, c: number) => [number, number, number, number];
  readonly esmwasm_embedding_dim: (a: number) => [number, number, number];
  readonly esmwasm_is_loaded: (a: number) => number;
  readonly esmwasm_load_model: (a: number, b: number, c: number) => [number, number];
  readonly esmwasm_load_model_35m: (a: number, b: number, c: number) => [number, number];
  readonly esmwasm_load_model_8m: (a: number, b: number, c: number) => [number, number];
  readonly esmwasm_mask_token_id: (a: number) => number;
  readonly esmwasm_new: () => number;
  readonly esmwasm_predict_masked: (a: number, b: number, c: number) => [number, number, number];
  readonly esmwasm_tokenize: (a: number, b: number, c: number) => [number, number, number, number];
  readonly esmwasm_vocab_size: (a: number) => number;
  readonly init: () => void;
  readonly __wbindgen_malloc: (a: number, b: number) => number;
  readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
  readonly __wbindgen_free: (a: number, b: number, c: number) => void;
  readonly __wbindgen_externrefs: WebAssembly.Table;
  readonly __externref_table_dealloc: (a: number) => void;
  readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
* Instantiates the given `module`, which can either be bytes or
* a precompiled `WebAssembly.Module`.
*
* @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
*
* @returns {InitOutput}
*/
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
* If `module_or_path` is {RequestInfo} or {URL}, makes a request and
* for everything else, calls `WebAssembly.instantiate` directly.
*
* @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
*
* @returns {Promise<InitOutput>}
*/
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
