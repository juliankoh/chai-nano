use candle_core::Device;
use nanofold_core::{EsmConfig, EsmModel, EsmTokenizer};
use wasm_bindgen::prelude::*;

/// Initialize panic hook for better error messages in console
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

/// Log to browser console
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    fn error(s: &str);
}

macro_rules! console_log {
    ($($t:tt)*) => (log(&format!($($t)*)))
}

/// NanoFold WASM interface
#[wasm_bindgen]
pub struct NanoFold {
    model: Option<EsmModel>,
    tokenizer: EsmTokenizer,
}

#[wasm_bindgen]
impl NanoFold {
    /// Create a new NanoFold instance
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        console_log!("NanoFold initialized");
        Self {
            model: None,
            tokenizer: EsmTokenizer::new(),
        }
    }

    /// Load the ESM-2 model from safetensors bytes
    #[wasm_bindgen]
    pub fn load_model(&mut self, model_bytes: &[u8]) -> Result<(), JsValue> {
        console_log!("Loading ESM-2 model ({} bytes)...", model_bytes.len());

        let device = Device::Cpu; // WebGPU support will be added later

        let model = EsmModel::load(model_bytes, &device)
            .map_err(|e| JsValue::from_str(&format!("Failed to load model: {}", e)))?;

        console_log!(
            "Model loaded successfully! Hidden size: {}",
            model.hidden_size()
        );
        self.model = Some(model);
        Ok(())
    }

    /// Load the ESM-2 35M model
    #[wasm_bindgen]
    pub fn load_model_35m(&mut self, model_bytes: &[u8]) -> Result<(), JsValue> {
        console_log!("Loading ESM-2 35M model ({} bytes)...", model_bytes.len());

        let device = Device::Cpu;
        let config = EsmConfig::esm2_t12_35m();

        let model = EsmModel::load_with_config(model_bytes, config, &device)
            .map_err(|e| JsValue::from_str(&format!("Failed to load model: {}", e)))?;

        console_log!(
            "Model loaded successfully! Hidden size: {}",
            model.hidden_size()
        );
        self.model = Some(model);
        Ok(())
    }

    /// Generate embeddings for an amino acid sequence
    /// Returns a Float32Array of shape [seq_len + 2, hidden_size]
    #[wasm_bindgen]
    pub fn embed(&self, sequence: &str) -> Result<Vec<f32>, JsValue> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Model not loaded. Call load_model first."))?;

        console_log!("Embedding sequence: {} ({} residues)", sequence, sequence.len());

        // Tokenize the sequence
        let tokens = self
            .tokenizer
            .encode(sequence)
            .map_err(|e| JsValue::from_str(&format!("Tokenization error: {}", e)))?;

        // Run forward pass
        let embeddings = model
            .forward(&tokens)
            .map_err(|e| JsValue::from_str(&format!("Inference error: {}", e)))?;

        // Convert to Vec<f32>
        let embeddings = embeddings
            .flatten_all()
            .map_err(|e| JsValue::from_str(&format!("Flatten error: {}", e)))?
            .to_vec1::<f32>()
            .map_err(|e| JsValue::from_str(&format!("Conversion error: {}", e)))?;

        console_log!("Generated {} embedding values", embeddings.len());

        Ok(embeddings)
    }

    /// Get the embedding dimension (hidden size) of the loaded model
    #[wasm_bindgen]
    pub fn embedding_dim(&self) -> Result<usize, JsValue> {
        self.model
            .as_ref()
            .map(|m| m.hidden_size())
            .ok_or_else(|| JsValue::from_str("Model not loaded"))
    }

    /// Tokenize a sequence and return token IDs (for debugging)
    #[wasm_bindgen]
    pub fn tokenize(&self, sequence: &str) -> Result<Vec<u32>, JsValue> {
        let tokens = self
            .tokenizer
            .encode(sequence)
            .map_err(|e| JsValue::from_str(&format!("Tokenization error: {}", e)))?;

        let token_ids = tokens
            .flatten_all()
            .map_err(|e| JsValue::from_str(&format!("Flatten error: {}", e)))?
            .to_vec1::<u32>()
            .map_err(|e| JsValue::from_str(&format!("Conversion error: {}", e)))?;

        Ok(token_ids)
    }

    /// Get vocab size
    #[wasm_bindgen]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }
}

impl Default for NanoFold {
    fn default() -> Self {
        Self::new()
    }
}
