use candle_core::Device;
use esm_wasm_core::{EsmConfig, EsmForMaskedLM, EsmTokenizer};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct MaskPrediction {
    position: usize,
    token: String,
    token_id: u32,
    probability: f32,
}

#[derive(Serialize)]
struct PredictionResult {
    predictions: Vec<MaskPrediction>,
}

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
}

macro_rules! console_log {
    ($($t:tt)*) => (log(&format!($($t)*)))
}

/// esm.wasm - ESM-2 in the browser
#[wasm_bindgen]
pub struct EsmWasm {
    model: Option<EsmForMaskedLM>,
    tokenizer: EsmTokenizer,
    device: Device,
}

#[wasm_bindgen]
impl EsmWasm {
    /// Create a new EsmWasm instance
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        console_log!("esm.wasm initialized");
        Self {
            model: None,
            tokenizer: EsmTokenizer::new(),
            device: Device::Cpu,
        }
    }

    /// Load the ESM-2 model from safetensors bytes
    #[wasm_bindgen]
    pub fn load_model(&mut self, model_bytes: &[u8]) -> Result<(), JsValue> {
        console_log!("Loading ESM-2 model ({} bytes)...", model_bytes.len());

        let model = EsmForMaskedLM::load(model_bytes, &self.device)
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

        let config = EsmConfig::esm2_t12_35m();

        let model = EsmForMaskedLM::load_with_config(model_bytes, config, &self.device)
            .map_err(|e| JsValue::from_str(&format!("Failed to load model: {}", e)))?;

        console_log!(
            "Model loaded successfully! Hidden size: {}",
            model.hidden_size()
        );
        self.model = Some(model);
        Ok(())
    }

    /// Load the ESM-2 8M model
    #[wasm_bindgen]
    pub fn load_model_8m(&mut self, model_bytes: &[u8]) -> Result<(), JsValue> {
        console_log!("Loading ESM-2 8M model ({} bytes)...", model_bytes.len());

        let config = EsmConfig::esm2_t6_8m();

        let model = EsmForMaskedLM::load_with_config(model_bytes, config, &self.device)
            .map_err(|e| JsValue::from_str(&format!("Failed to load model: {}", e)))?;

        console_log!(
            "Model loaded successfully! Hidden size: {}",
            model.hidden_size()
        );
        self.model = Some(model);
        Ok(())
    }

    /// Generate embeddings for an amino acid sequence
    #[wasm_bindgen]
    pub fn embed(&self, sequence: &str) -> Result<Vec<f32>, JsValue> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Model not loaded"))?;

        let tokens = self
            .tokenizer
            .encode(sequence)
            .map_err(|e| JsValue::from_str(&format!("Tokenization error: {}", e)))?;

        let embeddings = model
            .embed(&tokens)
            .map_err(|e| JsValue::from_str(&format!("Inference error: {}", e)))?;

        embeddings
            .flatten_all()
            .map_err(|e| JsValue::from_str(&format!("Flatten error: {}", e)))?
            .to_vec1::<f32>()
            .map_err(|e| JsValue::from_str(&format!("Conversion error: {}", e)))
    }

    /// Predict masked tokens in a sequence
    /// Use '*' to represent mask tokens in the input
    /// Returns: { predictions: [{ position, token, probability }] }
    #[wasm_bindgen]
    pub fn predict_masked(&self, sequence: &str) -> Result<JsValue, JsValue> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Model not loaded"))?;

        // Replace '*' with mask token for encoding
        let mask_char = '*';
        let sequence_upper = sequence.to_uppercase();

        // Tokenize
        let tokens = self
            .tokenizer
            .encode_with_mask(&sequence_upper, mask_char)
            .map_err(|e| JsValue::from_str(&format!("Tokenization error: {}", e)))?;

        let mask_token_id = self.tokenizer.mask_token_id();

        let (predicted_ids, probabilities) = model
            .predict_masked(&tokens, mask_token_id)
            .map_err(|e| JsValue::from_str(&format!("Prediction error: {}", e)))?;

        // Find mask positions in original sequence (0-indexed, excluding CLS)
        let mask_positions: Vec<usize> = sequence_upper
            .chars()
            .enumerate()
            .filter(|(_, c)| *c == mask_char)
            .map(|(i, _)| i)
            .collect();

        // Build result
        let mut predictions = Vec::new();
        for ((pos, &token_id), &prob) in mask_positions
            .iter()
            .zip(predicted_ids.iter())
            .zip(probabilities.iter())
        {
            let token = self.tokenizer.decode(&[token_id]);
            predictions.push(MaskPrediction {
                position: *pos,
                token,
                token_id,
                probability: prob,
            });
        }

        let result = PredictionResult { predictions };
        serde_wasm_bindgen::to_value(&result)
            .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
    }

    /// Get the embedding dimension of the loaded model
    #[wasm_bindgen]
    pub fn embedding_dim(&self) -> Result<usize, JsValue> {
        self.model
            .as_ref()
            .map(|m| m.hidden_size())
            .ok_or_else(|| JsValue::from_str("Model not loaded"))
    }

    /// Tokenize a sequence (for debugging)
    #[wasm_bindgen]
    pub fn tokenize(&self, sequence: &str) -> Result<Vec<u32>, JsValue> {
        self.tokenizer
            .encode(sequence)
            .map_err(|e| JsValue::from_str(&format!("Tokenization error: {}", e)))?
            .flatten_all()
            .map_err(|e| JsValue::from_str(&format!("Flatten error: {}", e)))?
            .to_vec1::<u32>()
            .map_err(|e| JsValue::from_str(&format!("Conversion error: {}", e)))
    }

    /// Get vocab size
    #[wasm_bindgen]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Get mask token ID
    #[wasm_bindgen]
    pub fn mask_token_id(&self) -> u32 {
        self.tokenizer.mask_token_id()
    }

    /// Check if model is loaded
    #[wasm_bindgen]
    pub fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
}

impl Default for EsmWasm {
    fn default() -> Self {
        Self::new()
    }
}
