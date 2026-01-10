use crate::error::EsmError;
use candle_core::{DType, Device, IndexOp, Module, Tensor, D};
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, VarBuilder};

type Result<T> = std::result::Result<T, candle_core::Error>;

/// ESM-2 model configuration
#[derive(Debug, Clone)]
pub struct EsmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_dropout_prob: f64,
    pub attention_probs_dropout_prob: f64,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    pub pad_token_id: usize,
    pub mask_token_id: usize,
    pub use_rotary_embeddings: bool,
}

impl EsmConfig {
    /// ESM-2 8M parameter model (t6_8M_UR50D)
    pub fn esm2_t6_8m() -> Self {
        Self {
            vocab_size: 33,
            hidden_size: 320,
            num_hidden_layers: 6,
            num_attention_heads: 20,
            intermediate_size: 1280,
            hidden_dropout_prob: 0.0,
            attention_probs_dropout_prob: 0.0,
            max_position_embeddings: 1026,
            layer_norm_eps: 1e-5,
            pad_token_id: 1,
            mask_token_id: 32,
            use_rotary_embeddings: true,
        }
    }

    /// ESM-2 35M parameter model (t12_35M_UR50D)
    pub fn esm2_t12_35m() -> Self {
        Self {
            vocab_size: 33,
            hidden_size: 480,
            num_hidden_layers: 12,
            num_attention_heads: 20,
            intermediate_size: 1920,
            hidden_dropout_prob: 0.0,
            attention_probs_dropout_prob: 0.0,
            max_position_embeddings: 1026,
            layer_norm_eps: 1e-5,
            pad_token_id: 1,
            mask_token_id: 32,
            use_rotary_embeddings: true,
        }
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Rotary Position Embedding
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    fn new(dim: usize, max_seq_len: usize, device: &Device) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / 10000_f32.powf(i as f32 / dim as f32))
            .collect();

        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device)?;
        let t: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
        let t = Tensor::from_vec(t, (max_seq_len,), device)?;

        let freqs = t.unsqueeze(1)?.matmul(&inv_freq.unsqueeze(0)?)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        Ok(Self { cos, sin })
    }

    fn apply(&self, x: &Tensor, seq_len: usize) -> Result<Tensor> {
        let cos = self.cos.i(..seq_len)?;
        let sin = self.sin.i(..seq_len)?;

        let x_shape = x.dims();
        let half_dim = x_shape[x_shape.len() - 1] / 2;

        let x1 = x.narrow(D::Minus1, 0, half_dim)?;
        let x2 = x.narrow(D::Minus1, half_dim, half_dim)?;

        // Shape: [seq_len, half_dim] -> [1, 1, seq_len, half_dim]
        let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
        let sin = sin.unsqueeze(0)?.unsqueeze(0)?;

        // Broadcast to match x shape [batch, heads, seq_len, half_dim]
        let cos = cos.broadcast_as(x1.shape())?;
        let sin = sin.broadcast_as(x1.shape())?;

        let rotated = Tensor::cat(&[
            &((&x1 * &cos)? - (&x2 * &sin)?)?,
            &((&x1 * &sin)? + (&x2 * &cos)?)?,
        ], D::Minus1)?;

        Ok(rotated)
    }
}

/// Multi-head self-attention
struct EsmSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    rotary_embeddings: Option<RotaryEmbedding>,
    num_attention_heads: usize,
    head_dim: usize,
}

impl EsmSelfAttention {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let num_attention_heads = config.num_attention_heads;
        let head_dim = config.head_dim();

        let query = linear(hidden_size, hidden_size, vb.pp("query"))?;
        let key = linear(hidden_size, hidden_size, vb.pp("key"))?;
        let value = linear(hidden_size, hidden_size, vb.pp("value"))?;

        let rotary_embeddings = if config.use_rotary_embeddings {
            Some(RotaryEmbedding::new(
                head_dim,
                config.max_position_embeddings,
                vb.device(),
            )?)
        } else {
            None
        };

        Ok(Self {
            query,
            key,
            value,
            rotary_embeddings,
            num_attention_heads,
            head_dim,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let (batch_size, seq_len, _) = hidden_states.dims3()?;

        let query = self.query.forward(hidden_states)?;
        let key = self.key.forward(hidden_states)?;
        let value = self.value.forward(hidden_states)?;

        // Reshape for multi-head attention
        let query = query
            .reshape((batch_size, seq_len, self.num_attention_heads, self.head_dim))?
            .transpose(1, 2)?;
        let key = key
            .reshape((batch_size, seq_len, self.num_attention_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value = value
            .reshape((batch_size, seq_len, self.num_attention_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Apply rotary embeddings if enabled
        let (query, key) = if let Some(ref rotary) = self.rotary_embeddings {
            (rotary.apply(&query, seq_len)?, rotary.apply(&key, seq_len)?)
        } else {
            (query, key)
        };

        // Attention scores
        let scale = (self.head_dim as f64).sqrt();
        let attention_scores = query.matmul(&key.transpose(D::Minus2, D::Minus1)?)?;
        let attention_scores = (attention_scores / scale)?;

        // Apply attention mask if provided
        let attention_scores = if let Some(mask) = attention_mask {
            (attention_scores + mask)?
        } else {
            attention_scores
        };

        let attention_probs = candle_nn::ops::softmax(&attention_scores, D::Minus1)?;

        // Apply dropout during training (no-op for inference with prob=0)
        let context = attention_probs.matmul(&value)?;

        // Reshape back
        let context = context
            .transpose(1, 2)?
            .reshape((batch_size, seq_len, self.num_attention_heads * self.head_dim))?;

        Ok(context)
    }
}

/// Self-attention output projection
struct EsmSelfOutput {
    dense: Linear,
}

impl EsmSelfOutput {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let dense = linear(config.hidden_size, config.hidden_size, vb.pp("dense"))?;
        Ok(Self { dense })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        self.dense.forward(hidden_states)
    }
}

/// Full attention layer (pre-LN architecture)
struct EsmAttention {
    self_attention: EsmSelfAttention,
    output: EsmSelfOutput,
    layer_norm: LayerNorm,
}

impl EsmAttention {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let self_attention = EsmSelfAttention::load(vb.pp("self"), config)?;
        let output = EsmSelfOutput::load(vb.pp("output"), config)?;
        let layer_norm = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("LayerNorm"))?;
        Ok(Self {
            self_attention,
            output,
            layer_norm,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        // Pre-LN: LayerNorm -> Attention -> Residual
        let normed = self.layer_norm.forward(hidden_states)?;
        let self_output = self.self_attention.forward(&normed, attention_mask)?;
        let projected = self.output.forward(&self_output)?;
        let output = (hidden_states + projected)?;
        Ok(output)
    }
}

/// Feed-forward intermediate layer
struct EsmIntermediate {
    dense: Linear,
}

impl EsmIntermediate {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let dense = linear(config.hidden_size, config.intermediate_size, vb.pp("dense"))?;
        Ok(Self { dense })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let hidden = self.dense.forward(hidden_states)?;
        // GELU activation
        hidden.gelu_erf()
    }
}

/// Feed-forward output layer
struct EsmOutput {
    dense: Linear,
}

impl EsmOutput {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let dense = linear(config.intermediate_size, config.hidden_size, vb.pp("dense"))?;
        Ok(Self { dense })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        self.dense.forward(hidden_states)
    }
}

/// Single transformer layer (pre-LN architecture)
struct EsmLayer {
    attention: EsmAttention,
    intermediate: EsmIntermediate,
    output: EsmOutput,
    layer_norm: LayerNorm,
}

impl EsmLayer {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let attention = EsmAttention::load(vb.pp("attention"), config)?;
        let intermediate = EsmIntermediate::load(vb.pp("intermediate"), config)?;
        let output = EsmOutput::load(vb.pp("output"), config)?;
        let layer_norm = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("LayerNorm"))?;
        Ok(Self {
            attention,
            intermediate,
            output,
            layer_norm,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        // Attention with residual
        let attention_output = self.attention.forward(hidden_states, attention_mask)?;

        // Pre-LN for FFN: LayerNorm -> FFN -> Residual
        let normed = self.layer_norm.forward(&attention_output)?;
        let intermediate_output = self.intermediate.forward(&normed)?;
        let layer_output = self.output.forward(&intermediate_output)?;
        let output = (attention_output + layer_output)?;
        Ok(output)
    }
}

/// Transformer encoder stack
struct EsmEncoder {
    layers: Vec<EsmLayer>,
    emb_layer_norm_after: LayerNorm,
}

impl EsmEncoder {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(EsmLayer::load(vb.pp(&format!("layer.{}", i)), config)?);
        }
        let emb_layer_norm_after =
            layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("emb_layer_norm_after"))?;
        Ok(Self {
            layers,
            emb_layer_norm_after,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let mut hidden_states = hidden_states.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, attention_mask)?;
        }
        self.emb_layer_norm_after.forward(&hidden_states)
    }
}

/// Token embeddings
struct EsmEmbeddings {
    word_embeddings: Embedding,
}

impl EsmEmbeddings {
    fn load(vb: VarBuilder, config: &EsmConfig) -> Result<Self> {
        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("word_embeddings"),
        )?;
        Ok(Self { word_embeddings })
    }

    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.word_embeddings.forward(input_ids)
    }
}

/// ESM-2 Model
pub struct EsmModel {
    embeddings: EsmEmbeddings,
    encoder: EsmEncoder,
    config: EsmConfig,
    device: Device,
}

impl EsmModel {
    /// Load ESM-2 model from safetensors bytes
    pub fn load(data: &[u8], device: &Device) -> std::result::Result<Self, EsmError> {
        Self::load_with_config(data, EsmConfig::esm2_t6_8m(), device)
    }

    /// Load ESM-2 model with specific config
    pub fn load_with_config(
        data: &[u8],
        config: EsmConfig,
        device: &Device,
    ) -> std::result::Result<Self, EsmError> {
        let vb = VarBuilder::from_slice_safetensors(data, DType::F32, device)?;

        let embeddings = EsmEmbeddings::load(vb.pp("esm.embeddings"), &config)?;
        let encoder = EsmEncoder::load(vb.pp("esm.encoder"), &config)?;

        Ok(Self {
            embeddings,
            encoder,
            config,
            device: device.clone(),
        })
    }

    /// Forward pass: token IDs -> embeddings
    pub fn forward(&self, input_ids: &Tensor) -> std::result::Result<Tensor, EsmError> {
        let hidden_states = self.embeddings.forward(input_ids)?;
        let output = self.encoder.forward(&hidden_states, None)?;
        Ok(output)
    }

    /// Get the hidden size of the model
    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    /// Get the device the model is on
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Get model config
    pub fn config(&self) -> &EsmConfig {
        &self.config
    }
}

/// LM Head for masked language modeling
struct EsmLMHead {
    dense: Linear,
    layer_norm: LayerNorm,
    decoder: Tensor,
    bias: Tensor,
}

impl EsmLMHead {
    /// Load LM head with tied embeddings (HuggingFace format uses word embeddings as decoder)
    fn load(vb: VarBuilder, word_embeddings: &Tensor, config: &EsmConfig) -> Result<Self> {
        let dense = linear(config.hidden_size, config.hidden_size, vb.pp("dense"))?;
        let layer_norm = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("layer_norm"))?;
        // HuggingFace ESM uses tied weights - decoder is the word embeddings
        let decoder = word_embeddings.clone();
        let bias = vb.get(config.vocab_size, "bias")?;
        Ok(Self {
            dense,
            layer_norm,
            decoder,
            bias,
        })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let hidden = self.dense.forward(hidden_states)?;
        let hidden = hidden.gelu_erf()?;
        let hidden = self.layer_norm.forward(&hidden)?;
        // Project to vocab: [batch, seq, hidden] @ [hidden, vocab] -> [batch, seq, vocab]
        // decoder shape: [vocab, hidden], transposed: [hidden, vocab]
        let decoder_t = self.decoder.t()?;
        let (batch, seq_len, _hidden) = hidden.dims3()?;
        // Reshape to [batch * seq, hidden] for matmul
        let hidden_flat = hidden.reshape((batch * seq_len, ()))?;
        let logits_flat = hidden_flat.matmul(&decoder_t)?;
        // Reshape back to [batch, seq, vocab]
        let logits = logits_flat.reshape((batch, seq_len, ()))?;
        let logits = logits.broadcast_add(&self.bias)?;
        Ok(logits)
    }

    /// Forward with debug output (for testing)
    #[allow(dead_code)]
    fn forward_debug(&self, hidden_states: &Tensor, pos: usize) -> Result<Tensor> {
        println!("LM Head Debug at position {}:", pos);
        let hidden_at_pos: Vec<f32> = hidden_states.i((0, pos, ..10))?.to_vec1()?;
        println!("  Input hidden (first 10): {:?}", hidden_at_pos);

        let after_dense = self.dense.forward(hidden_states)?;
        let dense_at_pos: Vec<f32> = after_dense.i((0, pos, ..10))?.to_vec1()?;
        println!("  After dense (first 10): {:?}", dense_at_pos);

        let after_gelu = after_dense.gelu_erf()?;
        let gelu_at_pos: Vec<f32> = after_gelu.i((0, pos, ..10))?.to_vec1()?;
        println!("  After GELU (first 10): {:?}", gelu_at_pos);

        let after_ln = self.layer_norm.forward(&after_gelu)?;
        let ln_at_pos: Vec<f32> = after_ln.i((0, pos, ..10))?.to_vec1()?;
        println!("  After LayerNorm (first 10): {:?}", ln_at_pos);

        let decoder_t = self.decoder.t()?;
        let (batch, seq_len, _hidden) = after_ln.dims3()?;
        let hidden_flat = after_ln.reshape((batch * seq_len, ()))?;
        let logits_flat = hidden_flat.matmul(&decoder_t)?;
        let logits = logits_flat.reshape((batch, seq_len, ()))?;
        let logits = logits.broadcast_add(&self.bias)?;

        let logits_at_pos: Vec<f32> = logits.i((0, pos, ..10))?.to_vec1()?;
        println!("  Logits (first 10): {:?}", logits_at_pos);

        Ok(logits)
    }
}

/// ESM-2 with LM head for masked token prediction
pub struct EsmForMaskedLM {
    esm: EsmModel,
    lm_head: EsmLMHead,
}

impl EsmForMaskedLM {
    /// Load ESM-2 with LM head from safetensors bytes
    pub fn load(data: &[u8], device: &Device) -> std::result::Result<Self, EsmError> {
        Self::load_with_config(data, EsmConfig::esm2_t6_8m(), device)
    }

    /// Load with specific config
    pub fn load_with_config(
        data: &[u8],
        config: EsmConfig,
        device: &Device,
    ) -> std::result::Result<Self, EsmError> {
        let vb = VarBuilder::from_slice_safetensors(data, DType::F32, device)?;

        let embeddings = EsmEmbeddings::load(vb.pp("esm.embeddings"), &config)?;
        let encoder = EsmEncoder::load(vb.pp("esm.encoder"), &config)?;
        // Pass word embeddings for tied weights (HuggingFace format)
        let word_embeddings = vb.get(
            (config.vocab_size, config.hidden_size),
            "esm.embeddings.word_embeddings.weight",
        )?;
        let lm_head = EsmLMHead::load(vb.pp("lm_head"), &word_embeddings, &config)?;

        let esm = EsmModel {
            embeddings,
            encoder,
            config: config.clone(),
            device: device.clone(),
        };

        Ok(Self { esm, lm_head })
    }

    /// Get embeddings (same as EsmModel)
    pub fn embed(&self, input_ids: &Tensor) -> std::result::Result<Tensor, EsmError> {
        self.esm.forward(input_ids)
    }

    /// Get logits over vocabulary for each position
    pub fn forward(&self, input_ids: &Tensor) -> std::result::Result<Tensor, EsmError> {
        let hidden_states = self.esm.forward(input_ids)?;
        let logits = self.lm_head.forward(&hidden_states)?;
        Ok(logits)
    }

    /// Predict masked tokens - returns (predicted_token_ids, probabilities)
    pub fn predict_masked(
        &self,
        input_ids: &Tensor,
        mask_token_id: u32,
    ) -> std::result::Result<(Vec<u32>, Vec<f32>), EsmError> {
        let logits = self.forward(input_ids)?;

        // Find mask positions
        let input_vec: Vec<u32> = input_ids.flatten_all()?.to_vec1()?;
        let mask_positions: Vec<usize> = input_vec
            .iter()
            .enumerate()
            .filter(|(_, &id)| id == mask_token_id)
            .map(|(i, _)| i)
            .collect();

        let mut predicted_ids = Vec::new();
        let mut probabilities = Vec::new();

        for pos in mask_positions {
            // Get logits for this position
            let pos_logits = logits.i((0, pos))?;
            let probs = candle_nn::ops::softmax(&pos_logits, 0)?;

            // Get argmax
            let probs_vec: Vec<f32> = probs.to_vec1()?;
            let (max_idx, max_prob) = probs_vec
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap();

            predicted_ids.push(max_idx as u32);
            probabilities.push(*max_prob);
        }

        Ok((predicted_ids, probabilities))
    }

    /// Get top-k predictions for each masked position
    pub fn predict_masked_topk(
        &self,
        input_ids: &Tensor,
        mask_token_id: u32,
        k: usize,
    ) -> std::result::Result<Vec<Vec<(u32, f32)>>, EsmError> {
        let logits = self.forward(input_ids)?;

        // Find mask positions
        let input_vec: Vec<u32> = input_ids.flatten_all()?.to_vec1()?;
        let mask_positions: Vec<usize> = input_vec
            .iter()
            .enumerate()
            .filter(|(_, &id)| id == mask_token_id)
            .map(|(i, _)| i)
            .collect();

        let mut results = Vec::new();

        for pos in mask_positions {
            let pos_logits = logits.i((0, pos))?;
            let probs = candle_nn::ops::softmax(&pos_logits, 0)?;
            let probs_vec: Vec<f32> = probs.to_vec1()?;

            // Get top-k
            let mut indexed: Vec<(usize, f32)> = probs_vec.into_iter().enumerate().collect();
            indexed.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
            let topk: Vec<(u32, f32)> = indexed
                .into_iter()
                .take(k)
                .map(|(idx, prob)| (idx as u32, prob))
                .collect();
            results.push(topk);
        }

        Ok(results)
    }

    /// Get the underlying ESM model
    pub fn esm(&self) -> &EsmModel {
        &self.esm
    }

    pub fn hidden_size(&self) -> usize {
        self.esm.hidden_size()
    }

    pub fn config(&self) -> &EsmConfig {
        self.esm.config()
    }
}
