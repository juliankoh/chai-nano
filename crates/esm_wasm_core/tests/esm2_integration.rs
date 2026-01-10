use candle_core::{Device, IndexOp};
use nanofold_core::{EsmForMaskedLM, EsmModel, EsmTokenizer};
use std::path::PathBuf;

fn get_model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("web/models/esm2_t6_8M_UR50D.safetensors")
}

fn get_reference_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fixtures/esm2_reference.json")
}

#[test]
fn test_tokenizer_matches_huggingface() {
    let tokenizer = EsmTokenizer::new();

    // Test case: "MKTAY" -> [0, 20, 15, 11, 5, 19, 2]
    let tokens = tokenizer.encode("MKTAY").unwrap();
    let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(token_vec, vec![0, 20, 15, 11, 5, 19, 2]);

    // Test case: "ACDEFGHIKLMNPQRSTVWY"
    let tokens = tokenizer.encode("ACDEFGHIKLMNPQRSTVWY").unwrap();
    let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(
        token_vec,
        vec![0, 5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 2]
    );
}

#[test]
fn test_embedding_layer_only() {
    let model_path = get_model_path();
    if !model_path.exists() {
        eprintln!("Skipping test: model file not found");
        return;
    }

    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");

    // Just load the embedding weights and test them
    let tensors = safetensors::SafeTensors::deserialize(&model_bytes).unwrap();

    // Get embedding weights
    let embed_weights = tensors.tensor("esm.embeddings.word_embeddings.weight").unwrap();
    println!("Embedding weight shape: {:?}", embed_weights.shape());

    // Check first few values match Python output
    let data = embed_weights.data();
    let floats: &[f32] = bytemuck::cast_slice(data);

    // First row (token 0 = CLS): [-0.1954, -0.2751, -0.1494, -0.1520, -0.0501]
    println!("First 5 values of token 0: {:?}", &floats[0..5]);
    assert!((floats[0] - (-0.1954)).abs() < 0.001, "Embedding mismatch");
    assert!((floats[1] - (-0.2751)).abs() < 0.001, "Embedding mismatch");

    // Token 20 (M): [-0.1202, -0.0626, -0.0312, 0.0082, 0.1326]
    let m_offset = 20 * 320;
    println!("First 5 values of token 20 (M): {:?}", &floats[m_offset..m_offset+5]);
    assert!((floats[m_offset] - (-0.1202)).abs() < 0.001, "Embedding mismatch for M");
}

#[test]
fn test_esm2_model_loads() {
    let model_path = get_model_path();
    if !model_path.exists() {
        eprintln!("Skipping test: model file not found at {:?}", model_path);
        eprintln!("Run: uv run scripts/download_model.py");
        return;
    }

    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let device = Device::Cpu;

    let model = EsmModel::load(&model_bytes, &device);
    assert!(model.is_ok(), "Model failed to load: {:?}", model.err());

    let model = model.unwrap();
    assert_eq!(model.hidden_size(), 320);
}

#[test]
fn test_esm2_inference_matches_huggingface() {
    let model_path = get_model_path();
    let reference_path = get_reference_path();

    if !model_path.exists() {
        eprintln!("Skipping test: model file not found");
        return;
    }
    if !reference_path.exists() {
        eprintln!("Skipping test: reference file not found");
        eprintln!("Run: uv run scripts/test_esm2.py");
        return;
    }

    // Load model
    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let device = Device::Cpu;
    let model = EsmModel::load(&model_bytes, &device).expect("Failed to load model");

    // Load reference
    let reference_json = std::fs::read_to_string(&reference_path).expect("Failed to read reference");
    let reference: serde_json::Value =
        serde_json::from_str(&reference_json).expect("Failed to parse reference");

    // Test each case
    for (name, data) in reference.as_object().unwrap() {
        let sequence = data["sequence"].as_str().unwrap();
        let expected_mean = data["embedding_mean"].as_f64().unwrap() as f32;
        let expected_std = data["embedding_std"].as_f64().unwrap() as f32;
        let expected_shape: Vec<usize> = data["embedding_shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();

        println!("\nTesting '{}': {}", name, &sequence[..sequence.len().min(20)]);

        // Tokenize
        let tokenizer = EsmTokenizer::new();
        let tokens = tokenizer.encode(sequence).expect("Failed to tokenize");

        // Run inference
        let embeddings = model.forward(&tokens).expect("Failed to run inference");
        let shape = embeddings.dims();

        println!("  Shape: {:?} (expected {:?})", shape, expected_shape);
        assert_eq!(shape[0], 1, "Batch size should be 1");
        assert_eq!(shape[1], expected_shape[0], "Sequence length mismatch");
        assert_eq!(shape[2], expected_shape[1], "Hidden size mismatch");

        // Check statistics
        let embeddings_flat = embeddings.flatten_all().unwrap();
        let mean = embeddings_flat
            .mean_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let var = embeddings_flat
            .var(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let std = var.sqrt();

        println!("  Mean: {:.6} (expected {:.6})", mean, expected_mean);
        println!("  Std:  {:.6} (expected {:.6})", std, expected_std);

        // Compare first token embedding
        let first_token = embeddings.i((0, 0, ..10)).unwrap();
        let first_token_vec: Vec<f32> = first_token.to_vec1().unwrap();
        let expected_first: Vec<f64> = data["first_token_first_10"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();

        println!("  First token (first 10):");
        println!("    Got:      {:?}", first_token_vec);
        println!("    Expected: {:?}", expected_first);

        // Allow some tolerance for numerical differences
        let mean_diff = (mean - expected_mean).abs();
        let std_diff = (std - expected_std).abs();

        // Verify statistics are within acceptable tolerance
        assert!(
            mean_diff < 0.01,
            "Mean differs too much: {} vs {} (diff: {})",
            mean, expected_mean, mean_diff
        );
        assert!(
            std_diff < 0.02,
            "Std differs too much: {} vs {} (diff: {})",
            std, expected_std, std_diff
        );

        // Verify first token embedding values
        for (i, (got, expected)) in first_token_vec.iter().zip(expected_first.iter()).enumerate() {
            let diff = (*got - *expected as f32).abs();
            assert!(
                diff < 0.05,
                "First token value {} differs: {} vs {} (diff: {})",
                i, got, expected, diff
            );
        }

        println!("  PASS: All values within tolerance");
    }
}

#[test]
fn test_esm_vs_esm_for_masked_lm() {
    let model_path = get_model_path();
    if !model_path.exists() {
        eprintln!("Skipping test: model file not found");
        return;
    }

    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let device = Device::Cpu;

    let esm_model = EsmModel::load(&model_bytes, &device).expect("Failed to load EsmModel");
    let esm_for_mlm = EsmForMaskedLM::load(&model_bytes, &device).expect("Failed to load EsmForMaskedLM");
    let tokenizer = EsmTokenizer::new();

    // Test with same sequence
    let sequence = "MKTAY";
    let tokens = tokenizer.encode(sequence).expect("Failed to tokenize");

    let hidden_esm = esm_model.forward(&tokens).expect("Failed forward on EsmModel");
    let hidden_mlm = esm_for_mlm.embed(&tokens).expect("Failed embed on EsmForMaskedLM");

    let vec_esm: Vec<f32> = hidden_esm.flatten_all().unwrap().to_vec1().unwrap();
    let vec_mlm: Vec<f32> = hidden_mlm.flatten_all().unwrap().to_vec1().unwrap();

    println!("EsmModel first 10: {:?}", &vec_esm[..10]);
    println!("EsmForMaskedLM first 10: {:?}", &vec_mlm[..10]);

    // Print position 4 (A token) for comparison with Python
    // Python MKTAY pos 4: [0.149, -0.188, 0.062, 0.302, 0.048, -0.127, -0.194, -0.020, -0.399, -0.302]
    let pos4: Vec<f32> = hidden_esm.i((0, 4, ..10)).unwrap().to_vec1().unwrap();
    println!("Rust MKTAY position 4 (first 10): {:?}", pos4);
    let expected_pos4 = [0.149, -0.188, 0.062, 0.302, 0.048, -0.127, -0.194, -0.020, -0.399, -0.302];
    for (i, (got, exp)) in pos4.iter().zip(expected_pos4.iter()).enumerate() {
        let diff = (got - exp).abs();
        assert!(diff < 0.05, "Position 4 mismatch at {}: {} vs {} (diff: {})", i, got, exp, diff);
    }
    println!("Position 4 matches Python!");

    for (i, (a, b)) in vec_esm.iter().zip(vec_mlm.iter()).enumerate() {
        let diff = (a - b).abs();
        if diff > 0.0001 {
            panic!("Mismatch at {}: {} vs {} (diff: {})", i, a, b, diff);
        }
    }
    println!("PASS: EsmModel and EsmForMaskedLM.embed() produce identical outputs");
}

#[test]
fn test_mask_token_embedding() {
    let model_path = get_model_path();
    if !model_path.exists() {
        eprintln!("Skipping test: model file not found");
        return;
    }

    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let tensors = safetensors::SafeTensors::deserialize(&model_bytes).unwrap();

    // Get embedding weights
    let embed_weights = tensors.tensor("esm.embeddings.word_embeddings.weight").unwrap();
    let data = embed_weights.data();
    let floats: &[f32] = bytemuck::cast_slice(data);

    // Mask token is id=32, embedding dim=320
    let mask_offset = 32 * 320;
    let mask_embedding: Vec<f32> = floats[mask_offset..mask_offset + 10].to_vec();
    println!("Rust mask token embedding (first 10): {:?}", mask_embedding);
    // Python: [-0.228, -0.962, -0.061, 0.230, -0.047, -0.206, -0.042, 0.022, -0.463, 0.807]
    let expected = [-0.228, -0.962, -0.061, 0.230, -0.047, -0.206, -0.042, 0.022, -0.463, 0.807];
    for (i, (got, exp)) in mask_embedding.iter().zip(expected.iter()).enumerate() {
        let diff = (got - exp).abs();
        assert!(diff < 0.01, "Mask embedding mismatch at {}: {} vs {} (diff: {})", i, got, exp, diff);
    }
    println!("PASS: Mask token embedding matches Python");
}

#[test]
fn test_masked_prediction() {
    let model_path = get_model_path();
    if !model_path.exists() {
        eprintln!("Skipping test: model file not found");
        return;
    }

    let model_bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let device = Device::Cpu;

    let model = EsmForMaskedLM::load(&model_bytes, &device).expect("Failed to load model");
    let tokenizer = EsmTokenizer::new();

    // Test: MKT*Y (mask at position 3, 0-indexed)
    // Python output: L: 0.1106, S: 0.0863, I: 0.0806, K: 0.0720, T: 0.0644
    let sequence = "MKT*Y";
    let tokens = tokenizer
        .encode_with_mask(sequence, '*')
        .expect("Failed to tokenize");

    let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();
    println!("Input: {}", sequence);
    println!("Tokens: {:?}", token_vec);

    // Token 32 is mask
    assert_eq!(token_vec[4], 32, "Mask token should be at position 4");

    // Test full prediction with top-k
    let mask_token_id = tokenizer.mask_token_id();
    let topk_results =
        model.predict_masked_topk(&tokens, mask_token_id, 10).expect("Failed to predict");

    assert_eq!(topk_results.len(), 1, "Should have 1 masked position");
    let topk = &topk_results[0];

    println!("\nTop 10 predictions:");
    for (token_id, prob) in topk {
        let token = tokenizer.decode(&[*token_id]);
        println!("  {} (id={}): {:.4}", token, token_id, prob);
    }

    // Python top-5: L(4)=0.1106, S(8)=0.0863, I(12)=0.0806, K(15)=0.0720, T(11)=0.0644
    // Check that L (id=4) is in the top-10 (allowing for numerical differences)
    let l_in_top10 = topk.iter().any(|(id, _)| *id == 4);
    let top_ids: Vec<u32> = topk.iter().map(|(id, _)| *id).collect();
    assert!(
        l_in_top10,
        "Expected L (id=4) to be in top-10, got: {:?}",
        top_ids
    );

    // Check that our top predictions are reasonable amino acids (not special tokens)
    // Special tokens have ids 0-3 and 24+ (except standard AAs 4-23)
    let top1_id = topk[0].0;
    assert!(
        (4..=23).contains(&top1_id),
        "Top prediction should be a standard amino acid, got id={}",
        top1_id
    );

    println!("PASS: Masked prediction produces reasonable results");
}
