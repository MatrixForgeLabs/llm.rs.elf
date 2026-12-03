use bare_metal_llm_kernel::{
    llama::{Session, greedy},
    zappm::{Error, Model},
};

const WEIGHTS: &[u8] = include_bytes!("fixtures/tiny-llama.zappm");
const ORACLE: &str = include_str!("fixtures/tiny-llama.tsv");
const ABS_TOL: f32 = 2e-5;
const REL_TOL: f32 = 2e-5;

fn compare(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max_error = 0.0_f32;
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= ABS_TOL + REL_TOL * expected.abs(),
            "element {i}: actual={actual} expected={expected} error={error}"
        );
        max_error = max_error.max(error);
    }
    max_error
}

#[test]
fn matches_transformers_with_incremental_kv_and_greedy_feedback() {
    let model = Model::parse(WEIGHTS).unwrap();
    let c = model.config();
    let mut session = Session::new(&model, 6).unwrap();
    let prompt = [1, 3, 6];
    let mut next_token = 0;
    let mut max_layer_error = 0.0_f32;
    let mut max_logit_error = 0.0_f32;
    let mut predictions = Vec::new();

    for (step, row) in ORACLE.lines().enumerate() {
        let mut fields = row.split_whitespace();
        let token = fields.next().unwrap().parse::<usize>().unwrap();
        let next = fields.next().unwrap().parse::<usize>().unwrap();
        let values = fields
            .map(|field| field.parse::<f32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), c.vocab + c.layers * c.hidden);
        let input = prompt.get(step).copied().unwrap_or(next_token);
        assert_eq!(input, token);
        let mut layers_seen = 0;
        let logits = session
            .step_traced(input, |layer, hidden| {
                assert_eq!(layer, layers_seen);
                layers_seen += 1;
                let at = c.vocab + layer * c.hidden;
                max_layer_error = max_layer_error.max(compare(hidden, &values[at..at + c.hidden]));
            })
            .unwrap();
        assert_eq!(layers_seen, c.layers);
        max_logit_error = max_logit_error.max(compare(logits, &values[..c.vocab]));
        next_token = greedy(logits).unwrap();
        assert_eq!(next_token, next);
        predictions.push(next_token);
    }
    assert_eq!(predictions.len(), 6);
    println!("max layer error {max_layer_error:.8e}, max logit error {max_logit_error:.8e}");
    println!("greedy predictions for prefill and feedback: {predictions:?}");
    assert_eq!(session.step(next_token), Err(Error::Context));
}

#[test]
fn malformed_metadata_is_rejected() {
    assert_eq!(Model::parse(&WEIGHTS[..147]).err(), Some(Error::Header));
    assert_eq!(
        Model::parse(&WEIGHTS[..WEIGHTS.len() - 1]).err(),
        Some(Error::Bounds)
    );

    for (at, value, error) in [
        (80, u64::MAX, Error::Bounds),
        (88, 4096, Error::Bounds),
        (4096, u64::MAX, Error::Bounds),
        (4096 + 16, 4096, Error::Bounds),
        (4096 + 8, 2, Error::Tensor),
        (4096 + 8, 3 | (u64::from(u32::MAX) << 32), Error::Tensor),
    ] {
        let mut weights = WEIGHTS.to_vec();
        weights[at..at + 8].copy_from_slice(&value.to_le_bytes());
        assert_eq!(Model::parse(&weights).err(), Some(error), "offset {at}");
    }

    let mut weights = WEIGHTS.to_vec();
    // Oversized model dimensions must fail before any tensor or scratch allocation.
    for (at, value) in [(8, u32::MAX - 1), (20, 1), (24, 1), (28, u32::MAX - 1)] {
        weights[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    weights[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Model::parse(&weights).is_err());

    let model = Model::parse(WEIGHTS).unwrap();
    let mut session = Session::new(&model, 1).unwrap();
    assert_eq!(session.step(model.config().vocab), Err(Error::Token));
    assert!(session.step(0).is_ok());
}

#[test]
fn greedy_rejects_invalid_logits_and_breaks_ties_by_lowest_id() {
    assert_eq!(greedy(&[]), None);
    assert_eq!(greedy(&[0.0, f32::NAN]), None);
    assert_eq!(greedy(&[-2.0, 1.0, 1.0]), Some(1));
}

#[test]
fn rejects_nonfinite_weights_without_consuming_a_context_slot() {
    let mut weights = WEIGHTS.to_vec();
    let start = u64::from_le_bytes(weights[4096..4104].try_into().unwrap()) as usize;
    weights[start..start + 2].copy_from_slice(&[0, 0x7c]);
    let model = Model::parse(&weights).unwrap();
    let mut session = Session::new(&model, 1).unwrap();
    assert_eq!(session.step(0), Err(Error::Numeric));
    assert!(session.step(1).is_ok());
    assert_eq!(session.step(1), Err(Error::Context));
}
