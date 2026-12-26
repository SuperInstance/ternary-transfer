//! Transfer strategies: how to move knowledge from source to target.

use std::collections::HashMap;

use crate::{
    DomainGap, KnowledgeMatrix, NegativeTransferDetector, SourceTask, TargetTask, TransferResult,
    TransferScore,
};

/// How to transfer knowledge between tasks.
/// Most blending steps [`TransferStrategy::Progressive`] will run.
const MAX_STEPS: usize = 10_000;

#[derive(Debug, Clone, PartialEq)]
pub enum TransferStrategy {
    /// Copy source knowledge directly to target.
    DirectCopy,
    /// Blend source and target baseline with weight alpha (0.0 = all target, 1.0 = all source).
    WeightedBlend { alpha: f64 },
    /// Transfer only features that are shared between source and target.
    SelectiveTransfer { feature_indices: Vec<usize> },
    /// Progressive transfer: start with high alpha, decay over steps.
    Progressive {
        initial_alpha: f64,
        decay: f64,
        steps: usize,
    },
}

impl TransferStrategy {
    /// Execute the transfer strategy.
    pub fn execute(&self, source: &SourceTask, target: &TargetTask) -> TransferResult {
        let domain_gap = DomainGap::compute(source, target);

        // Source weights belong to source features; line them up with the
        // target's features by name.
        let by_name: HashMap<&str, f64> = source
            .features
            .iter()
            .zip(source.knowledge.weights())
            .map(|(f, &w)| (f.name.as_str(), w))
            .collect();
        let matched: Vec<Option<f64>> = target
            .features
            .iter()
            .map(|f| by_name.get(f.name.as_str()).copied())
            .collect();
        let aligned = KnowledgeMatrix::new(matched.iter().map(|w| w.unwrap_or(0.0)).collect());

        let default_baseline = KnowledgeMatrix::zeros(target.feature_count());
        let knowledge = match self {
            TransferStrategy::DirectCopy => aligned.clone(),

            TransferStrategy::WeightedBlend { alpha } => {
                let baseline = target
                    .baseline_knowledge
                    .as_ref()
                    .unwrap_or(&default_baseline);
                // Result is always sized to the target, regardless of whether
                // the source has fewer or more features than the target.
                blend_to_target(&aligned, baseline, *alpha, target.feature_count())
            }

            TransferStrategy::SelectiveTransfer { feature_indices } => {
                let baseline = target
                    .baseline_knowledge
                    .as_ref()
                    .unwrap_or(&default_baseline);
                let n = target.feature_count();
                let mut weights = vec![0.0; n];

                // Start with baseline (size-safe: baseline length may differ).
                let copy_n = n.min(baseline.weights().len());
                weights[..copy_n].copy_from_slice(&baseline.weights()[..copy_n]);

                // Overwrite selected features from source.
                for &idx in feature_indices {
                    if let Some(Some(w)) = matched.get(idx) {
                        weights[idx] = *w;
                    }
                }
                KnowledgeMatrix::new(weights)
            }

            TransferStrategy::Progressive {
                initial_alpha,
                decay,
                steps,
            } => {
                let baseline = target
                    .baseline_knowledge
                    .as_ref()
                    .unwrap_or(&default_baseline);
                let n = target.feature_count();
                let mut alpha = (*initial_alpha).clamp(0.0, 1.0);
                let mut current: Vec<f64> = (0..n)
                    .map(|i| baseline.weights().get(i).copied().unwrap_or(0.0))
                    .collect();
                for _ in 0..(*steps).min(MAX_STEPS) {
                    let mut next = vec![0.0; n];
                    for (i, slot) in next.iter_mut().enumerate() {
                        let s = aligned.weights()[i];
                        let c = current[i];
                        *slot = (s * alpha + c * (1.0 - alpha)).clamp(-1.0, 1.0);
                    }
                    current = next;
                    alpha = (alpha * decay).clamp(0.0, 1.0);
                    if alpha < 0.01 {
                        break;
                    }
                }
                KnowledgeMatrix::new(current)
            }
        };

        let mut score = TransferScore::compute(
            source.source_performance,
            target.baseline_performance,
            &knowledge,
            target,
        );

        // Confidence is the share of target features the source knows about.
        if score.confidence > 0.0 {
            let found = matched.iter().filter(|w| w.is_some()).count();
            score.confidence = found as f64 / matched.len() as f64;
        }

        let negative_detected = NegativeTransferDetector::detect(&score, &domain_gap);

        TransferResult {
            knowledge,
            score,
            negative_detected,
            domain_gap,
        }
    }

    /// Get a human-readable name for this strategy.
    pub fn name(&self) -> &'static str {
        match self {
            TransferStrategy::DirectCopy => "direct_copy",
            TransferStrategy::WeightedBlend { .. } => "weighted_blend",
            TransferStrategy::SelectiveTransfer { .. } => "selective_transfer",
            TransferStrategy::Progressive { .. } => "progressive",
        }
    }
}

/// Blend `source` and `baseline` per-element into a vector of length `n`,
/// treating out-of-range entries on either side as 0.0.
///
/// Result element `i` = `(source[i] * alpha + baseline[i] * (1 - alpha))`
/// clamped to [-1, 1], with `alpha` clamped to [0, 1].
fn blend_to_target(
    source: &KnowledgeMatrix,
    baseline: &KnowledgeMatrix,
    alpha: f64,
    n: usize,
) -> KnowledgeMatrix {
    let alpha = alpha.clamp(0.0, 1.0);
    let mut weights = vec![0.0; n];
    for (i, slot) in weights.iter_mut().enumerate() {
        let s = source.weights().get(i).copied().unwrap_or(0.0);
        let t = baseline.weights().get(i).copied().unwrap_or(0.0);
        *slot = (s * alpha + t * (1.0 - alpha)).clamp(-1.0, 1.0);
    }
    KnowledgeMatrix::new(weights)
}
