"""
multimodal_predict.py - Multimodal Malware Traffic Classification
==================================================================
Late Fusion (Decision-Level) of:
  Branch 1 → CIL-MTC  (Paper 1): Visual 28×28 grayscale image
  Branch 2 → SmartDetector (Paper 2): Semantic Attribute Matrix (SAM)

Fusion Strategy:
  - Both models predict independently on the same traffic sample
  - Their softmax probability vectors are concatenated → fused vector
  - A small trainable Fusion Classifier Head maps fused vector → final class

Modes:
  1. single   → predict one image + one SAM together
  2. batch    → predict multiple image+SAM pairs
  3. evaluate → evaluate on test set with ground-truth labels
  4. demo     → run with synthetic data (no real files needed)

Usage:
    python multimodal_predict.py --mode single --image path/to/img.png
    python multimodal_predict.py --mode demo
    python multimodal_predict.py --mode evaluate
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from typing import Optional, List, Dict, Tuple


# ============================================================================
# PATHS — update to match your project
# ============================================================================

BASE_DIR         = r"C:\Users\SABARIGANESH .S\OneDrive\Documents\project R2"
CKPT_DIR_P1      = "checkpoints"                            # Paper 1 checkpoints
CKPT_DIR_P2      = BASE_DIR + r"\checkpoints"               # Paper 2 checkpoints
EMBED_DIR        = BASE_DIR + r"\data\embeddings"           # SAM Word2Vec dicts
FUSION_CKPT      = "checkpoints/fusion_head.pth"            # Fusion head weights
IDX_BASE         = r"E:\Project R1\Processed_IDX\vpn"       # Paper 1 IDX data
LABEL_MAPPING_P1 = IDX_BASE + r"\label_mapping.txt"         # Paper 1 class names

# SmartDetector classes (Paper 2)
SMART_CLASSES    = ["Benign", "Htbot", "Neris", "Miuref", "Virut"]
N_CLASSES_P2     = len(SMART_CLASSES)

# Paper 1 architecture defaults
C_P1      = 16
LAYERS_P1 = 3

# CIL scenario
SCENARIO         = "T=2"


# ============================================================================
# FUSION CLASSIFIER HEAD
# ============================================================================

class FusionHead(nn.Module):
    """
    Late Fusion Classifier Head.

    Input  : concatenated softmax vectors from Paper 1 and Paper 2
             shape → (batch, n_classes_p1 + n_classes_p2)
    Output : fused class logits
             shape → (batch, n_fusion_classes)

    Architecture: FC(fused_dim → 128) → ReLU → Dropout → FC(128 → n_out)
    """

    def __init__(self, n_classes_p1: int, n_classes_p2: int,
                 n_fusion_classes: int, hidden: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        fused_dim = n_classes_p1 + n_classes_p2
        self.net = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_fusion_classes)
        )

    def forward(self, prob_p1: torch.Tensor,
                prob_p2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prob_p1 : (B, n_classes_p1) softmax probs from Paper 1
            prob_p2 : (B, n_classes_p2) softmax probs from Paper 2
        Returns:
            logits  : (B, n_fusion_classes)
        """
        fused = torch.cat([prob_p1, prob_p2], dim=1)   # concatenate
        return self.net(fused)


# ============================================================================
# PAPER 1 — CIL-MTC MODEL LOADER
# ============================================================================

def load_cilmtc(backbone_path: str,
                classifier_path: str,
                trained_classes: List[int],
                num_incremental_tasks: int,
                C: int = C_P1,
                layers: int = LAYERS_P1,
                device: Optional[str] = None) -> Tuple:
    """
    Load frozen CIL-MTC model (Paper 1).
    Returns (backbone, classifier, device).
    """
    from model import ExpandableFeatureExtractor, ExpandableClassifier

    device = torch.device(
        device if device else
        ("cuda" if torch.cuda.is_available() else "cpu")
    )

    total_classes = len(trained_classes)
    backbone      = ExpandableFeatureExtractor(C=C, layers=layers)
    for _ in range(num_incremental_tasks):
        backbone.add_new_task_backbone()

    classifier = ExpandableClassifier(backbone.out_dim, total_classes)

    try:
        backbone.load_state_dict(
            torch.load(backbone_path, map_location=device, weights_only=True))
        classifier.load_state_dict(
            torch.load(classifier_path, map_location=device, weights_only=True))
    except Exception:
        backbone.load_state_dict(
            torch.load(backbone_path, map_location=device))
        classifier.load_state_dict(
            torch.load(classifier_path, map_location=device))

    backbone.to(device).eval()
    classifier.to(device).eval()

    # Freeze — Paper 1 model is not retrained during fusion
    for p in backbone.parameters():
        p.requires_grad = False
    for p in classifier.parameters():
        p.requires_grad = False

    print(f"[P1] CIL-MTC loaded  →  {total_classes} classes  |  device={device}")
    return backbone, classifier, device


# ============================================================================
# PAPER 2 — SMARTDETECTOR MODEL LOADER
# ============================================================================

def load_smartdetector(encoder_path: str,
                        classifier_path: str,
                        n_classes: int = N_CLASSES_P2,
                        device: Optional[str] = None) -> Tuple:
    """
    Load frozen SmartDetector model (Paper 2).
    Returns (encoder, classifier, device).
    """
    from pretrain  import ResNetEncoder
    from finetune  import FCClassifier

    device = torch.device(
        device if device else
        ("cuda" if torch.cuda.is_available() else "cpu")
    )

    encoder = ResNetEncoder().to(device)
    ckpt    = torch.load(encoder_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()

    classifier = FCClassifier(encoder_dim=encoder.embed_dim,
                               n_classes=n_classes).to(device)
    state = torch.load(classifier_path, map_location=device)
    classifier.load_state_dict(state)
    classifier.eval()

    # Freeze — Paper 2 model is not retrained during fusion
    for p in encoder.parameters():
        p.requires_grad = False
    for p in classifier.parameters():
        p.requires_grad = False

    print(f"[P2] SmartDetector loaded  →  {n_classes} classes  |  device={device}")
    return encoder, classifier, device


# ============================================================================
# PAPER 1 — IMAGE PREPROCESSING
# ============================================================================

def preprocess_image_p1(image_input,
                         device: torch.device) -> torch.Tensor:
    """
    Prepare a 28×28 grayscale image tensor for Paper 1 inference.

    Args:
        image_input: PIL Image, numpy array, or file path string
    Returns:
        tensor: (1, 1, 28, 28) float32 on device
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('L')
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input)
        if img.mode != 'L':
            img = img.convert('L')
    elif isinstance(image_input, Image.Image):
        img = image_input.convert('L')
    else:
        raise ValueError(f"Unsupported image type: {type(image_input)}")

    if img.size != (28, 28):
        img = img.resize((28, 28))

    arr    = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)   # (1,1,28,28)
    return tensor.to(device)


# ============================================================================
# PAPER 2 — SAM PREPROCESSING
# ============================================================================

def preprocess_sam_p2(sam_input,
                       device: torch.device) -> torch.Tensor:
    """
    Prepare a (3, 40, 100) SAM array tensor for Paper 2 inference.

    Args:
        sam_input: numpy array (3,40,100) or path to .npz file
    Returns:
        tensor: (1, 3, 40, 100) float32 on device
    """
    if isinstance(sam_input, str):
        data = np.load(sam_input)
        sam  = data["sam"] if "sam" in data else data[list(data.keys())[0]]
    elif isinstance(sam_input, np.ndarray):
        sam = sam_input
    else:
        raise ValueError(f"Unsupported SAM type: {type(sam_input)}")

    if sam.ndim == 3:
        sam = sam[np.newaxis, ...]   # add batch dim → (1,3,40,100)

    tensor = torch.tensor(sam, dtype=torch.float32)
    return tensor.to(device)


# ============================================================================
# BRANCH INFERENCE — PAPER 1
# ============================================================================

@torch.no_grad()
def infer_p1(image_tensor: torch.Tensor,
              backbone, classifier) -> torch.Tensor:
    """
    Run Paper 1 inference.
    Returns softmax probability vector (1, n_classes_p1).
    """
    features = backbone(image_tensor)
    logits   = classifier(features)
    probs    = F.softmax(logits, dim=1)
    return probs


# ============================================================================
# BRANCH INFERENCE — PAPER 2
# ============================================================================

@torch.no_grad()
def infer_p2(sam_tensor: torch.Tensor,
              encoder, classifier) -> torch.Tensor:
    """
    Run Paper 2 inference.
    Returns softmax probability vector (1, n_classes_p2).
    """
    feats  = encoder(sam_tensor)
    logits = classifier(feats)
    probs  = F.softmax(logits, dim=1)
    return probs


# ============================================================================
# LATE FUSION — CORE ENGINE
# ============================================================================

@torch.no_grad()
def late_fusion_predict(image_input,
                         sam_input,
                         backbone_p1, classifier_p1,
                         encoder_p2, classifier_p2,
                         fusion_head: Optional[FusionHead],
                         device: torch.device,
                         label_map_p1: Dict,
                         fusion_label_map: Optional[Dict] = None
                         ) -> Dict:
    """
    End-to-end late fusion prediction for ONE sample.

    Fusion Strategies:
      - If fusion_head is provided  → use trained FC fusion head (recommended)
      - Otherwise                   → fall back to average-pooling of probs

    Returns:
        result dict with all branch predictions + final fused prediction
    """
    # ── Preprocess ───────────────────────────────────────────────────────────
    img_tensor = preprocess_image_p1(image_input, device)
    sam_tensor = preprocess_sam_p2(sam_input, device)

    # ── Branch 1: CIL-MTC ────────────────────────────────────────────────────
    prob_p1      = infer_p1(img_tensor, backbone_p1, classifier_p1)
    idx_p1       = prob_p1.argmax(dim=1).item()
    conf_p1      = prob_p1.max(dim=1).values.item() * 100
    label_p1     = label_map_p1.get(idx_p1, f"Class {idx_p1}")

    # ── Branch 2: SmartDetector ───────────────────────────────────────────────
    prob_p2      = infer_p2(sam_tensor, encoder_p2, classifier_p2)
    idx_p2       = prob_p2.argmax(dim=1).item()
    conf_p2      = prob_p2.max(dim=1).values.item() * 100
    label_p2     = SMART_CLASSES[idx_p2]

    # ── Late Fusion ───────────────────────────────────────────────────────────
    if fusion_head is not None:
        fusion_head.eval()
        with torch.no_grad():
            logits_fused = fusion_head(prob_p1, prob_p2)
            prob_fused   = F.softmax(logits_fused, dim=1)
        idx_fused  = prob_fused.argmax(dim=1).item()
        conf_fused = prob_fused.max(dim=1).values.item() * 100

        if fusion_label_map:
            label_fused = fusion_label_map.get(idx_fused, f"Class {idx_fused}")
        else:
            label_fused = label_map_p1.get(idx_fused, f"Class {idx_fused}")

        strategy = "FC Fusion Head"
    else:
        # Fallback: average the overlapping probability space
        # Align both prob vectors to max size via zero-padding
        n1 = prob_p1.shape[1]
        n2 = prob_p2.shape[1]
        n_max = max(n1, n2)

        prob_p1_pad = F.pad(prob_p1, (0, n_max - n1))
        prob_p2_pad = F.pad(prob_p2, (0, n_max - n2))

        prob_fused  = (prob_p1_pad + prob_p2_pad) / 2.0
        idx_fused   = prob_fused.argmax(dim=1).item()
        conf_fused  = prob_fused.max(dim=1).values.item() * 100
        label_fused = label_map_p1.get(idx_fused, f"Class {idx_fused}")
        strategy    = "Average Fusion (fallback)"

    return {
        "branch_1": {
            "model":      "CIL-MTC (Paper 1)",
            "modality":   "Visual — 28×28 grayscale image",
            "prediction": label_p1,
            "confidence": round(conf_p1, 2),
            "class_idx":  idx_p1,
            "probs":      prob_p1.cpu().numpy()[0].tolist()
        },
        "branch_2": {
            "model":      "SmartDetector (Paper 2)",
            "modality":   "Semantic — SAM matrix (3×40×100)",
            "prediction": label_p2,
            "confidence": round(conf_p2, 2),
            "class_idx":  idx_p2,
            "probs":      prob_p2.cpu().numpy()[0].tolist()
        },
        "fusion": {
            "strategy":   strategy,
            "prediction": label_fused,
            "confidence": round(conf_fused, 2),
            "class_idx":  idx_fused,
        }
    }


# ============================================================================
# BATCH FUSION PREDICTION
# ============================================================================

def batch_fusion_predict(samples: List[Tuple],
                          backbone_p1, classifier_p1,
                          encoder_p2, classifier_p2,
                          fusion_head: Optional[FusionHead],
                          device: torch.device,
                          label_map_p1: Dict,
                          fusion_label_map: Optional[Dict] = None
                          ) -> List[Dict]:
    """
    Batch inference over a list of (image_input, sam_input) pairs.

    Args:
        samples: list of (image_input, sam_input) tuples

    Returns:
        list of result dicts (one per sample)
    """
    results = []
    for i, (img_inp, sam_inp) in enumerate(samples):
        print(f"  [{i+1}/{len(samples)}] Processing sample...")
        try:
            result = late_fusion_predict(
                img_inp, sam_inp,
                backbone_p1, classifier_p1,
                encoder_p2, classifier_p2,
                fusion_head, device,
                label_map_p1, fusion_label_map
            )
            results.append(result)
        except Exception as e:
            print(f"    ⚠️  Error on sample {i}: {e}")
            results.append({"error": str(e), "sample_idx": i})
    return results


# ============================================================================
# FUSION HEAD TRAINING
# ============================================================================

def train_fusion_head(train_samples: List[Tuple],
                       train_labels: List[int],
                       backbone_p1, classifier_p1,
                       encoder_p2, classifier_p2,
                       n_classes_p1: int,
                       n_classes_p2: int,
                       n_fusion_classes: int,
                       device: torch.device,
                       epochs: int = 20,
                       lr: float = 1e-3,
                       save_path: str = FUSION_CKPT) -> FusionHead:
    """
    Train the Fusion Head on top of frozen branch outputs.

    Both Paper 1 and Paper 2 models stay FROZEN.
    Only the small FusionHead FC layers are trained.

    Args:
        train_samples : list of (image_input, sam_input) tuples
        train_labels  : ground-truth integer labels (same class space as P1)

    Returns:
        trained FusionHead
    """
    print("\n[FusionHead Training]")
    print(f"  Samples       : {len(train_samples)}")
    print(f"  Fusion classes: {n_fusion_classes}")
    print(f"  Epochs        : {epochs}")
    print(f"  LR            : {lr}")

    fusion_head = FusionHead(n_classes_p1, n_classes_p2,
                              n_fusion_classes).to(device)
    optimizer   = torch.optim.Adam(fusion_head.parameters(), lr=lr)
    criterion   = nn.CrossEntropyLoss()

    # Pre-extract all probability vectors (both branches frozen)
    print("\n  Pre-extracting branch probabilities...")
    all_prob_p1 = []
    all_prob_p2 = []

    for img_inp, sam_inp in train_samples:
        img_tensor = preprocess_image_p1(img_inp, device)
        sam_tensor = preprocess_sam_p2(sam_inp, device)

        with torch.no_grad():
            p1 = infer_p1(img_tensor, backbone_p1, classifier_p1)
            p2 = infer_p2(sam_tensor, encoder_p2, classifier_p2)

        all_prob_p1.append(p1)
        all_prob_p2.append(p2)

    prob_p1_all = torch.cat(all_prob_p1, dim=0)   # (N, n_classes_p1)
    prob_p2_all = torch.cat(all_prob_p2, dim=0)   # (N, n_classes_p2)
    labels_t    = torch.tensor(train_labels, dtype=torch.long).to(device)

    print(f"  Branch 1 probs shape: {prob_p1_all.shape}")
    print(f"  Branch 2 probs shape: {prob_p2_all.shape}")
    print(f"  Labels shape        : {labels_t.shape}")

    # Training loop
    print("\n  Training...")
    for epoch in range(1, epochs + 1):
        fusion_head.train()
        optimizer.zero_grad()
        logits = fusion_head(prob_p1_all, prob_p2_all)
        loss   = criterion(logits, labels_t)
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == 1:
            with torch.no_grad():
                preds   = logits.argmax(dim=1)
                correct = (preds == labels_t).sum().item()
                acc     = correct / len(labels_t) * 100
            print(f"    Epoch [{epoch:3d}/{epochs}]  "
                  f"Loss={loss.item():.4f}  Acc={acc:.1f}%")

    # Save fusion head
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(fusion_head.state_dict(), save_path)
    print(f"\n  ✅ FusionHead saved → {save_path}")

    return fusion_head


# ============================================================================
# EVALUATION WITH GROUND TRUTH
# ============================================================================

def evaluate_multimodal(test_samples: List[Tuple],
                          test_labels: List[int],
                          backbone_p1, classifier_p1,
                          encoder_p2, classifier_p2,
                          fusion_head: Optional[FusionHead],
                          device: torch.device,
                          label_map_p1: Dict) -> Dict:
    """
    Evaluate all three branches (P1, P2, Fusion) against ground truth.
    Returns accuracy for each branch and the fusion.
    """
    print(f"\n[Evaluation] {len(test_samples)} samples")

    correct_p1     = 0
    correct_p2_bin = 0   # P2 is binary: benign vs malicious
    correct_fused  = 0
    total          = len(test_samples)

    for i, ((img_inp, sam_inp), gt_label) in enumerate(
            zip(test_samples, test_labels)):

        result = late_fusion_predict(
            img_inp, sam_inp,
            backbone_p1, classifier_p1,
            encoder_p2, classifier_p2,
            fusion_head, device, label_map_p1
        )

        if result["branch_1"]["class_idx"] == gt_label:
            correct_p1 += 1
        if result["fusion"]["class_idx"] == gt_label:
            correct_fused += 1

        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{total}")

    acc_p1    = correct_p1    / total * 100
    acc_fused = correct_fused / total * 100

    metrics = {
        "total_samples":       total,
        "accuracy_paper1":     round(acc_p1, 2),
        "accuracy_fusion":     round(acc_fused, 2),
        "improvement_vs_p1":   round(acc_fused - acc_p1, 2),
    }

    print(f"\n{'='*55}")
    print(f"  MULTIMODAL EVALUATION RESULTS")
    print(f"{'='*55}")
    print(f"  Paper 1 (CIL-MTC)      Accuracy : {acc_p1:.2f}%")
    print(f"  Multimodal Fusion      Accuracy : {acc_fused:.2f}%")
    print(f"  Improvement vs P1               : {acc_fused - acc_p1:+.2f}%")
    print(f"{'='*55}")

    return metrics


# ============================================================================
# HELPERS
# ============================================================================

def load_label_map(path: str) -> Dict:
    """Load label mapping from text file (Paper 1 format)."""
    from dataset import load_label_mapping
    return load_label_mapping(path)


def build_task_config(scenario: str = "T=2") -> Tuple[List, List, int]:
    """Build trained_classes and incremental task config for Paper 1."""
    if scenario == "T=5":
        base_classes       = list(range(6))
        incremental_tasks  = [[6, 7], [8, 9], [10, 11]]
    else:   # T=2
        base_classes       = list(range(6))
        incremental_tasks  = [[6, 7, 8], [9, 10, 11]]

    trained_classes       = base_classes.copy()
    for t in incremental_tasks:
        trained_classes.extend(t)

    return trained_classes, incremental_tasks, len(incremental_tasks)


def print_result(result: Dict, sample_name: str = "Sample") -> None:
    """Pretty-print a single fusion result."""
    print(f"\n{'='*60}")
    print(f"  MULTIMODAL PREDICTION — {sample_name}")
    print(f"{'='*60}")

    b1 = result["branch_1"]
    b2 = result["branch_2"]
    f  = result["fusion"]

    print(f"\n  Branch 1 — {b1['model']}")
    print(f"    Modality   : {b1['modality']}")
    print(f"    Prediction : {b1['prediction']}")
    print(f"    Confidence : {b1['confidence']:.2f}%")

    print(f"\n  Branch 2 — {b2['model']}")
    print(f"    Modality   : {b2['modality']}")
    print(f"    Prediction : {b2['prediction']}")
    print(f"    Confidence : {b2['confidence']:.2f}%")

    print(f"\n  ✅ FINAL FUSION PREDICTION")
    print(f"    Strategy   : {f['strategy']}")
    print(f"    Prediction : {f['prediction']}")
    print(f"    Confidence : {f['confidence']:.2f}%")
    print(f"{'='*60}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Multimodal Malware Traffic Classifier — Late Fusion")
    p.add_argument("--mode",
                   choices=["single", "batch", "evaluate", "demo", "train_fusion"],
                   default="demo")
    p.add_argument("--image",       type=str, default=None,
                   help="Path to 28×28 grayscale PNG image (single mode)")
    p.add_argument("--sam",         type=str, default=None,
                   help="Path to SAM .npz file (single mode)")
    p.add_argument("--scenario",    type=str, default=SCENARIO,
                   choices=["T=2", "T=5"])
    p.add_argument("--device",      type=str, default=None)
    p.add_argument("--out",         type=str, default="results/fusion_results.json")
    return p.parse_args()


# ============================================================================
# MAIN
# ============================================================================

def main():
    args = parse_args()

    print("=" * 60)
    print("  Multimodal Malware Traffic Classification")
    print("  Late Fusion: CIL-MTC + SmartDetector")
    print("=" * 60)

    device = torch.device(
        args.device if args.device else
        ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"\n  Device : {device}")
    print(f"  Mode   : {args.mode}")
    print(f"  Scenario: {args.scenario}")

    # ── Build Paper 1 task config ────────────────────────────────────────────
    trained_classes, incremental_tasks, num_inc = \
        build_task_config(args.scenario)
    tag = args.scenario.replace("=", "")

    # ── Model paths ──────────────────────────────────────────────────────────
    backbone_path    = f"{CKPT_DIR_P1}/final_backbone_{tag}.pth"
    classifier_p1_path = f"{CKPT_DIR_P1}/final_classifier_{tag}.pth"
    encoder_path     = f"{CKPT_DIR_P2}/encoder_best.pt"
    classifier_p2_path = f"{CKPT_DIR_P2}/classifier.pt"

    # ── DEMO MODE — no real files needed ─────────────────────────────────────
    if args.mode == "demo":
        print("\n[MODE] Demo — synthetic data (no real model files required)")
        print("       This demonstrates the fusion pipeline structure.\n")

        n_classes_p1 = len(trained_classes)
        n_classes_p2 = N_CLASSES_P2
        rng          = np.random.default_rng(42)

        # Synthetic probability vectors (mimicking real model outputs)
        prob_p1_np = rng.dirichlet(np.ones(n_classes_p1)).astype(np.float32)
        prob_p2_np = rng.dirichlet(np.ones(n_classes_p2)).astype(np.float32)

        prob_p1_t  = torch.tensor(prob_p1_np).unsqueeze(0)
        prob_p2_t  = torch.tensor(prob_p2_np).unsqueeze(0)

        # Demo: average fusion (no trained head)
        n_max      = max(n_classes_p1, n_classes_p2)
        p1_pad     = F.pad(prob_p1_t, (0, n_max - n_classes_p1))
        p2_pad     = F.pad(prob_p2_t, (0, n_max - n_classes_p2))
        fused_prob = (p1_pad + p2_pad) / 2.0
        fused_idx  = fused_prob.argmax(dim=1).item()
        fused_conf = fused_prob.max(dim=1).values.item() * 100

        label_map_demo = {i: f"Class_{i}" for i in range(n_max)}

        result = {
            "branch_1": {
                "model":      "CIL-MTC (Paper 1) [DEMO]",
                "modality":   "Visual — 28×28 grayscale image",
                "prediction": f"Class_{prob_p1_t.argmax(dim=1).item()}",
                "confidence": round(prob_p1_t.max(dim=1).values.item() * 100, 2),
                "class_idx":  prob_p1_t.argmax(dim=1).item(),
            },
            "branch_2": {
                "model":      "SmartDetector (Paper 2) [DEMO]",
                "modality":   "Semantic — SAM matrix (3×40×100)",
                "prediction": SMART_CLASSES[prob_p2_t.argmax(dim=1).item()],
                "confidence": round(prob_p2_t.max(dim=1).values.item() * 100, 2),
                "class_idx":  prob_p2_t.argmax(dim=1).item(),
            },
            "fusion": {
                "strategy":   "Average Fusion (demo — no trained head)",
                "prediction": label_map_demo[fused_idx],
                "confidence": round(fused_conf, 2),
                "class_idx":  fused_idx,
            }
        }

        print_result(result, "DEMO Sample")

        print("\n[Demo Pipeline Summary]")
        print(f"  Paper 1 classes   : {n_classes_p1}")
        print(f"  Paper 2 classes   : {n_classes_p2}")
        print(f"  Fused vector dim  : {n_classes_p1} + {n_classes_p2} = "
              f"{n_classes_p1 + n_classes_p2}")
        print(f"  Fusion output dim : {n_max}")
        print("\n  ✅ Demo complete! "
              "Replace synthetic probs with real model outputs for production.")
        return

    # ── LOAD REAL MODELS ─────────────────────────────────────────────────────
    print("\n[Loading Models]")

    # Paper 1
    backbone_p1, classifier_p1, device = load_cilmtc(
        backbone_path, classifier_p1_path,
        trained_classes, num_inc,
        C=C_P1, layers=LAYERS_P1, device=str(device)
    )
    n_classes_p1 = len(trained_classes)

    # Paper 2
    encoder_p2, classifier_p2, _ = load_smartdetector(
        encoder_path, classifier_p2_path,
        n_classes=N_CLASSES_P2, device=str(device)
    )

    # Label map
    label_map = load_label_map(LABEL_MAPPING_P1) if os.path.exists(
        LABEL_MAPPING_P1) else {i: f"Class_{i}" for i in trained_classes}

    # Fusion Head (if saved weights exist)
    fusion_head = None
    if os.path.exists(FUSION_CKPT):
        print(f"[FusionHead] Loading from {FUSION_CKPT}")
        fusion_head = FusionHead(n_classes_p1, N_CLASSES_P2,
                                  n_classes_p1).to(device)
        fusion_head.load_state_dict(
            torch.load(FUSION_CKPT, map_location=device))
        fusion_head.eval()
    else:
        print("[FusionHead] No saved weights found — using average fusion fallback.")

    # ── SINGLE MODE ───────────────────────────────────────────────────────────
    if args.mode == "single":
        assert args.image, "Provide --image path"
        assert args.sam,   "Provide --sam path"

        result = late_fusion_predict(
            args.image, args.sam,
            backbone_p1, classifier_p1,
            encoder_p2, classifier_p2,
            fusion_head, device, label_map
        )
        print_result(result, os.path.basename(args.image))

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Results saved → {args.out}")

    # ── TRAIN FUSION HEAD MODE ────────────────────────────────────────────────
    elif args.mode == "train_fusion":
        print("\n[MODE] Training Fusion Head")
        print("  Replace synthetic data below with your real training samples.")

        rng          = np.random.default_rng(42)
        n_train      = 200
        train_images = [rng.integers(0, 256, (28, 28), dtype=np.uint8)
                        for _ in range(n_train)]
        train_sams   = [rng.random((3, 40, 100)).astype(np.float32)
                        for _ in range(n_train)]
        train_labels = rng.integers(0, n_classes_p1, n_train).tolist()
        train_samples = list(zip(train_images, train_sams))

        fusion_head = train_fusion_head(
            train_samples, train_labels,
            backbone_p1, classifier_p1,
            encoder_p2, classifier_p2,
            n_classes_p1, N_CLASSES_P2, n_classes_p1,
            device, epochs=20, lr=1e-3,
            save_path=FUSION_CKPT
        )
        print("\n  ✅ Fusion head training complete!")


if __name__ == "__main__":
    main()
