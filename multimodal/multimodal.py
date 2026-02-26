"""
multimodal.py – Multimodal Late / Logit-Level Fusion Network
=============================================================
Architecture (from diagram):
  NETWORK TRAFFIC SOURCE
       |                         |
  MODALITY 1 (Visual)       MODALITY 2 (Semantic)
  28×28×1 greyscale image   3×40×100 SAM matrix
       |                         |
  BRANCH 1 (CIL Paper)      BRANCH 2 (SmartDetector)
  NAS-Optimised CNN +       Contrastive Encoder
  Expandable CIL Module     (ResNet50-based) Pre-train + Fine-tune
       |                         |
  N-dim Feature Vector A    N-dim Feature Vector B
              \              /
           LATE FUSION BRIDGE
           (Concatenation → Fused Vector)
                    |
          FUSION CLASSIFIER HEAD
             (Fully Connected)
                    |
         FINAL CLASSIFICATION
       (DDoS-ICMP, VPN, Benign, …)

Imports from:
  ../CIL/model.py            → PDARTSBackbone, ExpandableFeatureExtractor
  ../smartdetector/pretrain.py → ResNetEncoder
  ../smartdetector/sam_matrix_construct.py → SAMConstructor, load_embedding_dicts
  ../smartdetector/dataset.py → TrafficFlow, Packet, canonical_5tuple, …

Usage:
  python multimodal.py --mode test          # smoke test (synthetic data)
  python multimodal.py --mode train         # full training
  python multimodal.py --mode train_fusion  # train only the fusion head
"""

import os
import sys
import json
import time
import argparse
import binascii
import numpy as np
import pickle
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

# ── Resolve parent paths so we can import from sibling packages ─────────────
_HERE   = Path(__file__).resolve().parent          # …/multimodal/
_ROOT   = _HERE.parent                             # …/Project R1/
_CIL    = _ROOT / "CIL"
_SMART  = _ROOT / "smartdetector"

for _p in [str(_ROOT), str(_CIL), str(_SMART)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Import Branch 1 (CIL / Visual) ─────────────────────────────────────────
try:
    from model import PDARTSBackbone, ExpandableFeatureExtractor
except ImportError as e:
    raise ImportError(
        f"Cannot import CIL model.py from {_CIL}. "
        f"Ensure the CIL directory is intact.\nOriginal error: {e}"
    )

# ── Import Branch 2 (SmartDetector / Semantic) ──────────────────────────────
try:
    from pretrain import ResNetEncoder
except ImportError as e:
    raise ImportError(
        f"Cannot import pretrain.py from {_SMART}. "
        f"Ensure the smartdetector directory is intact.\nOriginal error: {e}"
    )

try:
    from sam_matrix_construct import (
        SAMConstructor,
        EmbeddingDictionary,
        load_embedding_dicts,
        train_embedding_dictionaries,
    )
except ImportError as e:
    raise ImportError(
        f"Cannot import sam_matrix_construct.py from {_SMART}.\nOriginal error: {e}"
    )

# ── Constants ───────────────────────────────────────────────────────────────

# Visual Branch
IMG_SIZE   = 28        # 28×28 greyscale image
IMG_BYTES  = IMG_SIZE * IMG_SIZE   # 784 bytes per session (trimmed)

# Semantic Branch
SAM_K      = 40        # packets per flow
SAM_B      = 100       # embedding dimension
SAM_C      = 3         # channels: length, direction, IAT

# Fusion
DEFAULT_CLASSES = ["Benign", "DDoS-ICMP", "DDoS-UDP", "VPN", "Malware"]
DEFAULT_SEED    = 42

# ════════════════════════════════════════════════════════════════════════════
# ── BRANCH 1: Visual Branch (NAS Optimised CNN + CIL) ──────────────────────
# ════════════════════════════════════════════════════════════════════════════

class VisualBranch(nn.Module):
    """
    Branch 1 – Processes 28×28×1 greyscale raw-byte images.

    Wraps PDARTSBackbone (from CIL/model.py) with a normalisation adapter
    so the branch is fully self-contained.

    Input  : (N, 1, 28, 28)  float32 tensor, pixel values in [0, 255]
    Output : (N, feature_dim)  L2-normalised feature vector A
    """

    def __init__(self, C: int = 32, layers: int = 6):
        super().__init__()
        self.backbone  = PDARTSBackbone(C=C, layers=layers)
        self.feature_dim = self.backbone.feature_dim  # scalar int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 1, 28, 28) – raw-byte images normalised to [0,1]
        Returns:
            feat: (N, feature_dim) – L2-normalised Feature Vector A
        """
        # Normalise to [0, 1] if not already
        x = x / 255.0 if x.max() > 1.5 else x
        feat = self.backbone(x)           # (N, feature_dim)
        return F.normalize(feat, dim=1)   # L2-normalise → unit sphere


# ════════════════════════════════════════════════════════════════════════════
# ── BRANCH 2: Semantic Branch (SmartDetector ResNet50 Contrastive Encoder) ──
# ════════════════════════════════════════════════════════════════════════════

class SemanticBranch(nn.Module):
    """
    Branch 2 – Processes 3×40×100 Semantic Attribute Matrices (SAM).

    Wraps ResNetEncoder (from smartdetector/pretrain.py).

    Input  : (N, 3, 40, 100)  float32 SAM tensor
    Output : (N, embed_dim)   L2-normalised feature vector B
    """

    def __init__(self, embed_dim: int = 2048):
        super().__init__()
        self.encoder    = ResNetEncoder(in_channels=SAM_C, embed_dim=embed_dim)
        self.feature_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 3, 40, 100) – SAM tensor
        Returns:
            feat: (N, embed_dim) – L2-normalised Feature Vector B
        """
        feat = self.encoder(x)            # (N, embed_dim)
        return F.normalize(feat, dim=1)   # L2-normalise → unit sphere


# ════════════════════════════════════════════════════════════════════════════
# ── LATE FUSION BRIDGE (Concatenation) ─────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════

class LateFusionBridge(nn.Module):
    """
    Late Fusion Bridge – concatenates Feature Vector A and Feature Vector B.

    Per diagram: "LATE FUSION BRIDGE (Concatenation – Fused Vector)"

    Input  : feat_a (N, dim_A), feat_b (N, dim_B)
    Output : fused  (N, dim_A + dim_B)
    """

    def __init__(self, dim_a: int, dim_b: int):
        super().__init__()
        self.dim_a  = dim_a
        self.dim_b  = dim_b
        self.out_dim = dim_a + dim_b

    def forward(self,
                feat_a: torch.Tensor,
                feat_b: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_a: (N, dim_A) – Visual Feature Vector A
            feat_b: (N, dim_B) – Semantic Feature Vector B
        Returns:
            fused: (N, dim_A + dim_B) – Concatenated fused vector
        """
        return torch.cat([feat_a, feat_b], dim=1)


# ════════════════════════════════════════════════════════════════════════════
# ── FUSION CLASSIFIER HEAD (Fully Connected MLP) ───────────────────────────
# ════════════════════════════════════════════════════════════════════════════

class FusionClassifierHead(nn.Module):
    """
    Fusion Classifier Head – FC MLP on top of the fused vector.

    Per diagram: "FUSION CLASSIFIER HEAD (Fully Connected Layer)"

    Architecture:
        fused_dim → 512 (BN + ReLU + Dropout)
                  → 256 (BN + ReLU + Dropout)
                  → n_classes (logits)

    Input  : (N, fused_dim)
    Output : (N, n_classes) – raw logits (pass through softmax for probs)
    """

    def __init__(self,
                 fused_dim: int,
                 n_classes: int,
                 hidden1: int = 512,
                 hidden2: int = 256,
                 dropout: float = 0.4):
        super().__init__()
        self.n_classes = n_classes
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, fused_dim) – fused feature vector
        Returns:
            logits: (N, n_classes)
        """
        return self.classifier(x)


# ════════════════════════════════════════════════════════════════════════════
# ── MULTIMODAL FUSION NETWORK (Full Model) ──────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════

class MultimodalFusionNetwork(nn.Module):
    """
    Complete multimodal late fusion network.

    Combines:
      - VisualBranch   (Branch 1: NAS CNN on 28×28 byte images)
      - SemanticBranch (Branch 2: ResNet50 on 3×40×100 SAM matrices)
      - LateFusionBridge (concatenation)
      - FusionClassifierHead (FC MLP → final class logits)

    Example:
        model = MultimodalFusionNetwork(n_classes=5)
        imgs  = torch.randn(4, 1, 28, 28)   # visual modality
        sams  = torch.randn(4, 3, 40, 100)  # semantic modality
        logits = model(imgs, sams)           # (4, 5)
    """

    def __init__(self,
                 n_classes: int = len(DEFAULT_CLASSES),
                 visual_C:  int = 32,
                 visual_layers: int = 6,
                 semantic_embed_dim: int = 2048,
                 fusion_hidden1: int = 512,
                 fusion_hidden2: int = 256,
                 dropout: float = 0.4):
        super().__init__()

        # ── Branch 1: Visual ────────────────────────────────────────────────
        self.visual_branch   = VisualBranch(C=visual_C, layers=visual_layers)
        dim_a = self.visual_branch.feature_dim

        # ── Branch 2: Semantic ───────────────────────────────────────────────
        self.semantic_branch = SemanticBranch(embed_dim=semantic_embed_dim)
        dim_b = self.semantic_branch.feature_dim

        # ── Late Fusion Bridge ──────────────────────────────────────────────
        self.fusion_bridge   = LateFusionBridge(dim_a, dim_b)
        fused_dim = self.fusion_bridge.out_dim

        # ── Fusion Classifier Head ───────────────────────────────────────────
        self.classifier_head = FusionClassifierHead(
            fused_dim=fused_dim,
            n_classes=n_classes,
            hidden1=fusion_hidden1,
            hidden2=fusion_hidden2,
            dropout=dropout
        )

        print(f"[MultimodalFusionNetwork] Initialised:")
        print(f"  Visual Branch dim    : {dim_a}")
        print(f"  Semantic Branch dim  : {dim_b}")
        print(f"  Fused dim            : {fused_dim}")
        print(f"  Output classes       : {n_classes}")

    def forward(self,
                images: torch.Tensor,
                sams: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass.

        Args:
            images : (N, 1, 28, 28) – greyscale byte images
            sams   : (N, 3, 40, 100) – SAM matrices
        Returns:
            logits : (N, n_classes) – raw class logits
        """
        # Branch 1: Visual feature extraction
        feat_a = self.visual_branch(images)          # (N, dim_A)

        # Branch 2: Semantic feature extraction
        feat_b = self.semantic_branch(sams)          # (N, dim_B)

        # Late Fusion Bridge: concatenate
        fused  = self.fusion_bridge(feat_a, feat_b)  # (N, dim_A + dim_B)

        # Fusion Classifier Head: classify
        logits = self.classifier_head(fused)         # (N, n_classes)

        return logits

    def extract_features(self,
                          images: torch.Tensor,
                          sams: torch.Tensor) -> Tuple[torch.Tensor,
                                                        torch.Tensor,
                                                        torch.Tensor]:
        """
        Extract intermediate features for analysis.

        Returns:
            feat_a : (N, dim_A)         – Visual Feature Vector A
            feat_b : (N, dim_B)         – Semantic Feature Vector B
            fused  : (N, dim_A + dim_B) – Fused Vector
        """
        feat_a = self.visual_branch(images)
        feat_b = self.semantic_branch(sams)
        fused  = self.fusion_bridge(feat_a, feat_b)
        return feat_a, feat_b, fused

    def freeze_visual_branch(self) -> None:
        """Freeze Branch 1 (Visual) – useful when only fine-tuning fusion head."""
        for p in self.visual_branch.parameters():
            p.requires_grad = False
        print("[MultimodalFusionNetwork] Visual branch FROZEN.")

    def freeze_semantic_branch(self) -> None:
        """Freeze Branch 2 (Semantic) – useful when only fine-tuning fusion head."""
        for p in self.semantic_branch.parameters():
            p.requires_grad = False
        print("[MultimodalFusionNetwork] Semantic branch FROZEN.")

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for end-to-end fine-tuning."""
        for p in self.parameters():
            p.requires_grad = True
        print("[MultimodalFusionNetwork] All parameters UNFROZEN.")

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable parameters per component."""
        def _count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            "visual_branch":   _count(self.visual_branch),
            "semantic_branch": _count(self.semantic_branch),
            "classifier_head": _count(self.classifier_head),
            "total":           _count(self),
        }


# ════════════════════════════════════════════════════════════════════════════
# ── IMAGE PIPELINE (PCAP Bytes → 28×28 Greyscale Image) ────────────────────
# ════════════════════════════════════════════════════════════════════════════

class ImagePipelineIntegration:
    """
    Converts raw session bytes (or a PCAP file) to a 28×28 uint8 numpy array.

    Mirrors the USTC-TK2016 pipeline:
      USTC-TK2016-master/3_Session2Png.py → getMatrixfrom_pcap()

    Usage:
        pipe = ImagePipelineIntegration()
        img  = pipe.bytes_to_image(session_bytes)   # (28, 28) uint8
        t    = pipe.bytes_to_tensor(session_bytes)  # (1, 28, 28) float32
    """

    def __init__(self, img_size: int = IMG_SIZE):
        self.img_size = img_size
        self.n_pixels = img_size * img_size  # 784

    def bytes_to_image(self, raw_bytes: bytes) -> np.ndarray:
        """
        Convert raw bytes to a (img_size, img_size) uint8 2-D array.

        Process:
        1. Hexlify bytes → hex string
        2. Parse each byte as int (0-255)
        3. Trim / pad to img_size × img_size values
        4. Reshape to (img_size, img_size)

        Matches 2_ProcessSession.ps1 (trim/pad to 784 bytes) +
                3_Session2Png.py (getMatrixfrom_pcap, width=28).
        """
        hex_str = binascii.hexlify(raw_bytes)
        pixel_vals = np.array(
            [int(hex_str[i:i+2], 16) for i in range(0, len(hex_str), 2)],
            dtype=np.uint8
        )
        # Trim or pad to n_pixels
        if len(pixel_vals) >= self.n_pixels:
            pixel_vals = pixel_vals[:self.n_pixels]
        else:
            pad = np.zeros(self.n_pixels - len(pixel_vals), dtype=np.uint8)
            pixel_vals = np.concatenate([pixel_vals, pad])

        return pixel_vals.reshape(self.img_size, self.img_size)

    def file_to_image(self, file_path: str) -> np.ndarray:
        """Read a session binary file and convert to 28×28 image."""
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        return self.bytes_to_image(raw_bytes)

    def bytes_to_tensor(self, raw_bytes: bytes) -> torch.Tensor:
        """
        Convert raw bytes to (1, img_size, img_size) float32 tensor.
        Adds channel dimension and normalises to [0, 1].
        """
        img = self.bytes_to_image(raw_bytes)  # (H, W) uint8
        return torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0

    def file_to_tensor(self, file_path: str) -> torch.Tensor:
        """Read session file → (1, 28, 28) float32 tensor."""
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        return self.bytes_to_tensor(raw_bytes)


# ════════════════════════════════════════════════════════════════════════════
# ── SAM PIPELINE (SplitCap Session → SAM Matrix) ───────────────────────────
# ════════════════════════════════════════════════════════════════════════════

class SAMPipelineIntegration:
    """
    Converts PCAP files or session binary files to SAM matrices.

    Integrates:
      - SplitCap-based session splitting (calls scapy as fallback)
      - smartdetector/dataset.py  → TrafficFlow / Packet construction
      - smartdetector/sam_matrix_construct.py → SAMConstructor

    Usage:
        pipe = SAMPipelineIntegration(embed_dir="path/to/embeddings")
        sam  = pipe.pcap_to_sam("traffic.pcap")   # (3, 40, 100) numpy
        t    = pipe.pcap_to_tensor("traffic.pcap") # (3, 40, 100) float32 tensor
    """

    def __init__(self,
                 embed_dir: Optional[str] = None,
                 k: int = SAM_K,
                 b: int = SAM_B):
        self.k = k
        self.b = b
        self._constructor: Optional[SAMConstructor] = None
        self._embed_dir   = embed_dir

        if embed_dir and os.path.isdir(embed_dir):
            self._load_constructor(embed_dir)

    def _load_constructor(self, embed_dir: str) -> None:
        """Load embedding dictionaries and initialise SAMConstructor."""
        try:
            Dz, Da = load_embedding_dicts(embed_dir)
            self._constructor = SAMConstructor(Dz, Da, k=self.k, b=self.b)
            print(f"[SAMPipeline] Loaded embedding dicts from: {embed_dir}")
        except Exception as e:
            print(f"[SAMPipeline][WARN] Could not load embedding dicts: {e}")
            self._constructor = None

    def _get_or_create_constructor(self,
                                   flows: List) -> SAMConstructor:
        """
        Return existing SAMConstructor or build a temporary one from flows.
        If no pre-built dicts exist, trains Word2Vec on the supplied flows.
        """
        if self._constructor is not None:
            return self._constructor

        print("[SAMPipeline] No embedding dicts found – "
              "training on current flows (may be slow) …")
        Dz, Da = train_embedding_dictionaries(
            flows, embedding_dim=self.b, epochs=10
        )
        constructor = SAMConstructor(Dz, Da, k=self.k, b=self.b)
        # Cache for subsequent calls
        self._constructor = constructor
        return constructor

    def flows_to_sam(self, flows: List) -> np.ndarray:
        """
        Convert a list of TrafficFlow objects to SAM batch.

        Returns:
            sams: (N, 3, K, B) numpy array
        """
        constructor = self._get_or_create_constructor(flows)
        return constructor.batch_flows_to_sam(flows, verbose=False)

    def pcap_to_flows(self, pcap_path: str,
                      class_name: str = "Unknown") -> List:
        """
        Parse a PCAP file into TrafficFlow objects using scapy.
        Requires: pip install scapy
        """
        try:
            from dataset import load_flows_from_pcap
        except ImportError:
            from smartdetector.dataset import load_flows_from_pcap  # type: ignore

        flows = load_flows_from_pcap(pcap_path, class_name)
        return flows

    def pcap_to_sam(self, pcap_path: str,
                    class_name: str = "Unknown") -> np.ndarray:
        """
        End-to-end PCAP → SAM conversion.

        Returns:
            sams: (N, 3, K, B) numpy array  (N = number of flows in PCAP)
        """
        flows = self.pcap_to_flows(pcap_path, class_name)
        if not flows:
            # Return a single zero-padded SAM
            return np.zeros((1, SAM_C, self.k, self.b), dtype=np.float32)
        return self.flows_to_sam(flows)

    def pcap_to_tensor(self, pcap_path: str,
                       class_name: str = "Unknown") -> torch.Tensor:
        """
        End-to-end PCAP → SAM tensor.

        Returns:
            sams_tensor: (N, 3, K, B) float32 torch.Tensor
        """
        sams = self.pcap_to_sam(pcap_path, class_name)
        return torch.tensor(sams, dtype=torch.float32)

    def session_bytes_to_sam(self, raw_bytes: bytes) -> np.ndarray:
        """
        Convert raw session bytes (SplitCap output) to a SAM via scapy.
        Falls back to a zero-padded SAM if parsing fails.
        """
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pcap",
                                             delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            sam = self.pcap_to_sam(tmp_path)
            os.unlink(tmp_path)
            return sam
        except Exception as e:
            print(f"[SAMPipeline][WARN] session_bytes_to_sam failed: {e}")
            return np.zeros((1, SAM_C, self.k, self.b), dtype=np.float32)


# ════════════════════════════════════════════════════════════════════════════
# ── MULTIMODAL DATASET ──────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════

class MultimodalDataset(Dataset):
    """
    Dataset that pairs (grayscale image, SAM matrix) with a class label.

    Can be constructed from:
      a) numpy arrays directly (for programmatic use)
      b) a directory of session binary files (via class methods)

    Args:
        images : (N, 1, H, W) float32 ndarray  – Visual modality (Modality 1)
        sams   : (N, 3, K, B) float32 ndarray  – Semantic modality (Modality 2)
        labels : (N,)          int64  ndarray  – Class indices

    Example (from numpy):
        ds = MultimodalDataset(images, sams, labels)
        dl = DataLoader(ds, batch_size=32, shuffle=True)
        for img_batch, sam_batch, lbl_batch in dl:
            ...
    """

    def __init__(self,
                 images:  np.ndarray,
                 sams:    np.ndarray,
                 labels:  np.ndarray,
                 class_names: Optional[List[str]] = None):
        assert len(images) == len(sams) == len(labels), \
            "images, sams, labels must have the same first dimension."

        self.images      = torch.tensor(images, dtype=torch.float32)
        self.sams        = torch.tensor(sams,   dtype=torch.float32)
        self.labels      = torch.tensor(labels, dtype=torch.long)
        self.class_names = class_names or DEFAULT_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.sams[idx], self.labels[idx]

    @classmethod
    def from_session_directory(cls,
                                session_dir: str,
                                embed_dir: Optional[str] = None,
                                class_names: Optional[List[str]] = None,
                                max_per_class: int = 2000
                                ) -> "MultimodalDataset":
        """
        Build dataset from a directory structured as:
            session_dir/
                ClassName1/
                    session_file_1.pcap
                    session_file_2.pcap
                ClassName2/
                    ...

        Each session binary file is processed by both pipelines to produce
        a (28×28 image, 3×40×100 SAM) pair.

        Args:
            session_dir   : Root directory of SplitCap session output
            embed_dir     : Path to pre-built SAM embedding dictionaries
            class_names   : Override class list (default: inferred from subdirs)
            max_per_class : Max samples per class
        """
        img_pipe = ImagePipelineIntegration()
        sam_pipe = SAMPipelineIntegration(embed_dir=embed_dir)

        session_root = Path(session_dir)
        if class_names is None:
            class_names = sorted([
                d.name for d in session_root.iterdir() if d.is_dir()
            ])
        class_to_idx = {c: i for i, c in enumerate(class_names)}

        all_images = []
        all_sams   = []
        all_labels = []

        for cls_name in class_names:
            cls_dir = session_root / cls_name
            if not cls_dir.exists():
                print(f"[Dataset][WARN] Class dir not found: {cls_dir}")
                continue

            # Collect all binary session files (.pcap / no extension)
            files = list(cls_dir.glob("*.pcap")) + \
                    list(cls_dir.glob("*")) 
            files = [f for f in files if f.is_file()][:max_per_class]

            print(f"  [{cls_name}] Processing {len(files)} session files …")
            cls_idx = class_to_idx.get(cls_name, 0)

            for f_path in files:
                try:
                    raw_bytes = f_path.read_bytes()
                    # Visual modality
                    img = img_pipe.bytes_to_image(raw_bytes)  # (28,28) uint8
                    img_t = (img.astype(np.float32) / 255.0)[np.newaxis, ...]
                    # Semantic modality: parse PCAP → flows → SAM
                    if f_path.suffix.lower() == ".pcap":
                        sam_batch = sam_pipe.pcap_to_sam(str(f_path), cls_name)
                        # Take the first flow's SAM
                        sam = sam_batch[0] if len(sam_batch) > 0 else \
                              np.zeros((SAM_C, SAM_K, SAM_B), dtype=np.float32)
                    else:
                        # Binary session file – treat bytes as image only,
                        # fill SAM with zeros (no packet metadata available)
                        sam = np.zeros((SAM_C, SAM_K, SAM_B), dtype=np.float32)

                    all_images.append(img_t)
                    all_sams.append(sam)
                    all_labels.append(cls_idx)
                except Exception as e:
                    print(f"  [WARN] Skipping {f_path.name}: {e}")
                    continue

        if not all_images:
            raise RuntimeError(
                f"No valid session files found in '{session_dir}'."
            )

        images_arr = np.stack(all_images, axis=0)   # (N, 1, 28, 28)
        sams_arr   = np.stack(all_sams,   axis=0)   # (N, 3, K, B)
        labels_arr = np.array(all_labels,  dtype=np.int64)

        print(f"[Dataset] Built: {len(labels_arr)} samples, "
              f"{len(class_names)} classes.")
        return cls(images_arr, sams_arr, labels_arr, class_names)

    @classmethod
    def generate_synthetic(cls,
                            n_samples: int = 200,
                            n_classes: int = 5,
                            seed: int = DEFAULT_SEED) -> "MultimodalDataset":
        """
        Generate a synthetic dataset for testing (no real data required).
        Produces random images and SAMs with balanced class labels.
        """
        rng = np.random.default_rng(seed)
        images = rng.random((n_samples, 1, IMG_SIZE, IMG_SIZE)).astype(np.float32)
        sams   = rng.random((n_samples, SAM_C, SAM_K, SAM_B)).astype(np.float32)
        labels = rng.integers(0, n_classes, n_samples, dtype=np.int64)
        names  = DEFAULT_CLASSES[:n_classes]
        return cls(images, sams, labels, names)


# ════════════════════════════════════════════════════════════════════════════
# ── MULTIMODAL TRAINER ──────────────────────────────────────────════════════
# ════════════════════════════════════════════════════════════════════════════

class MultimodalTrainer:
    """
    End-to-end training orchestration for MultimodalFusionNetwork.

    Supports three training modes:
      1. 'full'         – Train all parameters end-to-end
      2. 'fusion_only'  – Freeze both branches; only train FusionClassifierHead
      3. 'finetune'     – Load pre-trained branch weights; fine-tune all

    Usage:
        trainer = MultimodalTrainer(model, device='cuda')
        trainer.load_visual_branch("path/to/cil_backbone.pth")
        trainer.load_semantic_branch("path/to/encoder_best.pt")
        history = trainer.train(train_loader, val_loader, epochs=50)
        trainer.save("checkpoints/multimodal_best.pth")
    """

    def __init__(self,
                 model: MultimodalFusionNetwork,
                 device: Optional[str] = None,
                 lr: float = 1e-3,
                 weight_decay: float = 1e-4):
        self.device = torch.device(
            device if device else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.weight_decay = weight_decay
        self.history: List[Dict] = []

    def load_visual_branch(self,
                            checkpoint_path: str,
                            key: str = "backbone") -> None:
        """
        Load pre-trained CIL backbone weights into VisualBranch.

        Supports:
          - CIL checkpoint format: {"backbone": state_dict, ...}
          - Raw state dict (just the backbone weights)

        Args:
            checkpoint_path : .pth checkpoint file path
            key             : Key in checkpoint dict for backbone weights
        """
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(ckpt, dict):
            state = ckpt.get(key, ckpt.get("model", ckpt.get("state_dict", ckpt)))
        else:
            state = ckpt

        # Try to load backbone weights into visual_branch.backbone
        missing, unexpected = self.model.visual_branch.backbone.load_state_dict(
            state, strict=False
        )
        print(f"[Trainer] Visual branch loaded from: {checkpoint_path}")
        if missing:
            print(f"  Missing keys ({len(missing)}): {missing[:5]}…")
        if unexpected:
            print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}…")

    def load_semantic_branch(self,
                              checkpoint_path: str,
                              key: str = "encoder") -> None:
        """
        Load pre-trained SmartDetector ResNet50 weights into SemanticBranch.

        Supports:
          - SmartDetector pretrain.py format: {"encoder": state_dict, ...}
          - Raw state dict

        Args:
            checkpoint_path : .pt/.pth checkpoint file path
            key             : Key in checkpoint dict for encoder weights
        """
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(ckpt, dict):
            state = ckpt.get(key, ckpt.get("model", ckpt.get("state_dict", ckpt)))
        else:
            state = ckpt

        missing, unexpected = self.model.semantic_branch.encoder.load_state_dict(
            state, strict=False
        )
        print(f"[Trainer] Semantic branch loaded from: {checkpoint_path}")
        if missing:
            print(f"  Missing keys ({len(missing)}): {missing[:5]}…")
        if unexpected:
            print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}…")

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build Adam optimizer for currently trainable parameters."""
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.Adam(trainable, lr=self.lr,
                                weight_decay=self.weight_decay)

    def _build_scheduler(self,
                          optimizer: torch.optim.Optimizer,
                          epochs: int):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )

    def train_epoch(self,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer) -> float:
        """Run one training epoch; return mean cross-entropy loss."""
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        for images, sams, labels in loader:
            images = images.to(self.device)
            sams   = sams.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images, sams)
            loss   = self.criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate on a DataLoader; return accuracy and loss."""
        self.model.eval()
        total_loss   = 0.0
        total_correct = 0
        total_samples = 0

        for images, sams, labels in loader:
            images = images.to(self.device)
            sams   = sams.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images, sams)
            loss   = self.criterion(logits, labels)

            preds  = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += len(labels)
            total_loss    += loss.item()

        n_batches = len(loader)
        return {
            "loss":     total_loss / max(n_batches, 1),
            "accuracy": total_correct / max(total_samples, 1) * 100.0,
        }

    def train(self,
              train_loader: DataLoader,
              val_loader:   Optional[DataLoader] = None,
              epochs: int = 50,
              mode: str = "full",
              save_dir: str = str(_ROOT / "checkpoints"),
              save_best: bool = True) -> List[Dict]:
        """
        Full training loop.

        Args:
            train_loader : Training DataLoader
            val_loader   : Validation DataLoader (optional)
            epochs       : Number of epochs
            mode         : 'full' | 'fusion_only' | 'finetune'
                          - 'full'        → train all parameters
                          - 'fusion_only' → freeze branches, train head only
                          - 'finetune'    → unfreeze everything after warm-up
            save_dir     : Directory to save model checkpoints
            save_best    : Whether to save the best validation checkpoint

        Returns:
            history: list of per-epoch metric dicts
        """
        os.makedirs(save_dir, exist_ok=True)

        # ── Configure training mode ────────────────────────────────────────
        if mode == "fusion_only":
            self.model.freeze_visual_branch()
            self.model.freeze_semantic_branch()
            print("[Trainer] Mode: FUSION HEAD ONLY (branches frozen)")
        elif mode == "full":
            self.model.unfreeze_all()
            print("[Trainer] Mode: FULL END-TO-END")
        elif mode == "finetune":
            # Warm-up: first 10 epochs train only fusion head
            self.model.freeze_visual_branch()
            self.model.freeze_semantic_branch()
            print("[Trainer] Mode: FINETUNE (warm-up with frozen branches)")
        else:
            raise ValueError(f"Unknown mode: '{mode}'. "
                             "Choose from 'full', 'fusion_only', 'finetune'.")

        # Parameter count
        param_counts = self.model.count_parameters()
        print(f"[Trainer] Trainable parameters: {param_counts['total']:,}")

        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer, epochs)
        best_val_acc = 0.0

        print(f"\n[Trainer] Training for {epochs} epochs …\n")
        for epoch in range(1, epochs + 1):

            # Finetune mode: unfreeze branches after warm-up (epoch 10)
            if mode == "finetune" and epoch == 11:
                self.model.unfreeze_all()
                optimizer = self._build_optimizer()
                scheduler = self._build_scheduler(optimizer, epochs - 10)
                print(f"  [Epoch {epoch}] Unfreezing all branches for full fine-tune.")

            t0         = time.time()
            train_loss = self.train_epoch(train_loader, optimizer)
            scheduler.step()
            dt         = time.time() - t0

            entry = {
                "epoch":      epoch,
                "train_loss": train_loss,
                "lr":         scheduler.get_last_lr()[0],
                "time_s":     round(dt, 2),
            }

            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                entry.update({
                    "val_loss": val_metrics["loss"],
                    "val_acc":  val_metrics["accuracy"],
                })

                if val_metrics["accuracy"] > best_val_acc:
                    best_val_acc = val_metrics["accuracy"]
                    self.save(os.path.join(save_dir, "multimodal_best.pth"))
                    print(f"  [Epoch {epoch:>3}/{epochs}] "
                          f"Train={train_loss:.4f} | "
                          f"Val={val_metrics['loss']:.4f}, "
                          f"Acc={val_metrics['accuracy']:.2f}% (Best!) "
                          f"[{dt:.1f}s]")
                else:
                    print(f"  [Epoch {epoch:>3}/{epochs}] "
                          f"Train={train_loss:.4f} | "
                          f"Val={val_metrics['loss']:.4f}, "
                          f"Acc={val_metrics['accuracy']:.2f}% "
                          f"[{dt:.1f}s]")
            else:
                if epoch % 10 == 0 or epoch == 1:
                    print(f"  [Epoch {epoch:>3}/{epochs}] "
                          f"Train={train_loss:.4f} [{dt:.1f}s] lr={entry['lr']:.2e}")

            self.history.append(entry)

        print(f"\n[Trainer] Training complete. Best Val Acc: {best_val_acc:.2f}%")
        self.save(os.path.join(save_dir, "multimodal_final.pth"))
        self._save_history(os.path.join(save_dir, "multimodal_history.json"))
        return self.history

    def save(self, path: str) -> None:
        """Save full model weights."""
        torch.save(self.model.state_dict(), path)
        print(f"[Trainer] Model saved → {path}")

    def load(self, path: str) -> None:
        """Load full model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"[Trainer] Model loaded ← {path}")

    def _save_history(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.history, fh, indent=2)


# ════════════════════════════════════════════════════════════════════════════
# ── COMMAND LINE INTERFACE (Testing / Training) ────────────────────────────
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Multimodal Late Fusion Network")
    parser.add_argument("--mode", type=str,
                        choices=["test", "train", "train_fusion"],
                        default="test",
                        help="Mode of operation")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--visual_weights", type=str,
                        default=str(_ROOT / "checkpoints" / "base_backbone_T2.pth"),
                        help="Pre-trained CIL PDARTS backbone")
    parser.add_argument("--semantic_weights", type=str,
                        default=str(_ROOT / "checkpoints" / "encoder_best.pt"),
                        help="Pre-trained SmartDetector ResNet50 encoder")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to root dataset directory containing class subfolders (e.g., nonvpn_chat, vpn_chat).")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Multimodal Late Fusion Network ===")
    print(f"Device: {device}")

    # Initialize model
    model = MultimodalFusionNetwork(n_classes=len(DEFAULT_CLASSES)).to(device)

    if args.mode == "test":
        print("\n[MODE] Smoke test with random synthetic data")
        
        # Test 1: Generate synthetic Dataloader
        print("\n--- Test 1. Data Pipeline ---")
        ds = MultimodalDataset.generate_synthetic(n_samples=8)
        dl = DataLoader(ds, batch_size=4)
        imgs, sams, labels = next(iter(dl))
        print(f"Images : {imgs.shape}  [Modality 1: visual]")
        print(f"SAMs   : {sams.shape}  [Modality 2: semantic]")
        print(f"Labels : {labels.shape}")

        # Test 2: Model Forward pass
        print("\n--- Test 2. Forward Pass ---")
        logits = model(imgs.to(device), sams.to(device))
        print(f"Output Logits: {logits.shape}  (Expected: 4, 5)")
        
        probs = F.softmax(logits, dim=1)
        print("Class Probabilities (Random network):")
        for i in range(4):
            print(f"  Flow {i}: {probs[i].detach().cpu().numpy().round(3)}")

        print("\nSmoke test passed successfully!")

    elif args.mode in ["train", "train_fusion"]:
        print(f"\n[MODE] {args.mode.upper()}")
        trainer = MultimodalTrainer(model, device=device)
        
        # Load independent branch weights if provided
        if os.path.exists(args.visual_weights):
            trainer.load_visual_branch(args.visual_weights)
        else:
            print(f"[WARN] Visual weights not found: {args.visual_weights}")
            
        if os.path.exists(args.semantic_weights):
            trainer.load_semantic_branch(args.semantic_weights)
        else:
            print(f"[WARN] Semantic weights not found: {args.semantic_weights}")

        # Dataset Loading
        if args.data_dir and os.path.isdir(args.data_dir):
            print(f"\n[INFO] Loading actual dataset from {args.data_dir}...")
            # Automatically scans the directory and builds Image & SAM for each pcap
            full_dataset = MultimodalDataset.from_session_directory(
                session_dir=args.data_dir,
                class_names=DEFAULT_CLASSES # Ensure it matches the model's expected classes
            )
            
            # Simple 80/20 train/val split
            total_size = len(full_dataset)
            train_size = int(0.8 * total_size)
            val_size = total_size - train_size
            
            ds_train, ds_val = torch.utils.data.random_split(
                full_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(42)
            )
            print(f"[INFO] Split dataset: {train_size} training, {val_size} validation samples.")
            
        else:
            print("\n[WARN] No --data_dir provided. Generating small synthetic dataset for training demo.")
            ds_train = MultimodalDataset.generate_synthetic(n_samples=256)
            ds_val   = MultimodalDataset.generate_synthetic(n_samples=64)
        
        train_loader = DataLoader(ds_train, batch_size=32, shuffle=True)
        val_loader   = DataLoader(ds_val, batch_size=32)

        train_mode = "fusion_only" if args.mode == "train_fusion" else "finetune"
        trainer.train(train_loader, val_loader, epochs=5, mode=train_mode)

if __name__ == "__main__":
    main()
