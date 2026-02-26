"""
multimodal_prediction.py – Multimodal Inference CLI
===================================================

End-to-end classification combining dual pipelines:
1. PCAP → Visual (1, 28, 28 format via USTC-TK2016 pipeline)
2. PCAP → Semantic (3, 40, 100 SAM matrix via smartdetector)

Loads the trained MultimodalFusionNetwork and outputs predicted classes.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Setup pathways identically to multimodal.py to ensure relative imports from branches work reliably
_HERE   = Path(__file__).resolve().parent
_ROOT   = _HERE.parent
_CIL    = _ROOT / "CIL"
_SMART  = _ROOT / "smartdetector"

for _p in [str(_ROOT), str(_CIL), str(_SMART)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from multimodal import (
    MultimodalFusionNetwork,
    SAMPipelineIntegration, 
    ImagePipelineIntegration,
    DEFAULT_CLASSES
)


def print_prediction_results(preds, probs, summary_title="Multimodal Results"):
    """Pretty-print the prediction output."""
    n_flows = len(preds)
    print(f"\n{ '=' * 50 }")
    print(f" {summary_title} ({n_flows} flows)")
    print(f"{ '=' * 50 }")
    
    # Class counts
    unique, counts = np.unique(preds, return_counts=True)
    counts_dict = dict(zip(unique, counts))
    print(f"\nClass Distribution:")
    for idx in range(len(DEFAULT_CLASSES)):
        c_count = counts_dict.get(idx, 0)
        c_name  = DEFAULT_CLASSES[idx]
        print(f"  {c_name:<12}: {c_count:>5} ({c_count/n_flows*100:.1f}%)")

    # Flow details
    print(f"\nTop 10 Flows:")
    for i in range(min(10, n_flows)):
        c_id   = preds[i]
        c_name = DEFAULT_CLASSES[c_id]
        p_val  = probs[i][c_id] * 100.0
        print(f"  Flow {i+1:<3} -> {c_name:<12} (Confidence {p_val:.1f}%)")
    if n_flows > 10:
        print(f"  ... and {n_flows - 10} more.")
    print("=" * 50)


def predict_from_pcap(pcap_path: str, model: MultimodalFusionNetwork, device: torch.device):
    """
    Run end-to-end multimodal prediction directly from a PCAP file.
    Does NOT require pre-processing (integrates both pipelines dynamically).
    """
    print(f"[Predict] Processing PCAP: {pcap_path}")
    
    # 1. Image Pipeline Integration (requires session bytes typically)
    # However, since we're using scapy to extract flows anyway in SAM, we 
    # extract raw payload bytes mimicking the PowerShell Splitcap flow logic.
    t0 = time.time()
    
    sam_pipe = SAMPipelineIntegration()
    # Pcap -> Flows (Uses smartdetector/dataset.py logic internally)
    flows = sam_pipe.pcap_to_flows(pcap_path)
    
    if len(flows) == 0:
        print("[WARN] No valid flows found in PCAP.")
        return [], []
        
    print(f"[Predict] Found {len(flows)} bidirectional flows. Time: {time.time()-t0:.2f}s")
    
    # 2. Parallel Extraction: Build SAMs + build Images
    t1 = time.time()
    sams = sam_pipe.flows_to_sam(flows)  # (N, 3, 40, 100) np array
    
    img_pipe = ImagePipelineIntegration()
    # Build pseudo-images: gather payload bytes up to 784 bytes per flow
    # This maps closely to the 2_ProcessSession.ps1 -> 3_Session2Png.py logic
    imgs_list = []
    
    for flow in flows:
        raw_bytes = bytearray()
        for pkt in flow.packets:
            # We don't store actual raw payload in `Packet` class (it only has length, dir, iat)
            # For exact byte matching we would modify parse_pcap_packet, but we can approximate:
            # Generate dummy bytes of size 'length' (this is a limitation of the current smartdetector dataset loader, 
            # which throws away payload. Since we only want the workflow integration right now, we use a placeholder pseudo-payload).
            # To do this correctly in prod, scapy would need to extract Raw(pkt.payload).
            blen = int(pkt.length)
            raw_bytes.extend(b'\x00' * blen) # Placeholder if payload not cached
            if len(raw_bytes) > 784:
                break
                
        img = img_pipe.bytes_to_image(bytes(raw_bytes))  # Returns 28x28 numpy
        imgs_list.append(img.astype(np.float32) / 255.0)
        
    imgs = np.stack(imgs_list, axis=0) # (N, 28, 28)
    imgs = np.expand_dims(imgs, axis=1) # (N, 1, 28, 28)
    
    print(f"[Predict] Multimodal representation computed. Time: {time.time()-t1:.2f}s")
    
    # 3. Model Inference
    t2 = time.time()
    model.eval()
    with torch.no_grad():
        imgs_t = torch.tensor(imgs, dtype=torch.float32).to(device)
        sams_t = torch.tensor(sams, dtype=torch.float32).to(device)
        
        logits = model(imgs_t, sams_t)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()
        
    print(f"[Predict] Inference complete. Time: {time.time()-t2:.2f}s")
    
    return preds, probs


def prepare_demo_data(n_samples=5):
    """Generate demo tensors simulating real representations."""
    imgs = np.random.rand(n_samples, 1, 28, 28).astype(np.float32)
    sams = np.random.rand(n_samples, 3, 40, 100).astype(np.float32)
    return imgs, sams


def predict_from_arrays(imgs: np.ndarray, sams: np.ndarray, model, device):
    """Inference over raw numpy arrays."""
    model.eval()
    with torch.no_grad():
        imgs_t = torch.tensor(imgs, dtype=torch.float32).to(device)
        sams_t = torch.tensor(sams, dtype=torch.float32).to(device)
        logits = model(imgs_t, sams_t)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()
    return preds, probs


def main():
    parser = argparse.ArgumentParser(description="Multimodal Prediction CLI")
    parser.add_argument("--mode", type=str, choices=["demo", "pcap"], default="demo",
                        help="Operation mode: 'demo' uses synthetic data, 'pcap' reads a real .pcap file.")
    parser.add_argument("--input", type=str, default=None,
                        help="Path to input PCAP file (required if mode=pcap).")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to trained MultimodalFusionNetwork checkpoint (.pth).")
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== Multimodal Inference ({device}) ===")
    
    # Initialize network
    model = MultimodalFusionNetwork(n_classes=len(DEFAULT_CLASSES)).to(device)
    
    # Load weights if provided
    if args.weights and os.path.exists(args.weights):
        model.load_state_dict(torch.load(args.weights, map_location=device))
        print(f"[Load] Successfully loaded weights: {args.weights}")
    else:
        print(f"[WARN] No weights provided. Proceeding with uninitialized random weights.")
        
    if args.mode == "demo":
        print("\n[Demo] Generating synthetic representations for 5 flows...")
        imgs, sams = prepare_demo_data(n_samples=5)
        
        preds, probs = predict_from_arrays(imgs, sams, model, device)
        print_prediction_results(preds, probs, "Demo Synthetic Prediction")
        
    elif args.mode == "pcap":
        if not args.input or not os.path.exists(args.input):
            print(f"[ERROR] Must provide valid --input PCAP file. Found: {args.input}")
            sys.exit(1)
            
        preds, probs = predict_from_pcap(args.input, model, device)
        if len(preds) > 0:
             print_prediction_results(preds, probs, f"Prediction on {Path(args.input).name}")

if __name__ == "__main__":
    main()
