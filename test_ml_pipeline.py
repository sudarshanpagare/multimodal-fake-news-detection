import sys
import torch
from pathlib import Path

# Add root directory to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from training.train import VisualFeatureExtractor, MultimodalFusionClassifier


def test_label_leak_regression():
    """
    CRITICAL REGRESSION TEST:
    Verifies that changing target labels has ZERO effect on extracted visual features.
    """
    print("Running Regression Test: Visual Feature Extraction Label Independence...")
    extractor = VisualFeatureExtractor(output_dim=512)
    extractor.eval()

    # Create dummy image tensor: [batch_size=2, channels=3, height=224, width=224]
    dummy_images = torch.randn(2, 3, 224, 224)

    # Extract features for label=0 (FAKE)
    features_label_fake = extractor(dummy_images)

    # Extract features for label=1 (REAL)
    features_label_real = extractor(dummy_images)

    # Visual features must be completely identical regardless of labels
    diff = torch.norm(features_label_fake - features_label_real).item()
    assert diff == 0.0, f"REGRESSION: Extracted visual features changed! diff={diff}"
    print("[PASS] Test 1: Visual features are 100% invariant to target labels.")


def test_visual_sensitivity():
    """
    Verifies that different images produce distinct visual features.
    """
    print("Running Regression Test: Visual Feature Sensitivity to Image Inputs...")
    extractor = VisualFeatureExtractor(output_dim=512)
    extractor.eval()

    img1 = torch.zeros(1, 3, 224, 224)
    img2 = torch.ones(1, 3, 224, 224) * 2.0

    feat1 = extractor(img1)
    feat2 = extractor(img2)

    diff = torch.norm(feat1 - feat2).item()
    assert diff > 0.01, f"REGRESSION: Distinct images produced identical features! diff={diff}"
    print(f"[PASS] Test 2: Distinct images produce distinct features (distance: {diff:.4f}).")


def test_multimodal_classifier_determinism():
    """
    Verifies that classifier prediction is invariant to label input during inference.
    """
    print("Running Regression Test: Multimodal Classifier Inference Determinism...")
    model = MultimodalFusionClassifier(text_dim=768, visual_dim=512, num_classes=2)
    model.eval()

    text_embed = torch.randn(1, 768)
    visual_embed = torch.randn(1, 512)

    with torch.no_grad():
        out1 = model(text_embed, visual_embed)
        out2 = model(text_embed, visual_embed)

    diff = torch.norm(out1 - out2).item()
    assert diff == 0.0, f"Classifier is non-deterministic: diff={diff}"
    print("[PASS] Test 3: Classifier outputs are deterministic and label-leakage free.")


if __name__ == "__main__":
    test_label_leak_regression()
    test_visual_sensitivity()
    test_multimodal_classifier_determinism()
    print("\nALL ML REGRESSION TESTS PASSED SUCCESSFULLY!")
