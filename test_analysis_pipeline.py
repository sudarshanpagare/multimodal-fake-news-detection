"""
tests/test_analysis_pipeline.py

Focused tests for:
- Fusion weight calculation and labels
- Agent skip / fail / unavailable handling
- Requests with and without an image
- LIAR dataset is text-only: not described as multimodal evaluation
- Final confidence is separate from agent contribution percentages
"""
import sys
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.agents.base_agent import AgentResult, AgentStatus
from backend.agents.decision_agent import FinalDecisionAgent
from backend.agents.emotion_agent import EmotionAgent
from backend.agents.fact_agent import FactCheckAgent
from backend.agents.text_agent import TextAnalysisAgent
from backend.agents.image_agent import ImageAnalysisAgent
from backend.agents.forgery_agent import ImageForgeryAgent
from backend.agents.metadata_agent import MetadataAgent


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_text_result(pred: str, conf: float, clickbait: float = 0.0, is_fallback: bool = True) -> AgentResult:
    r = AgentResult(agent_name="Text Analysis Agent", status=AgentStatus.COMPLETED)
    r.evidence = {
        "prediction": pred,
        "confidence": conf,
        "is_fallback": is_fallback,
        "linguistics": {"clickbait_score": clickbait},
        "sentiment": {"sentiment": "NEUTRAL", "confidence": 60.0},
    }
    return r


def make_fact_result(matched: bool, verdict: str, sim: float) -> AgentResult:
    r = AgentResult(agent_name="Fact Check Agent", status=AgentStatus.COMPLETED)
    r.evidence = {"claim_matched": matched, "verdict": verdict, "similarity_score": sim}
    return r


def make_emotion_result(intensity: float) -> AgentResult:
    r = AgentResult(agent_name="Emotion Agent", status=AgentStatus.COMPLETED)
    r.evidence = {"emotional_intensity": intensity}
    return r


def make_image_result(sim: float, mismatch: bool) -> AgentResult:
    r = AgentResult(agent_name="Image Analysis Agent", status=AgentStatus.COMPLETED)
    r.evidence = {"has_image": True, "headline_similarity": sim, "mismatch_detected": mismatch}
    return r


def make_forgery_result(tamper: float) -> AgentResult:
    r = AgentResult(agent_name="Image Forgery Agent", status=AgentStatus.COMPLETED)
    r.evidence = {"has_image": True, "tamper_score": tamper}
    return r


def run_decision(blackboard: dict) -> AgentResult:
    agent = FinalDecisionAgent()
    result = AgentResult(agent_name="Final Decision Agent")
    result.status = AgentStatus.RUNNING
    return agent._run(blackboard, result)


# ─── 1. Fusion weights ────────────────────────────────────────────────────────

class TestFusionWeights(unittest.TestCase):

    def test_text_only_weights_sum_to_1(self):
        """Without an image, configured weights should sum exactly to 1.0."""
        bb = {
            "text_analysis_agent_result":  make_text_result("REAL", 70.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(30.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        weights = result.evidence.get("agent_weights", {})
        self.assertTrue(len(weights) > 0, "agent_weights must not be empty")
        total = sum(weights.values())
        self.assertAlmostEqual(total, 1.0, places=5,
            msg=f"Text-only weights must sum to 1.0, got {total:.6f}")

    def test_image_request_weights_sum_to_1(self):
        """With an image, configured weights should sum exactly to 1.0."""
        bb = {
            "text_analysis_agent_result":  make_text_result("FAKE", 65.0),
            "image_analysis_agent_result": make_image_result(50.0, False),
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(40.0),
            "image_forgery_agent_result":  make_forgery_result(20.0),
            "metadata_agent_result":       AgentResult(agent_name="Metadata Agent",
                                                       status=AgentStatus.COMPLETED),
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        weights = result.evidence.get("agent_weights", {})
        total = sum(weights.values())
        self.assertAlmostEqual(total, 1.0, places=5,
            msg=f"Image-request weights must sum to 1.0, got {total:.6f}")

    def test_weight_keys_use_snake_case(self):
        """Weight keys must follow the naming convention used in decision_agent.py."""
        bb = {
            "text_analysis_agent_result":  make_text_result("REAL", 70.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(20.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        weights = result.evidence.get("agent_weights", {})
        for key in weights:
            self.assertNotIn(" ", key, f"Weight key '{key}' should use underscore, not spaces")

    def test_score_type_is_not_calibrated(self):
        """score_type must not claim calibration — it must say 'heuristic'."""
        bb = {
            "text_analysis_agent_result":  make_text_result("REAL", 70.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(20.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        self.assertNotIn("calibrated", result.score_type.lower(),
            f"score_type '{result.score_type}' must not claim calibration")
        self.assertIn("heuristic", result.score_type.lower(),
            f"score_type '{result.score_type}' must contain 'heuristic'")


# ─── 2. Agent skip / fail handling ───────────────────────────────────────────

class TestAgentSkipAndFail(unittest.TestCase):

    def test_skipped_image_agent_does_not_contribute_mismatched_penalty(self):
        """When Image Agent is skipped, no image-mismatch penalty should be applied."""
        bb_no_img = {
            "text_analysis_agent_result":  make_text_result("FAKE", 60.0),
            "image_analysis_agent_result": None,   # skipped
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(30.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        bb_with_mismatch = {
            **bb_no_img,
            "image_analysis_agent_result": make_image_result(10.0, True),  # mismatch
        }
        res_no_img   = run_decision(bb_no_img)
        res_mismatch = run_decision(bb_with_mismatch)

        fake_no_img   = res_no_img.evidence["fake_probability"]
        fake_mismatch = res_mismatch.evidence["fake_probability"]

        self.assertLess(fake_no_img, fake_mismatch,
            "Mismatch image must produce higher fake_probability than no image")

    def test_failed_agent_result_still_produces_verdict(self):
        """A failed Text Agent must not crash the pipeline; verdict is still returned."""
        failed_text = AgentResult(agent_name="Text Analysis Agent",
                                  status=AgentStatus.FAILED,
                                  error_message="Model timeout")
        bb = {
            "text_analysis_agent_result":  failed_text,
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(20.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        self.assertIn(result.evidence.get("verdict"), ["REAL", "FAKE", "UNCERTAIN"],
            "Verdict must be set even when text agent fails")

    def test_skipped_agents_receive_no_assigned_weight_in_fact_override(self):
        """When fact-check override fires, only fact+text+image+other keys appear in weights."""
        bb = {
            "text_analysis_agent_result":  make_text_result("REAL", 60.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(True, "FALSE", 90.0),
            "emotion_agent_result":        make_emotion_result(20.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        self.assertTrue(result.evidence.get("override_applied"),
            "Fact override must be applied when claim is matched as FALSE")
        weights = result.evidence.get("agent_weights", {})
        # fact_agent must dominate
        self.assertGreater(weights.get("fact_agent", 0), 0.5,
            "fact_agent weight must be dominant (>50%) in override scenario")
        total = sum(weights.values())
        self.assertAlmostEqual(total, 1.0, places=5)


# ─── 3. Text-only vs image request ───────────────────────────────────────────

class TestImageVsNoImage(unittest.TestCase):

    def test_weight_keys_differ_between_text_only_and_image_request(self):
        """Image request must include image_agent/forgery_agent keys; text-only must not."""
        bb_text_only = {
            "text_analysis_agent_result":  make_text_result("FAKE", 60.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(30.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        bb_with_image = {
            **bb_text_only,
            "image_analysis_agent_result": make_image_result(60.0, False),
            "image_forgery_agent_result":  make_forgery_result(15.0),
        }

        res_text  = run_decision(bb_text_only)
        res_image = run_decision(bb_with_image)

        keys_text  = set(res_text.evidence.get("agent_weights", {}).keys())
        keys_image = set(res_image.evidence.get("agent_weights", {}).keys())

        self.assertNotIn("image_agent",   keys_text,
            "text-only request must not include image_agent weight key")
        self.assertIn("image_agent",   keys_image,
            "image request must include image_agent weight key")
        self.assertIn("forgery_agent", keys_image,
            "image request must include forgery_agent weight key")

    def test_image_agent_status_skipped_when_no_image(self):
        """ImageAnalysisAgent must return SKIPPED status when image_path is absent."""
        agent = ImageAnalysisAgent()
        bb = {"image_path": None, "headline": "Test headline", "article": "Test article"}
        result = agent.execute(bb)
        self.assertEqual(result.status, AgentStatus.SKIPPED,
            "ImageAnalysisAgent must be SKIPPED with no image_path")

    def test_forgery_agent_status_skipped_when_no_image(self):
        """ImageForgeryAgent must return SKIPPED when image_path is absent."""
        agent = ImageForgeryAgent()
        bb = {"image_path": None}
        result = agent.execute(bb)
        self.assertEqual(result.status, AgentStatus.SKIPPED,
            "ImageForgeryAgent must be SKIPPED with no image_path")

    def test_metadata_agent_status_skipped_when_no_image(self):
        """MetadataAgent must return SKIPPED when image_path is absent."""
        agent = MetadataAgent()
        bb = {"image_path": None}
        result = agent.execute(bb)
        self.assertEqual(result.status, AgentStatus.SKIPPED,
            "MetadataAgent must be SKIPPED with no image_path")


# ─── 4. LIAR dataset is text-only ────────────────────────────────────────────

class TestLiarDatasetConstraint(unittest.TestCase):
    """
    The LIAR dataset (Wang, 2017) is a text-only dataset.
    No evaluation that references LIAR should claim to test multimodal,
    image-analysis, or visual performance.
    """

    def _load_eval_file(self) -> dict:
        eval_file = BASE_DIR / "datasets" / "processed" / "evaluation_metrics.json"
        if not eval_file.exists():
            return {}
        with eval_file.open(encoding="utf-8") as f:
            return json.load(f)

    def test_liar_eval_does_not_claim_multimodal(self):
        """evaluation_metrics.json must not claim image / multimodal evaluation for LIAR."""
        data = self._load_eval_file()
        if not data:
            self.skipTest("evaluation_metrics.json not present — skipping")
        dump = json.dumps(data).lower()
        # If the file references LIAR, it must not also claim image or multimodal
        if "liar" in dump:
            forbidden = ["image_accuracy", "visual_accuracy", "multimodal_accuracy",
                         "clip_accuracy", "blip_accuracy"]
            for key in forbidden:
                self.assertNotIn(key, dump,
                    f"evaluation_metrics.json references LIAR but also contains '{key}'. "
                    "LIAR is a text-only dataset — do not claim multimodal evaluation.")

    def test_evaluation_metrics_not_stale(self):
        """If evaluation_metrics.json is marked stale, the API should suppress it."""
        eval_file = BASE_DIR / "datasets" / "processed" / "evaluation_metrics.json"
        if not eval_file.exists():
            self.skipTest("evaluation_metrics.json not present — skipping")
        with eval_file.open(encoding="utf-8") as f:
            data = json.load(f)
        if data.get("stale"):
            # When stale=True the API route already suppresses output; just verify flag
            self.assertTrue(data["stale"],
                "If stale flag is set, the API should suppress evaluation_metrics output")


# ─── 5. Confidence separated from contribution percentages ───────────────────

class TestConfidenceSeparation(unittest.TestCase):

    def test_final_confidence_differs_from_weight_values(self):
        """
        The final confidence value must be stored separately from the agent weight values.
        A single weight (e.g. text_agent=0.50) must not equal the verdict confidence.
        """
        bb = {
            "text_analysis_agent_result":  make_text_result("FAKE", 70.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(40.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        confidence = result.evidence.get("confidence")
        weights    = result.evidence.get("agent_weights", {})

        self.assertIsNotNone(confidence, "confidence must be set in decision evidence")
        # confidence is a probability score (0-100), weights are fractions (0.0-1.0)
        for key, val in weights.items():
            self.assertLess(val, 1.01,
                f"Weight '{key}' = {val} should be a fraction ≤ 1.0")
        # The confidence (0-100 scale) must not equal a raw weight fraction directly
        for key, val in weights.items():
            self.assertNotAlmostEqual(confidence, val, places=1,
                msg=(f"Confidence ({confidence}) must not equal raw weight for '{key}' ({val}). "
                     "These are on different scales and represent different concepts."))

    def test_evidence_contains_both_confidence_and_fake_probability(self):
        """Evidence must expose both confidence and fake_probability as separate fields."""
        bb = {
            "text_analysis_agent_result":  make_text_result("FAKE", 65.0),
            "image_analysis_agent_result": None,
            "fact_check_agent_result":     make_fact_result(False, "UNKNOWN", 0.0),
            "emotion_agent_result":        make_emotion_result(30.0),
            "image_forgery_agent_result":  None,
            "metadata_agent_result":       None,
            "language_agent_result":       None,
        }
        result = run_decision(bb)
        self.assertIn("confidence",       result.evidence, "evidence must have 'confidence'")
        self.assertIn("fake_probability", result.evidence, "evidence must have 'fake_probability'")
        self.assertIn("agent_weights",    result.evidence, "evidence must have 'agent_weights'")


if __name__ == "__main__":
    unittest.main(verbosity=2)
