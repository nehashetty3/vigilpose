import sys
from pathlib import Path

# Add backend directory to path so we can import models
sys.path.append(str(Path(__file__).resolve().parent.parent / "backend"))

from models.anomaly_detector import AnomalyDetector, BeamState

def run_tests():
    print("=== VigilPose System Logic Accuracy Tests ===")
    
    # Test 1: Displacement Threshold Pausing
    print("\nTest 1: Displacement Thresholds (AP Pause > 5.0mm)")
    detector = AnomalyDetector()
    detector.start_session()
    detector.begin_treatment()
    
    # Simulate safe frame
    res = detector.evaluate(drift_mm=0.5, drift_vector_mm=[0.5, 0.1, -0.1], prediction_confidence=0.9, surface_quality=0.9, breathing_rate_bpm=16.0)
    assert res["beam_state"] == BeamState.ACTIVE, f"Expected ACTIVE, got {res['beam_state']}"
    
    # Simulate dangerous AP shift
    res2 = detector.evaluate(drift_mm=5.2, drift_vector_mm=[5.2, 0.1, -0.1], prediction_confidence=0.9, surface_quality=0.9, breathing_rate_bpm=16.0)
    assert res2["beam_state"] == BeamState.PAUSED, f"Expected PAUSED from 5.2mm AP shift, got {res2['beam_state']}"
    print("  ✓ Test 1 Passed: System correctly paused due to AP displacement anomaly.")

    # Test 2: Prediction Confidence Loss
    print("\nTest 2: Model Prediction Confidence Drop (< 0.55 for 3 consecutive windows)")
    detector = AnomalyDetector()
    detector.start_session()
    detector.begin_treatment()
    
    detector.evaluate(drift_mm=0.5, drift_vector_mm=[0.5, 0.1, -0.1], prediction_confidence=0.50, surface_quality=0.9, breathing_rate_bpm=15.0)
    assert detector.beam_state == BeamState.ACTIVE, "Should not pause on first low confidence window"
    detector.evaluate(drift_mm=0.5, drift_vector_mm=[0.5, 0.1, -0.1], prediction_confidence=0.50, surface_quality=0.9, breathing_rate_bpm=15.0)
    assert detector.beam_state == BeamState.ACTIVE, "Should not pause on second low confidence window"
    detector.evaluate(drift_mm=0.5, drift_vector_mm=[0.5, 0.1, -0.1], prediction_confidence=0.50, surface_quality=0.9, breathing_rate_bpm=15.0)
    
    assert detector.beam_state == BeamState.PAUSED, "Should pause on third consecutive low confidence window"
    print("  ✓ Test 2 Passed: System correctly handled confidence streak rule.")

    # Test 3: Precision Score Accuracy
    print("\nTest 3: Precision Score Calculation")
    detector = AnomalyDetector()
    # 0.4*pos(100) + 0.3*conf(100) + 0.2*qual(100) + 0.1*trend(100) = 100
    res3 = detector.evaluate(drift_mm=0.0, drift_vector_mm=[0.0, 0.0, 0.0], prediction_confidence=1.0, surface_quality=1.0, breathing_rate_bpm=15.0)
    assert res3["precision_score"] == 100.0, f"Expected 100.0 precision score, got {res3['precision_score']}"
    print("  ✓ Test 3 Passed: System perfectly calculated score for 0% drift, 100% confidence.")

    print("\nAll accuracy logic tests passed successfully.")

if __name__ == "__main__":
    run_tests()
