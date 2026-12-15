"""
Test Suite: Speaker Diarization & Contextual Turn Arbitration
Verifies:
1. PCM audio decoding and RMS computation.
2. Autocorrelation F0 pitch estimation across male (120Hz), female (210Hz), and child (310Hz) frequencies.
3. Speaker profile clustering (Rajesh/Owner vs Family vs Ambient).
4. Adaptive owner pitch centroid calibration.
5. Contextual Turn Arbitration:
   - Push-to-Talk priority
   - Wake word activation ("Aether", "Atlas")
   - Passive voice note/todo capture (should_speak = False)
   - Non-owner conversational quarantine (preventing interruptions)
   - Human-to-human room chatter filtering (English + Tanglish)
   - Conversational continuity within recency window
"""

import unittest
import numpy as np
import time
from core.diarization import DiarizationEngine
from core.turn_arbiter import TurnArbiter

def generate_sine_wave(freq_hz: float, duration_secs: float = 0.5, sr: int = 16000) -> np.ndarray:
    """Generates synthetic pure-tone audio signal for exact frequency testing."""
    t = np.linspace(0, duration_secs, int(sr * duration_secs), endpoint=False)
    return (0.4 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)

class TestDiarizationTurnArbitration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.diarization = DiarizationEngine(owner_name="Rajesh", owner_pitch_centroid=118.0)
        cls.arbiter = TurnArbiter(diarization_engine=cls.diarization)

    def test_01_f0_pitch_estimation(self):
        """Verifies autocorrelation fundamental frequency pitch estimation precision."""
        # Male voice (~120 Hz)
        audio_male = generate_sine_wave(120.0)
        pitch_male = self.diarization.estimate_pitch_f0(audio_male)
        self.assertAlmostEqual(pitch_male, 120.0, delta=2.5)

        # Female voice (~210 Hz)
        audio_female = generate_sine_wave(210.0)
        pitch_female = self.diarization.estimate_pitch_f0(audio_female)
        self.assertAlmostEqual(pitch_female, 210.0, delta=3.0)

        # Child voice (~310 Hz)
        audio_child = generate_sine_wave(310.0)
        pitch_child = self.diarization.estimate_pitch_f0(audio_child)
        self.assertAlmostEqual(pitch_child, 310.0, delta=4.0)

        # Silence / DC bias
        silence = np.zeros(16000, dtype=np.float32)
        pitch_silence = self.diarization.estimate_pitch_f0(silence)
        self.assertEqual(pitch_silence, 0.0)

        print(f"✅ Test 1 (Pitch Estimation): Male={pitch_male}Hz, Female={pitch_female}Hz, Child={pitch_child}Hz")

    def test_02_speaker_identification(self):
        """Verifies biological vocal register classification and owner identification."""
        # 1. Rajesh (Owner) in calibrated range (118Hz)
        spk_owner = self.diarization.identify_speaker(pitch_hint=118.0)
        self.assertTrue(spk_owner["is_owner"])
        self.assertEqual(spk_owner["speaker_id"], "rajesh_owner")
        self.assertIn("Rajesh", spk_owner["speaker_name"])

        # 2. Female voice (205Hz)
        spk_female = self.diarization.identify_speaker(pitch_hint=205.0)
        self.assertFalse(spk_female["is_owner"])
        self.assertEqual(spk_female["speaker_id"], "speaker_female")

        # 3. Child voice (320Hz)
        spk_child = self.diarization.identify_speaker(pitch_hint=320.0)
        self.assertFalse(spk_child["is_owner"])
        self.assertEqual(spk_child["speaker_id"], "speaker_child")

        print(f"✅ Test 2 (Speaker Identification): Identified {spk_owner['speaker_name']}, {spk_female['speaker_name']}, {spk_child['speaker_name']}")

    def test_03_owner_calibration(self):
        """Verifies adaptive moving average tuning of owner pitch centroid."""
        initial_centroid = self.diarization.owner_centroid
        self.diarization.calibrate_owner(125.0)
        # Expected new centroid: 0.7 * 118.0 + 0.3 * 125.0 = 82.6 + 37.5 = 120.1
        self.assertAlmostEqual(self.diarization.owner_centroid, 120.1, delta=0.5)
        print(f"✅ Test 3 (Calibration): Updated centroid from {initial_centroid}Hz to {self.diarization.owner_centroid}Hz")

    def test_04_direct_push_to_talk_arbitration(self):
        """Verifies Push-to-Talk activation unconditionally grants active turn."""
        res = self.arbiter.arbitrate(
            transcript="Can you check our portfolio?",
            pitch_hz=120.0,
            is_direct_addressing=True
        )
        self.assertEqual(res["action"], "ACTIVE_CONVERSATIONAL_TURN")
        self.assertTrue(res["should_speak"])
        self.assertTrue(res["speaker"]["is_owner"])
        print(f"✅ Test 4 (Push-to-Talk): Granted ACTIVE turn with should_speak=True")

    def test_05_passive_voice_note_capture(self):
        """Verifies note/todo commands are routed to passive memory with 0% vocal output."""
        res = self.arbiter.arbitrate(
            transcript="Take a note: Review 5-day dip hunter tolerance bump",
            pitch_hz=118.0,
            is_direct_addressing=False
        )
        self.assertEqual(res["action"], "PASSIVE_MEMORY_CAPTURE")
        self.assertFalse(res["should_speak"])  # Must be 100% silent!
        self.assertIsNotNone(res["memo_data"])
        self.assertIn("Review 5-day dip", res["memo_data"]["content"])
        print(f"✅ Test 5 (Voice Note Capture): Muted (should_speak=False), memo extracted: '{res['memo_data']['title']}'")

    def test_06_wake_word_activation(self):
        """Verifies explicit 'Aether' or 'Atlas' wake word activates an active turn."""
        res = self.arbiter.arbitrate(
            transcript="Hey Aether, what was our Black Friday throughput at HP?",
            pitch_hz=118.0,
            is_direct_addressing=False
        )
        self.assertEqual(res["action"], "ACTIVE_CONVERSATIONAL_TURN")
        self.assertTrue(res["should_speak"])
        print(f"✅ Test 6 (Wake Word): Triggered ACTIVE turn for 'Hey Aether'")

    def test_07_non_owner_speech_quarantine(self):
        """Verifies speech from non-owners in hands-free mode is quarantined to ambient chatter."""
        # Non-owner (e.g. 210 Hz female speaker) saying something in the room
        res = self.arbiter.arbitrate(
            transcript="Did you finish packing the bags for the trip?",
            pitch_hz=210.0,
            is_direct_addressing=False
        )
        self.assertEqual(res["action"], "AMBIENT_ROOM_CHATTER")
        self.assertFalse(res["should_speak"])  # ZERO interruption!
        self.assertFalse(res["speaker"]["is_owner"])
        print(f"✅ Test 7 (Non-Owner Quarantine): Speech from {res['speaker']['speaker_name']} quarantined (should_speak=False)")

    def test_08_human_to_human_banter_filtering(self):
        """Verifies household chatter from owner is suppressed to ambient sensation."""
        import core.language_mode as language_mode
        language_mode._mode = "tanglish"       # Tanglish cue words are a separate mode (in memory only, not persisted)
        self.addCleanup(setattr, language_mode, "_mode", None)
        res_tanglish = self.arbiter.arbitrate(
            transcript="Papa, homework ellam mudichitiya ma? Polam va.",
            pitch_hz=118.0,
            is_direct_addressing=False
        )
        self.assertEqual(res_tanglish["action"], "AMBIENT_ROOM_CHATTER")
        self.assertFalse(res_tanglish["should_speak"])

        res_dinner = self.arbiter.arbitrate(
            transcript="Dinner is ready, please come downstairs.",
            pitch_hz=118.0,
            is_direct_addressing=False
        )
        self.assertEqual(res_dinner["action"], "AMBIENT_ROOM_CHATTER")
        self.assertFalse(res_dinner["should_speak"])
        print("✅ Test 8 (Household Chatter Filtering): Suppressed family conversation from vocal output")

    def test_09_conversational_continuity(self):
        """Verifies replies to Aether's speech within 10s window are treated as active turns."""
        self.arbiter.notify_agent_spoke("Would you like me to inspect the trade logs?")

        # User replies 2 seconds later with "Yes, proceed please"
        time.sleep(0.1)
        res = self.arbiter.arbitrate(
            transcript="Yes, proceed please",
            pitch_hz=118.0,
            is_direct_addressing=False
        )
        self.assertEqual(res["action"], "ACTIVE_CONVERSATIONAL_TURN")
        self.assertTrue(res["should_speak"])
        print("✅ Test 9 (Conversational Continuity): Multi-turn continuity preserved")

    def test_10_recruiter_visitor_engagement(self):
        """Verifies recruiter or interviewer (any voice pitch) is granted active conversational turn."""
        res = self.arbiter.arbitrate(
            transcript="Tell me about your experience scaling checkout systems at HP",
            pitch_hz=215.0,  # Female recruiter / interviewer
            is_direct_addressing=False
        )
        self.assertEqual(res["action"], "ACTIVE_CONVERSATIONAL_TURN")
        self.assertTrue(res["should_speak"])
        print("✅ Test 10 (Recruiter Engagement): Granted ACTIVE turn with full voice response for recruiter")

if __name__ == "__main__":
    unittest.main()
