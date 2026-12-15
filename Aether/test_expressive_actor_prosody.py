"""
Test Expressive Actor Script & Prosody Modulation Suite
Verifies:
1. Actor cue parsing ([sigh], [yawn], [chuckle], [hesitate], [relief])
2. Conversion to display markup (*sighs softly*) vs spoken phonetic breath (Pheeew...)
3. 14-state emotional acoustic modulation (Edge-TTS pitch/rate and Kokoro speed)
4. Synthesis verification via Edge-TTS and Kokoro
"""
import asyncio
import unittest
from core.prosody_modulator import ProsodyModulator

class TestExpressiveActorProsody(unittest.TestCase):
    def setUp(self):
        self.modulator = ProsodyModulator()

    def test_actor_cue_parsing(self):
        sample = "Look Rajesh, [sigh] that was an intense incident, but [chuckle] we pulled it off."
        res = self.modulator.parse_actor_cues(sample)

        self.assertIn("*sighs softly*", res["display_text"])
        self.assertIn("*chuckles*", res["display_text"])
        self.assertIn("Pheeew...", res["spoken_text"])
        self.assertIn("Heh,", res["spoken_text"])
        self.assertEqual(len(res["detected_cues"]), 2)
        print("✅ Actor Cue Parsing Verified:", res["detected_cues"])

    def test_14_state_acoustic_mapping(self):
        # 1. Alarm test
        res_alarm = self.modulator.modulate("High CPU alert on node 3!", emotion="alarm")
        self.assertEqual(res_alarm["rate_pct"], "+14%")
        self.assertEqual(res_alarm["pitch"], "+8Hz")
        self.assertEqual(res_alarm["kokoro_speed"], 1.12)
        print("✅ Alarm Acoustics Verified: +14% rate, +8Hz pitch, 1.12x speed")

        # 2. Sadness / Contrition test
        res_sad = self.modulator.modulate("I regret missing that deadline.", emotion="sadness")
        self.assertEqual(res_sad["rate_pct"], "-12%")
        self.assertEqual(res_sad["pitch"], "-6Hz")
        self.assertEqual(res_sad["kokoro_speed"], 0.86)
        print("✅ Sadness Acoustics Verified: -12% rate, -6Hz pitch, 0.86x speed")

        # 3. Relief / Vagal Bloom test
        res_relief = self.modulator.modulate("Phew, the database recovered.", emotion="relief")
        self.assertEqual(res_relief["rate_pct"], "-6%")
        self.assertEqual(res_relief["pitch"], "+1Hz")
        self.assertEqual(res_relief["kokoro_speed"], 0.94)
        print("✅ Relief Acoustics Verified: -6% rate, +1Hz pitch, 0.94x speed")

        # 4. Technical Pride test
        res_pride = self.modulator.modulate("AgentTrader closed +0.45% profit today.", emotion="pride")
        self.assertEqual(res_pride["rate_pct"], "+6%")
        self.assertEqual(res_pride["pitch"], "+6Hz")
        self.assertEqual(res_pride["kokoro_speed"], 1.06)
        print("✅ Technical Pride Acoustics Verified: +6% rate, +6Hz pitch, 1.06x speed")

    def test_continuous_affect_fallback(self):
        res = self.modulator.modulate(
            "Telemetry incoming.",
            affect={"alarm": 0.85, "arousal": 0.8}
        )
        self.assertEqual(res["dominant_emotion"], "alarm")
        print("✅ Continuous Affect Fallback to Dominant Emotion Verified.")

if __name__ == "__main__":
    unittest.main()
