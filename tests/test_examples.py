"""Exercise the public examples without downloads, TTS weights or synthesized voices."""

from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave


def example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / (name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


n = example("narrate")
download = example("get_model")


class ExampleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = Namespace(script=self.root / "script.txt", captions=None, model_dir=self.root,
                              output_dir=self.root / "out", voice="M1", pause_ms=300,
                              speed=1.0, redo=None)
        self.identity = {"speed": 1.0, "voice": "style", "model": {"a": "testhash"}, "language": "ko"}
        self.args.script.write_text("하나\n둘\n셋\n", encoding="utf-8")
        self.calls = 0

    def fake(self, text, model, style, output, **kwargs):
        self.calls += 1
        output.mkdir()
        p = output / "speech.wav"
        with wave.open(str(p), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            f.writeframes(self.calls.to_bytes(2, "little") * (len(text.read_bytes()) * 800))
        result = {"inputs": {"text": {"sha256": hashlib.sha256(text.read_bytes()).hexdigest()},
                            "voice_style": {"sha256": self.identity["voice"]}},
                  "speed": kwargs["speed"], "language": kwargs["language"],
                  "model_assets": {"a": {"sha256": "testhash"}},
                  "audio_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        n.save(output / "report.json", result)
        return result

    def build(self):
        with patch.object(n, "model_identity", return_value=self.identity), \
                patch.object(n, "synthesize_speech", self.fake), redirect_stdout(io.StringIO()):
            return n.narrate(self.args)

    @staticmethod
    def info(take):
        return json.loads((take / "narration.json").read_text(encoding="utf-8"))["sentences"]

    def test_change_second_sentence_reuses_others_and_retimes(self):
        one = self.build()
        original = (one / "audio.wav").read_bytes()
        self.args.script.write_text("하나\n다시 하나 둘\n셋\n", encoding="utf-8")
        two = self.build()
        self.assertEqual(two.name, "take-002")
        self.assertEqual(self.calls, 4)
        self.assertEqual([x["reused"] for x in self.info(two)], [True, False, True])
        self.assertEqual(original, (one / "audio.wav").read_bytes())
        self.assertEqual((one / "clips/S003.wav").read_bytes(), (two / "clips/S003.wav").read_bytes())
        self.assertNotEqual((one / "subtitles.srt").read_text(encoding="utf-8").strip().splitlines()[-2],
                            (two / "subtitles.srt").read_text(encoding="utf-8").strip().splitlines()[-2])
        self.assertIn("AI", (two / "disclosure.txt").read_text(encoding="utf-8"))

    def test_caption_only_change_and_mismatch(self):
        self.build()
        self.args.captions = self.root / "captions.txt"
        self.args.captions.write_text("1\n2\n3\n", encoding="utf-8")
        second = self.build()
        self.assertEqual(self.calls, 3)
        self.assertIn("\n2\n", (second / "subtitles.srt").read_text(encoding="utf-8"))
        self.args.captions.write_text("1", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.build()

    def test_distinct_repeated_sentences_can_be_redone_individually(self):
        self.args.script.write_text("하나\n하나\n하나\n", encoding="utf-8")
        self.build()
        self.args.redo = 2
        result = self.info(self.build())
        self.assertEqual([x["reused"] for x in result], [True, False, True])
        self.args.redo = None
        self.assertEqual([x["sha256"] for x in self.info(self.build())],
                         [x["sha256"] for x in result])
        self.assertEqual(self.calls, 4)

    def test_corruption_is_not_reused_and_style_change_invalidates_cache(self):
        self.build()
        cache = self.args.output_dir / ".speech-cache"
        next(cache.glob("*/*/speech.wav")).write_bytes(b"invalid")
        self.build()
        self.assertEqual(self.calls, 4)
        self.identity["voice"] = "new"
        self.build()
        self.assertEqual(self.calls, 7)

    def test_model_file_must_match_hash_and_size(self):
        path = self.args.script
        expected = {"size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        download.verify(path, expected)
        path.write_bytes(b"X" * expected["size_bytes"])
        with self.assertRaises(ValueError):
            download.verify(path, expected)

    def test_model_check_only_does_not_download_missing_model(self):
        with self.assertRaises(ValueError):
            download.prepare(self.root / "missing", "M1", check_only=True)
        self.assertFalse((self.root / "missing").exists())
