"""Offline adapter contract tests using explicitly fake neural backends.

These tests launch the real private worker, but its optional backend modules are
synthetic fixtures. They do not run Supertonic/Whisper inference, validate model
weights, or establish Korean voice quality or pronunciation accuracy.
"""

from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

from ai_voice_editor import speech
from ai_voice_editor.editing import EditorError


CONTRACT_FAKE = r'''
import json
import os
from pathlib import Path

def record(event, **values):
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert os.environ['TRANSFORMERS_OFFLINE'] == '1'
    assert os.environ['HF_HUB_DISABLE_TELEMETRY'] == '1'
    assert os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] == '1'
    assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'
    assert os.environ['DO_NOT_TRACK'] == '1'
    with Path(os.environ['VOICE_ADAPTER_TEST_LOG']).open('a', encoding='utf-8') as output:
        output.write(json.dumps({'event':event, **values}, ensure_ascii=False) + '\n')

def mode():
    return os.environ.get('VOICE_ADAPTER_TEST_MODE', '')
'''

TTS_FAKE = r'''
import time
from pathlib import Path
import numpy as np
from _adapter_contract_fake import mode, record

__version__ = 'contract-fake-1'

class TTS:
    def __init__(self, **kwargs):
        assert kwargs['model'] == 'supertonic-3'
        assert kwargs['auto_download'] is False
        assert kwargs['intra_op_num_threads'] == 2
        assert kwargs['inter_op_num_threads'] == 1
        assert Path(kwargs['model_dir']).is_dir()
        self.root = Path(kwargs['model_dir'])
        self.sample_rate = True if mode() == 'invalid_rate' else 8000
        record('tts_init', **kwargs)

    def get_voice_style_from_path(self, path):
        assert Path(path).is_file()
        record('explicit_voice_style', path=path)
        return {'selected_path':path}

    def synthesize(self, **kwargs):
        assert kwargs['lang'] == 'ko'
        assert kwargs['total_steps'] == 8
        assert kwargs['silence_duration'] == 0.3
        assert kwargs['verbose'] is False
        record('synthesize', **kwargs)
        print('Fake backend progress goes to private stderr, never the JSON response.')
        if mode() == 'exception':
            raise RuntimeError('deliberate fake backend failure')
        if mode() == 'sleep':
            time.sleep(2)
        if mode() == 'mutate_model':
            (self.root / 'onnx/vocoder.onnx').write_bytes(b'mutated fixture')
        # A quiet numerical ramp: fixture PCM, not synthesized speech.
        samples = np.linspace(-0.01, 0.01, 8000, dtype=np.float32)[None, :]
        duration = np.array([1.0], dtype=np.float32)
        if mode() == 'nan':
            samples[0, 0] = np.nan
        elif mode() == 'infinity':
            samples[0, 0] = np.inf
        elif mode() == 'empty':
            samples = samples[:, :0]
        elif mode() == 'shape':
            samples = samples[0]
        elif mode() == 'integer':
            samples = samples.astype(np.int16)
        elif mode() == 'clipping':
            samples[0, 0] = 1.1
        elif mode() == 'duration_nan':
            duration[0] = np.nan
        return samples, duration
'''

ASR_FAKE = r'''
import time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from _adapter_contract_fake import mode, record

__version__ = 'contract-fake-1'

class WhisperModel:
    def __init__(self, model_dir, **kwargs):
        assert Path(model_dir).is_dir()
        assert kwargs == {'device':'cpu', 'compute_type':'int8', 'local_files_only':True,
                          'cpu_threads':2, 'num_workers':1}
        record('whisper_init', model_dir=model_dir, **kwargs)

    def transcribe(self, audio_path, **kwargs):
        assert Path(audio_path).is_file()
        assert kwargs == {'language':'ko', 'task':'transcribe', 'vad_filter':False,
                          'word_timestamps':True, 'beam_size':5,
                          'condition_on_previous_text':False, 'log_progress':False}
        record('transcribe', audio_path=audio_path, **kwargs)
        first = NS(id=np.int64(0), start=np.float64(0.0), end=np.float64(0.4), text='안녕하세요.', avg_logprob=-0.2,
                   no_speech_prob=0.1,
                   words=[NS(start=np.float64(0.0), end=np.float64(0.4), word='안녕하세요.', probability=np.float32(0.9))])
        last = NS(id=1, start=0.5, end=0.95, text=' 다음 문장입니다.', avg_logprob=-1.4,
                  no_speech_prob=0.7,
                  words=[NS(start=0.5, end=0.7, word=' 다음', probability=0.4),
                         NS(start=0.7, end=0.95, word=' 문장입니다.', probability=0.8)])
        if mode() == 'nan':
            last.words[0].probability = float('nan')
        elif mode() == 'overlap':
            last.start = 0.3
        elif mode() == 'out_of_range':
            last.end = 1.2
        elif mode() == 'empty_text':
            last.text = ''
        elif mode() == 'invalid_id':
            last.id = True
        elif mode() == 'invalid_probability':
            last.no_speech_prob = 1.1

        def segments():
            if mode() == 'sleep':
                time.sleep(2)
            if mode() == 'empty':
                return
            yield first
            if mode() == 'generator_exception':
                raise RuntimeError('deliberate late generator failure')
            yield last
        return segments(), NS(language='ko', language_probability=np.float64(1.0))
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SpeechAdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fakes = self.root / 'contract-fakes'
        self.fakes.mkdir()
        fixtures = {'_adapter_contract_fake': CONTRACT_FAKE,
                    'supertonic': TTS_FAKE, 'faster_whisper': ASR_FAKE,
                    'onnxruntime': "from _adapter_contract_fake import record\ndef disable_telemetry_events():\n    record('ort_telemetry_disabled')\n"}
        for module in ('ctranslate2', 'tokenizers', 'av', 'huggingface_hub'):
            fixtures[module] = '# Explicitly fake dependency-presence fixture.\n'
        for module, source in fixtures.items():
            (self.fakes / f'{module}.py').write_text(source, encoding='utf-8')
        self.tts_model = self.root / 'tts-model'
        self.asr_model = self.root / 'asr-model'
        for root, names in ((self.tts_model, speech.TTS_MODEL_FILES),
                            (self.asr_model, speech.ASR_MODEL_FILES)):
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'{"fixture":true}' if name.endswith('.json') else b'fake weights: not a model')
        (self.tts_model / 'voice_styles').mkdir()
        self.text = self.root / 'speech.txt'
        self.text.write_text('안녕하세요.\n검토할 문장입니다. $(printf NEVER_EXECUTE)', encoding='utf-8')
        self.style = self.root / 'explicit-approved-style.json'
        self.style_document = {name: {'dims':[1, 2], 'data':[[0.1, 0.2]]}
                               for name in ('style_ttl', 'style_dp')}
        self.style.write_text(json.dumps(self.style_document), encoding='utf-8')
        self.audio = self.root / 'input.wav'
        with wave.open(str(self.audio), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes(b'\0\0' * 8000)
        self.log = self.root / 'fake-calls.jsonl'

    @contextmanager
    def fake_backends(self, mode=''):
        src = Path(__file__).resolve().parents[1] / 'src'
        paths = [str(self.fakes), str(src)]
        if os.environ.get('PYTHONPATH'):
            paths.append(os.environ['PYTHONPATH'])
        environment = {'PYTHONPATH': os.pathsep.join(paths), 'VOICE_ADAPTER_TEST_MODE':mode,
                       'VOICE_ADAPTER_TEST_LOG':str(self.log), 'HF_HUB_OFFLINE':'0',
                       'TRANSFORMERS_OFFLINE':'0', 'ORT_DISABLE_TELEMETRY':'0'}
        with patch.object(sys, 'path', [str(self.fakes), *sys.path]), patch.dict(os.environ, environment):
            importlib.invalidate_caches()
            yield
        importlib.invalidate_caches()

    def assert_absent(self, output):
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(f'.{output.name}.tmp-*')), [])

    def assert_error(self, code, callable_, *args, **kwargs):
        with self.assertRaises(EditorError) as error:
            callable_(*args, **kwargs)
        self.assertEqual(error.exception.code, code)
        return error.exception

    def tts(self, output, **kwargs):
        return speech.synthesize_speech(self.text, self.tts_model, self.style, output, timeout=10, **kwargs)

    def asr(self, output, **kwargs):
        return speech.transcribe_audio(self.audio, self.asr_model, output, timeout=10, **kwargs)

    def test_fake_tts_backend_full_worker_contract_and_pcm_output(self):
        before = {path: digest(path) for path in (self.text, self.style, *self.tts_model.glob('onnx/*'))}
        output = self.root / 'synthesis'
        with self.fake_backends():
            report = self.tts(output, speed=1.1)
        self.assertEqual(report['backend_version'], 'contract-fake-1')
        self.assertEqual(report['download_policy'], 'disabled')
        self.assertTrue(report['review_required'])
        self.assertFalse(report['pronunciation_approved'])
        self.assertFalse(report['approved_voice_match_verified'])
        self.assertEqual(report['duration_seconds'], 1.0)
        self.assertEqual(sorted(path.name for path in output.iterdir()), ['report.json', 'speech.wav'])
        self.assertEqual(report['audio_sha256'], digest(output / 'speech.wav'))
        with wave.open(str(output / 'speech.wav'), 'rb') as source:
            self.assertEqual((source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()),
                             (1, 2, 8000, 8000))
        events = [json.loads(line) for line in self.log.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([entry['event'] for entry in events],
                         ['ort_telemetry_disabled', 'tts_init', 'explicit_voice_style', 'synthesize'])
        self.assertEqual(events[2]['path'], str(self.style))
        self.assertEqual(events[3]['voice_style'], {'selected_path':str(self.style)})
        self.assertEqual(events[3]['text'], self.text.read_text(encoding='utf-8'))
        self.assertEqual(events[3]['speed'], 1.1)
        self.assertEqual(before, {path: digest(path) for path in before})

    def test_fake_asr_backend_full_worker_contract_and_review_candidates(self):
        before = {path: digest(path) for path in (self.audio, *self.asr_model.iterdir())}
        output = self.root / 'transcription'
        with self.fake_backends():
            report = self.asr(output)
        document = json.loads((output / 'transcript.json').read_text(encoding='utf-8'))
        self.assertEqual(document['text'], '안녕하세요. 다음 문장입니다.')
        self.assertEqual(document['segments'][1]['words'][1]['text'], ' 문장입니다.')
        self.assertEqual(document['review_candidates'], [{'segment_id':1, 'reasons':[
            'low_average_log_probability', 'high_no_speech_probability', 'low_word_probability']}])
        self.assertEqual(report['candidate_count'], 1)
        self.assertEqual(report['segment_count'], 2)
        self.assertFalse(report['language_detection_performed'])
        self.assertFalse(document['candidate_policy']['calibrated_for_pronunciation'])
        self.assertTrue(document['review_required'])
        self.assertFalse(document['pronunciation_approved'])
        self.assertEqual(report['transcript_sha256'], digest(output / 'transcript.json'))
        self.assertEqual(sorted(path.name for path in output.iterdir()), ['report.json', 'transcript.json'])
        self.assertEqual(before, {path: digest(path) for path in before})
        events = [json.loads(line) for line in self.log.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([entry['event'] for entry in events],
                         ['ort_telemetry_disabled', 'whisper_init', 'transcribe'])
        self.assertTrue(events[1]['local_files_only'])
        self.assertFalse(events[2]['vad_filter'])

    def test_status_is_presence_only_and_never_implies_inference(self):
        with patch.object(speech, '_module_available', return_value=False), patch.object(speech.subprocess, 'run') as run:
            status = speech.models_status()
        run.assert_not_called()
        self.assertFalse(status['inference_executed'])
        self.assertEqual(status['download_policy'], 'disabled')
        for backend in status['backends'].values():
            self.assertFalse(backend['runtime_modules_present'])
            self.assertFalse(backend['model_assets_checked'])
            self.assertFalse(backend['inference_ready'])
            self.assertTrue(backend['missing_modules'])
        self.assertIn('tokenizer.json', status['backends']['asr']['required_model_files'])

    def test_missing_assets_are_explicit_and_no_worker_starts(self):
        (self.tts_model / 'onnx/vocoder.onnx').unlink()
        (self.asr_model / 'tokenizer.json').unlink()
        with patch.object(speech.subprocess, 'run') as run:
            for operation in (self.tts, self.asr):
                with self.subTest(operation=operation.__name__):
                    output = self.root / operation.__name__
                    error = self.assert_error('model_assets_missing', operation, output)
                    self.assertIn('local model assets', str(error))
                    self.assert_absent(output)
        run.assert_not_called()

    def test_missing_runtime_does_not_install_or_download(self):
        with patch.object(speech, '_module_available', return_value=False), patch.object(speech.subprocess, 'run') as run:
            for operation in (self.tts, self.asr):
                output = self.root / operation.__name__
                error = self.assert_error('dependency_missing', operation, output)
                self.assertIn('No installation or download', str(error))
                self.assert_absent(output)
        run.assert_not_called()

    def test_explicit_voice_style_is_required_without_fallback(self):
        self.style.unlink()
        with self.fake_backends(), patch.object(speech.subprocess, 'run') as run:
            self.assert_error('model_assets_missing', self.tts, self.root / 'missing-style')
        run.assert_not_called()
        self.assert_absent(self.root / 'missing-style')

    def test_voice_text_json_and_argument_validation(self):
        for malformed in (
            '{"style_ttl":{},"style_ttl":{},"style_dp":{}}',
            json.dumps({'style_ttl':{'dims':[1, 2], 'data':[0.1]}, 'style_dp':{'dims':[1], 'data':[0.1]}}),
            json.dumps({'style_ttl':{'dims':[1], 'data':[float('nan')]}, 'style_dp':{'dims':[1], 'data':[0.1]}}),
            '{"style_ttl":{"dims":[1],"data":[1e999]},"style_dp":{"dims":[1],"data":[0.1]}}',
        ):
            with self.subTest(style=malformed):
                self.style.write_text(malformed, encoding='utf-8')
                self.assert_error('invalid_model_assets', self.tts, self.root / 'bad-style')
                self.assert_absent(self.root / 'bad-style')
        self.style.write_text(json.dumps(self.style_document), encoding='utf-8')
        for value in (True, float('nan'), 0.6, 2.1, '1.0'):
            self.assert_error('invalid_argument', self.tts, self.root / 'bad-speed', speed=value)
        for text in (' ', '안녕\x00하세요', 'a' * (speech.MAX_TEXT_CHARACTERS + 1)):
            self.text.write_text(text, encoding='utf-8')
            self.assert_error('invalid_text', self.tts, self.root / 'bad-text')

    def test_model_symlink_cannot_escape_the_model_directory(self):
        target = self.tts_model / 'onnx/vocoder.onnx'
        target.unlink()
        target.symlink_to(self.audio)
        self.assert_error('invalid_model_assets', self.tts, self.root / 'escaped-model')
        self.assert_absent(self.root / 'escaped-model')

    def test_fake_tts_rejects_bad_audio_and_cleans_transaction(self):
        for mode, code in [('nan','invalid_model_output'), ('infinity','invalid_model_output'),
                           ('empty','invalid_model_output'), ('shape','invalid_model_output'),
                           ('integer','invalid_model_output'), ('clipping','clipping'),
                           ('duration_nan','invalid_model_output'), ('invalid_rate','invalid_model_output')]:
            with self.subTest(mode=mode), self.fake_backends(mode):
                output = self.root / mode
                self.assert_error(code, self.tts, output)
                self.assert_absent(output)

    def test_fake_asr_rejects_empty_and_malformed_results(self):
        for mode in ('empty', 'nan', 'overlap', 'out_of_range', 'empty_text', 'invalid_id', 'invalid_probability'):
            with self.subTest(mode=mode), self.fake_backends(mode):
                output = self.root / mode
                code = 'empty_transcript' if mode == 'empty' else 'invalid_model_output'
                self.assert_error(code, self.asr, output)
                self.assert_absent(output)

    def test_fake_backend_failure_and_late_generator_failure_clean_up(self):
        for operation, mode in ((self.tts,'exception'), (self.asr,'generator_exception')):
            with self.subTest(mode=mode), self.fake_backends(mode):
                output = self.root / mode
                self.assert_error('speech_failed', operation, output)
                self.assert_absent(output)

    def test_real_subprocess_timeout_cleans_up(self):
        for operation in ('tts', 'asr'):
            with self.subTest(operation=operation), self.fake_backends('sleep'):
                output = self.root / f'timeout-{operation}'
                started = time.monotonic()
                if operation == 'tts':
                    self.assert_error('speech_timeout', speech.synthesize_speech,
                                      self.text, self.tts_model, self.style, output, timeout=0.25)
                else:
                    self.assert_error('speech_timeout', speech.transcribe_audio,
                                      self.audio, self.asr_model, output, timeout=0.25)
                self.assertLess(time.monotonic() - started, 2.0)
                self.assert_absent(output)

    def test_source_asset_change_prevents_publication(self):
        output = self.root / 'changed-model'
        with self.fake_backends('mutate_model'):
            self.assert_error('source_changed', self.tts, output)
        self.assert_absent(output)

    def test_existing_destination_is_not_overwritten(self):
        output = self.root / 'existing'
        output.mkdir()
        marker = output / 'keep.txt'
        marker.write_text('preserve', encoding='utf-8')
        with self.fake_backends(), patch.object(speech.subprocess, 'run') as run:
            with self.assertRaises(EditorError):
                self.tts(output)
        run.assert_not_called()
        self.assertEqual(marker.read_text(encoding='utf-8'), 'preserve')

    def test_parent_rejects_invalid_worker_response_without_publishing(self):
        def invalid_response(command, **kwargs):
            kwargs['stdout'].write(b'[]')
            return type('Result', (), {'returncode':0})()
        output = self.root / 'invalid-response'
        with self.fake_backends(), patch.object(speech.subprocess, 'run', side_effect=invalid_response):
            self.assert_error('invalid_model_output', self.tts, output)
        self.assert_absent(output)


if __name__ == '__main__':
    unittest.main()
