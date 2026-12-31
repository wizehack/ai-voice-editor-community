"""Exercise the actual MCP stdio transport and workspace boundary."""

import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave


@unittest.skipUnless(importlib.util.find_spec("mcp"), "Optional MCP SDK is not installed")
class MCPTransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.parent = Path(temporary.name)
        self.root = self.parent / "workspace"
        self.root.mkdir()
        self.audio = self.root / "original.wav"
        self.pcm = struct.pack("<1600h", *[i % 200 - 100 for i in range(1600)])
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            output.writeframes(self.pcm)
        project = {"schema_version": 1,
                   "audio_format": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
                   "sentences": [{"id": "S001", "source": {
                       "path": "original.wav", "start_frame": 0, "end_frame": 1600}}]}
        (self.root / "project.json").write_text(json.dumps(project))

    def parameters(self):
        from mcp.client.stdio import StdioServerParameters
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        return StdioServerParameters(command=sys.executable,
                                     args=["-m", "ai_voice_editor", "serve", "--root", str(self.root)],
                                     env=environment, cwd=str(self.parent))

    @staticmethod
    def payload(result):
        if result.structuredContent is not None:
            return result.structuredContent
        return json.loads(next(c.text for c in result.content if c.type == "text"))

    async def test_real_client_discovers_and_runs_editor_tools(self):
        from datetime import timedelta
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        async with stdio_client(self.parameters()) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                listing = await session.list_tools()
                names = {tool.name for tool in listing.tools}
                self.assertTrue({"inspect_audio", "render_project", "run_job", "record_review"} <= names)
                inspected = await session.call_tool("inspect_audio", {"path": "original.wav"})
                self.assertFalse(inspected.isError)
                self.assertEqual(self.payload(inspected)["duration_frames"], 1600)
                rendered = await session.call_tool("render_project", {
                    "project": "project.json", "output_dir": "rendered"})
                self.assertFalse(rendered.isError)
                self.assertEqual(self.payload(rendered)["total_frames"], 1600)
                with wave.open(str(self.root / "rendered/audio.wav"), "rb") as output:
                    self.assertEqual(output.readframes(1600), self.pcm)
                repeated = await session.call_tool("render_project", {
                    "project": "project.json", "output_dir": "rendered"})
                self.assertTrue(repeated.isError)
                self.assertIn("output_exists", str(repeated.content))

    async def test_server_rejects_parent_paths_and_external_symlinks(self):
        from datetime import timedelta
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        outside = self.parent / "outside.wav"
        outside.write_bytes(self.audio.read_bytes())
        (self.root / "escape.wav").symlink_to(outside)
        original = outside.read_bytes()
        async with stdio_client(self.parameters()) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                for path in ("../outside.wav", str(outside), "escape.wav"):
                    with self.subTest(path=path):
                        result = await session.call_tool("inspect_audio", {"path": path})
                        self.assertTrue(result.isError)
                        self.assertIn("invalid_path", str(result.content))
                escaped_output = await session.call_tool("render_project", {
                    "project": "project.json", "output_dir": "../external-output"})
                self.assertTrue(escaped_output.isError)
                self.assertFalse((self.parent / "external-output").exists())
        self.assertEqual(outside.read_bytes(), original)

    async def test_workflow_tools_reject_stored_projects_outside_workspace(self):
        from datetime import timedelta
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        from ai_voice_editor.workflow import run_job

        outside_audio = self.parent / "original.wav"
        outside_audio.write_bytes(self.audio.read_bytes())
        outside_project = self.parent / "project.json"
        outside_project.write_bytes((self.root / "project.json").read_bytes())
        original = {path: path.read_bytes() for path in (outside_project, outside_audio)}
        cache = self.root / "cache"
        external_job = run_job(outside_project, cache)
        internal_job = run_job(self.root / "project.json", cache)
        async with stdio_client(self.parameters()) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as session:
                await session.initialize()
                requests = (
                    ("job_status", {"work_dir": "cache", "job_id": external_job["job_id"]}),
                    ("job_status", {"work_dir": "cache"}),
                    ("record_review", {"work_dir": "cache", "job_id": external_job["job_id"],
                                       "decision": "approved", "reviewer": "fixture reviewer",
                                       "expected_audio_sha256": external_job["audio_sha256"]}),
                )
                for tool, arguments in requests:
                    with self.subTest(tool=tool, arguments=arguments):
                        result = await session.call_tool(tool, arguments)
                        self.assertTrue(result.isError)
                        self.assertIn("invalid_path", str(result.content))
                local_status = await session.call_tool("job_status", {
                    "work_dir": "cache", "job_id": internal_job["job_id"]})
                self.assertFalse(local_status.isError)
                self.assertTrue(self.payload(local_status)["jobs"][0]["inputs_current"])
                local_review = await session.call_tool("record_review", {
                    "work_dir": "cache", "job_id": internal_job["job_id"],
                    "decision": "inconclusive", "reviewer": "fixture reviewer"})
                self.assertFalse(local_review.isError)
        self.assertFalse(list((cache / "jobs" / external_job["job_id"]).glob("reviews/*.json")))
        self.assertEqual({path: path.read_bytes() for path in original}, original)


if __name__ == "__main__":
    unittest.main()
