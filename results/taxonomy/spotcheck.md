# Comment spot-check (30 items)

---
## Item 01
File: `livekit-agents/livekit/agents/inference/stt.py`
```diff
             extra_kwargs (dict, optional): Extra kwargs to pass to the STT model.
         """
         super().__init__(
-            capabilities=stt.STTCapabilities(streaming=True, interim_results=True),
+            capabilities=stt.STTCapabilities(
+                streaming=True, interim_results=True, aligned_transcript="chunk"
+            ),
```
Comment:
> Do we support it on the gateway? Should we have aligned_transcript=None instead ?

---
## Item 02
File: `dask/array/core.py`
```diff
+            chunks="auto",
+            shape=z.shape,
+            dtype=z.dtype,
+            previous_chunks=zarr_write_chunks,
+        )
 
+        for ax, (dw, zw) in enumerate(
+            zip(dask_write_chunks, zarr_write_chunks, strict=False)
+        ):
+            if len(dw) >= 1:
+                nominal_dask_chunk_size = dw[0]
+                if not nominal_dask_chunk_size % zw == 0:
```
Comment:
> Confused here. If this was triggered isn't the logic in `normalize_chunks` wrong --- since the inputs are `"chunks="auto"`, and` previous_chunks=zarr_write_chunks`, the output should be a multiple of the sizes in `zarr_write_chunks`?

---
## Item 03
File: `docs/build/nodes.md`
```diff
+sample_data = [{"id": 1, "value": 100}, {"id": 2, "value": 200}]
+node(
+    func=process_data,
+    inputs="data",
+    outputs="result",
+    preview_fn=make_preview_fn(sample_data)
+)
+```
+
+### Best practices
+
+1. **Keep previews lightweight**: Preview functions should return summaries, not full datasets
```
Comment:
> Should we link here to the preview datasets section in the viz docs to guide people to use dataset previews for data instead of node preview?

---
## Item 04
File: `tests/cupy_tests/core_tests/test_carray.py`
```diff
-class TestCArray32BitBoundary(unittest.TestCase):
+@pytest.mark.parametrize('size', [
+    2 ** 31 - 1024,
+    2 ** 31,
+    2 ** 31 + 1024,
+    2 ** 32 - 1024,
+    2 ** 32,
+    2 ** 32 + 1024
+])
+@pytest.mark.slow
+@pytest.mark.thread_unsafe(reason="too large allocations")
+class TestCArray32BitBoundary:
```
Comment:
> This one shouldn't need any change except the new marker, but I like the idea of using pytest, so kept it, it seems simple enough.
> 
> (It seems that something is disrupting `-n8` `xdist` with `CUPY_TEST_GPU_LIMIT=8` after all, which was confusing me.)

---
## Item 05
File: `falcon/routing/compiled.py`
```diff
     (See also: :ref:`Field Converters <routing_field_converters>`)
     """
 
-    __slots__ = ('converters',)
+    allow_on_request: bool
+    """Allows for providing a default responder by defining `on_request()` on
+    the resource.
```
Comment:
> we could provide a simple example, using maybe req.method to check what method was used, something like
> 
> ```py
> class Responder:
>   def on_request(self, req: Request, resp: Response) -> None:
>     if req.method == "GET":
>       ... # handle get
>     elif req.method == "POST":
>       ... # handle post
>     else:
>       raise HTTPMethodNotAllowed
> ```
> 
> We should also mention that method-named function take precedence, so if a resource defines both on_post and on_request, on_request is not called for posts

---
## Item 06
File: `darts/timeseries.py`
```diff
+                    raise_log(
+                        ValueError("All values in add_metadata must be of type str"),
+                        logger=logger,
+                    )
+            else:
+                raise_log(
+                    ValueError("add_metadata must be of type bool, str or list[str]"),
+                    logger=logger,
+                )
+            for metadata_col in metadata_cols:
+                data_col = np.full(data.shape[0], metadata[metadata_col])
+                columns = columns.append(pd.Index([metadata_col]))
```
Comment:
> same case as above, should be save to remove

---
## Item 07
File: `tests/test_query_params.py`
```diff
+        if not asgi:
+            pytest.skip('Async test requires ASGI')
+
+        # Create an ASGI app and client via the test util
+        from falcon.testing import TestClient
+
+        app = resource  # resource is a SimpleTestResource; we need an app
+        # Use util fixture to create app in tests that provide it; fall back
+        # to constructing a minimal app when not available.
+        try:
+            # `asgi` fixture in this repo is a boolean; create app via util
+            from falcon import App
```
Comment:
> Is this inline import necessary? Normally it is enough to use the `util` fixture to create an app, otherwise you can import it at the top of the file.

---
## Item 08
File: `spyder/plugins/ipythonconsole/utils/kernelspec.py`
```diff
 
             if not conda_exe:
                 conda_exe = self.get_conf(
```
Comment:
> ```suggestion
>                 conda_exe = (
> ```

---
## Item 09
File: `chia/full_node/tx_processing_queue.py`
```diff
     _list_cursor: int  # this is which index
     _queue_length: asyncio.Semaphore
     _index_to_peer_map: list[bytes32]
-    _queue_dict: dict[bytes32, SimpleQueue[TransactionQueueEntry]]
+    _queue_dict: dict[bytes32, asyncio.PriorityQueue[tuple[float, TransactionQueueEntry]]]
```
Comment:
> I don't think we want an async queue

---
## Item 10
File: `livekit-agents/livekit/agents/beta/workflows/warm_transfer.py`
```diff
         prev_convo = ""
         if chat_ctx:
-            context_copy = chat_ctx.copy(
-                exclude_empty_message=True,
-                exclude_instructions=True,
-                exclude_function_call=True,
-                exclude_handoff=True,
-                exclude_config_update=True,
-            )
-            for msg in context_copy.items:
-                if msg.type != "message":
+            for msg in chat_ctx.messages():
```
Comment:
> should we allow a filter parameter here like `chat_ctx.messages(roles=["user", "assistant"])`

---
## Item 11
File: `docs/_newsfragments/2071.newandimproved.rst`
```diff
+Added the :attr:`~.CompiledRouterOptions.allow_on_request` router option that
```
Comment:
> I don't particularly like this name `allow_on_request`.
> now the hard bit, coming up with a better name. I have come up with:
> - `use_on_request`/`enable_on_request`
> - `enable_default_responder`
> - `on_request_enabled`/`on_request_allowed`
> 
> but I'm not sure they are any better

---
## Item 12
File: `spyder/config/main.py`
```diff
               'code_folding': True,
               'show_code_folding_warning': True,
               'scroll_past_end': False,
+              'enable_enter_completions': True,
```
Comment:
> ```suggestion
>               'use_enter_for_completions': True,
> ```
> 
> Let's rename this option to have a more meaningful name.

---
## Item 13
File: `tests/test_query_params.py`
```diff
+
+        app = resource  # resource is a SimpleTestResource; we need an app
+        # Use util fixture to create app in tests that provide it; fall back
+        # to constructing a minimal app when not available.
+        try:
+            # `asgi` fixture in this repo is a boolean; create app via util
+            from falcon import App
+
+            app = App(asgi=True)
+            app.add_route('/', resource)
+        except Exception:
+            pytest.skip('Unable to construct ASGI app for async test')
```
Comment:
> Is this `try.. except` necessary? Normally we would know whether this raises or not in a deterministic fashion.

---
## Item 14
File: `changelog/3495.changed.md`
```diff
+- Improved the Time To First Byte (TTFB) measurement for STT services, measuring the time from when the user stops speaking to when the final transcription is received. Added `finalized` field to `TranscriptionFrame` to indicate when a transcript is the final result for an utterance.
```
Comment:
> Maybe a note that we know it's not _technically_ TTFB, but it's getting at what we really care about when we look at TTFB: the delay between sending data to the server and getting a response.

---
## Item 15
File: `python_modules/dagster/dagster/_core/storage/asset_check_execution_record.py`
```diff
+            asset_record = await AssetRecord.gen(loading_context, self.key.asset_key)
+            latest_materialization = (
+                asset_record.asset_entry.last_materialization_record if asset_record else None
+            )
+        else:
+            records = loading_context.instance.fetch_materializations(
+                AssetRecordsFilter(
+                    asset_key=self.key.asset_key,
+                    asset_partitions=[self.partition],
+                ),
+                limit=1,
+            )
```
Comment:
> this is actually already optimized to hit asset_partitions, so that's good

---
## Item 16
File: `spyder/plugins/updatemanager/workers.py`
```diff
-        logger.debug(f"""Conda command for the updater: '{" ".join(cmd)}'""")
-        proc = subprocess.run(
-            " ".join(cmd), shell=True, capture_output=True, text=True
-        )
-        proc.check_returncode()
+        if os.name == "nt":
+            kwargs.update(executable=find_program("powershell"))
+            cmd = [
+                "start",
+                "-FilePath", f'"{updater_script}"',
+                "-ArgumentList", ",".join([f"'{a}'" for a in cmd[1:]]),
+                "-Wait", "-WindowStyle", "Hidden",
```
Comment:
> ```suggestion
>                 "-FilePath",
>                 f'"{updater_script}"',
>                 "-ArgumentList",
>                 ",".join([f"'{a}'" for a in cmd[1:]]),
>                 "-Wait",
>                 "-WindowStyle",
>                 "Hidden",
> ```
> 
> Black formatting.

---
## Item 17
File: `labextension/src/widgets/cell-metadata/CellMetadataEditor.tsx`
```diff
   functions: 'a32626',
 };
 
+export const DEFAULT_BASE_IMAGE = 'python:3.12';
```
Comment:
> Could we retrieve this information from the backend to keep it aligned between backend and frontend?
> 
> You can see how Adam implemented a backend property to retrieve the KFP host information. The same could be done for the base image: https://github.com/kubeflow/kale/pull/520/changes#diff-8d069efbd791d2303d5b2c423b84ae69d18021bd67a288594dfd17ed55cb812dR22
> 
> This way we won't have to update in two different places if we want to change the default base image.

---
## Item 18
File: `qa/L0_simple_ensemble/models/slow_consumer/1/model.py`
```diff
+# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
+# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
+# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
+# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
+# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
+
+import time
+
+import triton_python_backend_utils as pb_utils
+
+
+class TritonPythonModel:
```
Comment:
> Copy from `qa/python_models/ground_truth` which does the same thing.

---
## Item 19
File: `SDG_with_LLM_CONTEXT.csv`
```diff

```
Comment:
> These output files don't need to be committed.

---
## Item 20
File: `metaflow/plugins/aws/step_functions/step_functions_cli.py`
```diff
                 },
                 f,
             )
+            f.flush()
```
Comment:
> why is this needed? wouldn't f.close() already take care of this?

---
## Item 21
File: `prowler/providers/gcp/services/compute/compute_service.py`
```diff
     project_id: str
     auto_healing_policies: list[AutoHealingPolicy] = []
     load_balanced: bool = False
+
+
+class Image(BaseModel):
+    name: str
+    id: str
+    project_id: str
+    public_members: list[str] = []
```
Comment:
> ```suggestion
>     publicly_shared: bool = True
> ```

---
## Item 22
File: `livekit-agents/livekit/agents/stt/stt.py`
```diff
     streaming: bool
     interim_results: bool
     diarization: bool = False
+    aligned_transcript: Literal["word", "chunk", False] = False
```
Comment:
> What does chunk means? Like a sentence for e.g?
> 
> or it can be smaller than a word, e.g vowels?

---
## Item 23
File: `livekit-plugins/livekit-plugins-deepgram/livekit/plugins/deepgram/tts.py`
```diff
 
 
 class SynthesizeStream(tts.SynthesizeStream):
+    _CLOSE_MSG: str = json.dumps({"type": "CloseStream"})
+
```
Comment:
> Few Suggestions:
> 
> 1) Correct control message (TTS):
> `await ws.send_str(json.dumps({"type": "Close"}))  # not "CloseStream"`
> 
> 2) Flush before close (if any text was streamed):
> ```
> await ws.send_str(json.dumps({"type": "Flush"}))
> await ws.send_str(json.dumps({"type": "Close"}))
> ```
> 
> 3) Avoid fixed sleep; wait briefly for server ack:
> ```
> try:
>     msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
> except asyncio.TimeoutError:
>     pass
> ```
> 
> 4) Drain one message, then close (prevents race conditions):
> ```
> try:
>     msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
>     # optional: print(msg.type, msg.data)
> except asyncio.TimeoutError:
>     pass
> finally:
>     await ws.close()
> ```
> 
> These set of  tweaks should eliminate lingering TTS sessions and prevent projects from hitting concurrency caps (429 Too Many Requests).
> 
> Also, here is  a minimal example using the Deepgram Python SDK that demonstrates the proper “Flush + Close” sequence for TTS: https://github.com/deepgram/deepgram-python-sdk/blob/main/examples/speak/v1/connect/async.py

---
## Item 24
File: `espnet2/speechlm/trainer/deepspeed_trainer.py`
```diff
+            # Save checkpoint with client_state containing global_step
+            client_state = {"global_step": self.global_step}
+            self.model_engine.save_checkpoint(
+                self.output_dir / "checkpoints" / f"step_{self.global_step}",
+                client_state=client_state,
+            )
+
+    def train(self) -> None:
+        """Execute one training epoch."""
+        self.model_engine.train()
+
+        iterator = self.train_data_factory.get_iterator(
```
Comment:
> Can we change this to `build_iter`? Also I think it's good to inherite espnet2.iterators.abs_iter_factory.AbsIterFactory
> ESPnet-3 is based on the espnet2's AbsIterFactory, so fixing this part will also nice for espnet-3!

---
## Item 25
File: `litgpt/scripts/convert_lit_checkpoint.py`
```diff
         copy_fn = partial(copy_weights_olmo2, config)
     elif config.name.lower().startswith("qwen3"):
         copy_fn = partial(copy_weights_qwen_3, config)
+    elif config.name.startswith("Gemma-3"):
+        untie_weights = True
+        copy_fn = partial(copy_weights_gemma_3, config, untie_weights=untie_weights)
```
Comment:
> Maybe we can move this part below the Gemma-2 (around line 560) to keep things consistent.
> 
> Also, @adi776borate — do we need to set `untie_weights` here? (just checking).

---
## Item 26
File: `tests/cupy_tests/core_tests/test_carray.py`
```diff
     # This test requires approx. 8 GiB GPU memory to run.
     # See https://github.com/cupy/cupy/pull/882 for detailed discussions.
 
-    def tearDown(self):
-        # Free huge memory for slow test
+    @classmethod
+    def teardown_class(self):
```
Comment:
> Q: Regarding this and all other setup/teardown changes, shouldn't we use `setup_method` and `teardown_method` instead so as to preserve the semantics of `setUp`/`tearDown`?

---
## Item 27
File: `espnet3/components/modeling/lightning_module.py`
```diff

```
Comment:
> `model.py` sounds too broad in my view. The function of this script is similar to [`espnet2/train/trainer.py`](https://github.com/espnet/espnet/blob/master/espnet2/train/trainer.py) in ESPnet2 I think. Can this be merged with [`espnet3/components/training/trainer.py`](https://github.com/Masao-Someki/espnet/blob/011ea0ca3d5bd93c0f049745350d9c2b938360c9/espnet3/components/training/trainer.py)?

---
## Item 28
File: `src/pip/_internal/resolution/resolvelib/resolver.py`
```diff
 
             req_set.add_named_requirement(ireq)
 
-        reqs = req_set.all_requirements
-        self.factory.preparer.prepare_linked_requirements_more(reqs)
```
Comment:
> This is the key change - the resolver no longer triggers additional preparation. Instead, we move this responsibility to consumers of the resolve result.
> 
> Technically, I could have made the `preparer` aware of the fact that we don't want to download anything, but the preparer is already a grab-bag of flags, and it felt cleaner to do it this way.

---
## Item 29
File: `chia/full_node/tx_processing_queue.py`
```diff
+                    # Let's advance the cursor to the next peer
+                    self._list_cursor = (peer_index + 1) % num_peers
+                    # See if we need to perform the periodic cleanup
+                    self._cleanup_counter = (self._cleanup_counter + 1) % 100
+                    if self._cleanup_counter == 0:
+                        self._cleanup_peer_queues()
+                    return entry
+            # None of the peers could afford to send their top transactions, so
+            # let's add the lowest cost among transactions to all the deficit
+            # counters for the next iteration.
+            if len(top_txs_advertised_costs) == 0:
+                assert False  # pragma: no cover
```
Comment:
> ```suggestion
>             assert len(top_txs_advertised_costs) != 0
> ```

---
## Item 30
File: `docs/develop/vibe_coding_with_mcp.md`
```diff
+
+### Example 2 — Kedro Project Migration
+
+```text
+/mcp.Kedro.project_migration
+```
+
+![](../meta/images/mcp_migration.png)
+
+When you run this prompt, the assistant will call the MCP server to guide you through **migrating an existing project** to the latest Kedro version.
+
+- **Step 1 — Plan:** It analyses your project and suggests a migration plan (e.g. 0.19 → 1.0). Wait for approval.
```
Comment:
> Does this work only for 0.19-1.0 or 0.18-1.0 and 0.18-0.19 as well ?
