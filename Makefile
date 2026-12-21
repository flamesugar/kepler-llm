# kepler-llm — LLM inference on NVIDIA Kepler (sm_30) via libcuda + hand-written PTX.
#
# No CUDA toolkit, no nvcc, no Vulkan: we talk to the driver directly and JIT
# our own PTX. Any Kepler+ card with a working driver can run it.
#
#   make                 # generate kernels + build everything
#   make lint            # JIT-assemble every kernel (invalid PTX = hard fail)
#   make test            # correctness/throughput on a real GGUF
#   ./tools/sweep.sh     # generate -> lint -> correctness matrix (acceptance gate)

CC      ?= cc
CFLAGS  ?= -O2 -g
CXX     ?= c++
CXXFLAGS ?= -O2 -g -std=c++17
# Host SIMD: SSE4.1 is what the int8/fused-dot helpers use, and it is the
# default so one binary runs on every CPU from Nehalem (2008) on. `make avx`
# switches the same 128-bit kernels to VEX encoding (target(avx,sse4.1)),
# bit-identical but no measurable gain on the reference Ivy Bridge. A real
# 256-bit integer kernel needs AVX2 and is selected only through cpu_isa.h.
# For older CPUs `make baseline` builds with -msse2; qfmt detects the missing
# SSE4.1 at runtime and takes its scalar dot path.
ARCHFLAGS ?= -msse4.1
CFLAGS  += $(ARCHFLAGS) -pthread -Iinclude -Wall -Wextra -Wno-unused-parameter -Wno-format-truncation

# The CPU dot kernels (qfmt.c/qfmt_gemv.c) are the one place where -O3's
# register allocation and loop transforms measurably help: the batched prefill
# GEMV goes from ~1.0x to ~1.3x (Q4_0) / ~1.6x (Q8) over -O2. The rest of the
# tree stays at -O2.
src/qfmt.o src/qfmt.pic.o src/qfmt_gemv.o src/qfmt_gemv.pic.o: CFLAGS += -O3
src/onnx_exec_cpu.o src/onnx_exec_cpu.pic.o: CFLAGS += -O3
src/vision.o src/vision.pic.o src/vision_image.o src/vision_image.pic.o src/vision_gpu.o src/vision_gpu.pic.o src/vision_gemma4.o src/vision_gemma4.pic.o src/vision_gemma4_gpu.o src/vision_gemma4_gpu.pic.o: CFLAGS += -O3
src/audio.o src/audio.pic.o src/audio_gemma4.o src/audio_gemma4.pic.o src/audio_gemma4_mel.o src/audio_gemma4_mel.pic.o: CFLAGS += -O3
CXXFLAGS += -Iinclude -Wall -Wextra
LDLIBS  += -ldl -lm -pthread

PY      ?= python3
GEN     := kernels/gen_gemv.py
GENF    := kernels/gen_gemv_f32.py
GENONNX := kernels/gen_onnx.py
# Target the local GPU when possible. KLLM_SM=... always wins, then the
# ctypes probe, then sm_30 so the build still works on a machine without CUDA.
SM      ?= $(if $(KLLM_SM),$(KLLM_SM),$(shell $(PY) tools/detect_sm.py 2>/dev/null || echo 30))
# Optional multi-arch packs: `make kernel-packs SM_PACKS="30 50 61 75 86"`
# writes kernels/sm_<N>/ and the runtime picks the newest installed pack
# whose SM is not newer than the card.
SM_PACKS ?=
KDIR    ?= kernels

# launch config: R rows per warp (ILP), W warps per block
R ?= 4
W ?= 4

SRC_CORE := src/speech_text.c src/slots.c src/slot_pool.c src/host_budget.c src/idle_gate.c src/gguf.c src/qfmt.c src/qfmt_gemv.c src/cpu_isa.c src/gpu.c src/gpu_tune.c src/tokenizer.c src/config.c src/config_plan.c src/jsongram.c src/think.c src/onnx.c src/onnx_exec.c src/onnx_exec_cpu.c src/onnx_exec_cpu_shape.c src/onnx_exec_gpu.c src/onnx_gpu.c src/backend_ops.c src/gigaam_mel.c src/asr.c src/vad.c src/tts.c src/tts_text.c src/tts_silero.c src/tts_silero_text.c src/pipeline.c src/pipelines.c src/manifest.c src/families.c src/model_dir.c src/par.c src/gemm_f32.c src/kl_queue.c src/kl_device.c src/gpu_pool.c src/gpu_inventory.c src/engine_rpc.c src/engine_client.c src/engine_proc.c src/engine_server.c src/kv_pool.c src/paged_attn.c
SRC_MODEL := src/model.c src/gemma4.c src/forward_gemma4.c src/runtime.c src/runtime_gpu.c src/runtime_snap.c src/runtime_spec.c src/runtime_media.c src/ngram.c src/chat.c src/chat_render.c src/sampler.c src/forward_cpu.c src/forward_gpu.c src/gpu_decode.c src/gpu_prefill.c src/gpu_gdn.c src/gpu_attn.c src/gpu_model.c src/gpu_batch.c src/gpu_batch_stage.c src/gpu_ops.c src/gpu_stream.c src/gpu_split.c src/vision.c src/vision_image.c src/vision_gpu.c src/vision_gemma4.c src/vision_gemma4_gpu.c src/audio.c src/audio_gemma4.c src/audio_gemma4_mel.c
OBJ_CORE := $(SRC_CORE:.c=.o)
OBJ_MODEL := $(SRC_MODEL:.c=.o)
# Terminal line editing is chat frontend code, not engine code: it links into
# tools/chat only and stays out of libkepler.
LINEEDIT_OBJ := src/lineedit.o
# Local agent tools (filesystem and shell) for tools/chat; also frontend-only.
AGENT_OBJ := src/agent_desktop_dir.o src/calc.o src/agent_tools.o src/agent_interrupt.o src/agent_shot.o src/agent_desktop.o src/agent_sysinfo.o src/agent_processes.o src/agent_search.o src/agent_web.o src/agent_browser.o src/agent_docs.o src/agent_pdf.o src/agent_pdf_read.o src/agent_memory.o src/agent_report.o src/agent_schedule.o src/agent_queue.o src/agent_planner.o src/agent_check.o
# Declarative tool permissions (allow/ask/deny); frontend-only.
TOOLPOLICY_OBJ := src/tool_policy.o
# kepler debug paths/config/agents; manager CLI only.
DEBUG_OBJ := tools/debug_cli.o
# Chat settings (system + user files); also frontend-only.
CHATCFG_OBJ := src/chat_config.o
# Full-screen chat UI (transcript, palette, mouse); frontend-only.
CHATUI_OBJ := src/chat_ui.o src/chat_ui_render.o
# MCP stdio client for agent mode; frontend-only.
MCP_OBJ := src/mcp.o src/mcp_http.o
REMOTE_OBJ := src/remote.o src/remote_cloud.o
# Append-only journal of a chat session; frontend-only.
SESSIONLOG_OBJ := src/session_log.o src/session_search.o
# `kepler sessions` frontend over the journal; frontend-only.
SESSIONS_OBJ := tools/sessions_cli.o
CHATD_CLI_OBJ := tools/chatd_cli.o
# `kepler memory` editor/exporter over agent_memory.o; frontend-only.
MEMORY_CLI_OBJ := tools/memory_cli.o
# `kepler schedule`/`kepler daemon` frontend over agent_schedule.o; frontend-only.
SCHEDULE_CLI_OBJ := tools/schedule_cli.o
# Loopback web UI for `kepler planner --serve`; frontend-only.
PLANNER_SERVE_OBJ := tools/planner_serve.o
# `kepler queue` frontend over agent_queue.o; frontend-only.
QUEUE_CLI_OBJ := tools/queue_cli.o
# GitHub release check and self-update; frontend-only.
UPDATE_OBJ := src/update_check.o
# Vision projector discovery/compatibility for local chat models; frontend-only.
VISIONFIND_OBJ := src/vision_find.o

# ---- libkepler (stage 0) -----------------------------------------------
# A shared/static library around the current Runtime. PIC objects are built
# separately so the normal tool build keeps its flags untouched.
LIB_OBJ := $(SRC_MODEL:.c=.pic.o) $(SRC_CORE:.c=.pic.o) src/kepler.pic.o
LIB_SO  := lib/libkepler.so
LIB_A   := lib/libkepler.a
LIB_VERSION := 0.4.1
KEPLER_PC   := lib/pkgconfig/kepler.pc

FMTS    := q4 q4k q5k q6k q8
CONFIGS ?= 1:2 1:4 2:2 2:4 4:2 4:4 4:8 8:2 8:4
# batched kernels keep B*R <= 8 live accumulators; B*R > 8 uses the folded
# (2-chain) plan, so B=2 R=8 is valid and needed for Q8 (g_R[Q8]=8).
BCONFIGS ?= 1:2 1:4 2:2 2:4 4:2 4:4 4:8 8:4
# B=4 with R=4 needs the folded (2-chain) accumulator plan; keep R*B <= 16.
B4CONFIGS ?= 1:2 1:4 2:2 2:4 4:2 4:4 4:8
GENB    := kernels/gen_gemv_b.py
GENSMEM := kernels/gen_gemm_smem.py
GENTILE := kernels/gen_gemm_tile.py
TILEFMTS ?= q4 q4k q5k q6k
BS      ?= 2
# Shared-memory batched kernels for B=3..8. Only the formats the generator
# supports are emitted; gpu.c falls back to per-row launches otherwise.
SMB      ?= 3 4 5 6 7 8
SMFMTS   ?= q4k q5k q6k
SMRW     ?= 2:32

# Production binaries built by default. Tests are built on demand by
# `make test-fast`, `make test`, `make tests` or a specific tests/test_* target.
TOOLS      := tools/tokenize tools/chat tools/serve tools/kepler tools/engine tools/engine_worker tools/bench tools/vision_probe tools/audio_probe tools/audio_play tools/onnx_probe tools/model_info tools/lint_ptx tools/bench_bw tools/sweep_model tools/budget tools/asr_native tools/tts_native tools/vad_probe
TEST_PROGS := $(patsubst tests/%.c,tests/%,$(wildcard tests/test_*.c)) \
              tests/test_kepler_cpp tests/bench_prefill

OPS_PTX := kernels/ops.ptx
ONNX_PTX := kernels/onnx.ptx

.PHONY: all tests test-fast test kernels _kernels kernel-packs lint-packs clean benchmark perf-baseline perf-gate perf-audio-baseline perf-audio-gate perf-vision-baseline perf-vision-gate conform conform-audio conform-onnx conform-ops conform-vision test lint fuzz memcheck lib smoke python-test pull-test install-test serve-test serve-tools-test chat-soak serve-soak install uninstall drift ref baseline avx

all: kernels $(TOOLS)

kernels: $(GEN) $(GENF) $(GENB) $(OPS_PTX) $(ONNX_PTX)
	@$(MAKE) --no-print-directory _kernels KDIR=$(KDIR) SM=$(SM)

# One SM's worth of kernels into $(KDIR). Shared by `kernels` and `kernel-packs`.
_kernels:
	@mkdir -p $(KDIR)
	@for c in $(CONFIGS); do \
	    r=$${c%%:*}; w=$${c##*:}; \
	    for f in $(FMTS); do \
	        $(PY) $(GEN) $$f $$r $$w $(KDIR)/gemv_$${f}_R$${r}W$${w}.ptx $(SM) >/dev/null; \
	    done; \
	done
	@for c in $(CONFIGS); do \
	    r=$${c%%:*}; w=$${c##*:}; \
	    $(PY) $(GENF) $$r $$w $(KDIR)/gemv_f32_R$${r}W$${w}.ptx $(SM) >/dev/null; \
	done
	@for c in $(BCONFIGS); do \
	    r=$${c%%:*}; w=$${c##*:}; \
	    for f in $(FMTS); do \
	        $(PY) $(GENB) $$f $$r $$w $(KDIR)/gemv_b$(BS)_$${f}_R$${r}W$${w}.ptx $(SM) $(BS) >/dev/null; \
	    done; \
	done
	@for c in $(B4CONFIGS); do \
	    r=$${c%%:*}; w=$${c##*:}; \
	    for f in $(FMTS); do \
	        $(PY) $(GENB) $$f $$r $$w $(KDIR)/gemv_b4_$${f}_R$${r}W$${w}.ptx $(SM) 4 >/dev/null; \
	    done; \
	done
	@for b in $(SMB); do \
	    for c in $(SMRW); do \
	        r=$${c%%:*}; w=$${c##*:}; \
	        for f in $(SMFMTS); do \
	            $(PY) $(GENSMEM) $$f $$r $$w $(KDIR)/gemv_b$${b}_$${f}_R$${r}W$${w}.ptx $(SM) $$b >/dev/null; \
	        done; \
	    done; \
	done
	@for f in $(TILEFMTS); do \
	    $(PY) $(GENTILE) $$f $(KDIR)/gemm_tile_$$f.ptx $(SM) >/dev/null; \
	done
	@$(PY) kernels/gen_q4_soa.py b1 $(KDIR)/gemv_q4_soa8_R8W4.ptx $(SM) >/dev/null
	@$(PY) kernels/gen_q4_soa.py b2 $(KDIR)/gemv_b2_q4_soa8_R8W4.ptx $(SM) 2 >/dev/null
	@$(PY) kernels/gen_q4_soa.py b3 $(KDIR)/gemv_b3_q4_soa8_R4W16.ptx $(SM) 3 >/dev/null
	@for b in 4 5 6 7 8; do \
	    $(PY) kernels/gen_q4_soa.py smem $(KDIR)/gemv_b$${b}_q4_soa8_R2W32.ptx $(SM) $$b >/dev/null; \
	done
	@$(PY) kernels/gen_q4_soa.py tile $(KDIR)/gemm_tile_q4_soa8.ptx $(SM) >/dev/null
	@$(PY) kernels/gen_ops.py $(KDIR)/ops.ptx $(SM) >/dev/null
	@$(PY) $(GENONNX) $(KDIR)/onnx.ptx $(SM) >/dev/null
	@echo "kernels[$(SM)] -> $(KDIR): $(CONFIGS) + batched $(BCONFIGS)/b4 + smem $(SMB) + tile $(TILEFMTS) + ops + onnx"

# Emit one pack per requested SM. The flat kernels/ directory stays the
# local build; the runtime prefers kernels/sm_<best> when present.
kernel-packs:
	@test -n "$(SM_PACKS)" || { echo "set SM_PACKS, e.g. SM_PACKS=\"30 50 61 75 86\""; exit 1; }
	@for sm in $(SM_PACKS); do \
	    $(MAKE) --no-print-directory _kernels KDIR=kernels/sm_$$sm SM=$$sm || exit 1; \
	done

# JIT every generated pack through the driver. PTX is forward compatible only
# upwards: a pack must assemble on the card's own SM, so run this on a machine
# with libcuda and at least the packs it wants to ship.
lint-packs: tools/lint_ptx
	@test -n "$(SM_PACKS)" || { echo "set SM_PACKS, e.g. SM_PACKS=\"30 50 61 75 86\""; exit 1; }
	@for sm in $(SM_PACKS); do \
	    test -d kernels/sm_$$sm || { echo "missing kernels/sm_$$sm (run make kernel-packs)"; exit 1; }; \
	    echo "== sm_$$sm"; ./tools/lint_ptx kernels/sm_$$sm || exit 1; \
	done

$(OPS_PTX): kernels/gen_ops.py kernels/attn_tile.py kernels/attn_paged.py kernels/arch.py
	$(PY) $< $@ $(SM)

$(ONNX_PTX): kernels/gen_onnx.py kernels/arch.py
	$(PY) $< $@ $(SM)

tools/lint_ptx: tools/lint_ptx.c $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# Chat rendering + tool-call parsing. CPU-only: no model or GPU needed.

# Reference trace for the llama.cpp drift check; only built when libllama is
# present, so the normal build stays independent of llama.cpp.
tools/ref_dump: tools/ref_dump.c
	$(CC) $(CFLAGS) -I$(GGML_DIR)/../../include -I$(GGML_DIR)/../../ggml/include \
	    -o $@ $< -L$(GGML_DIR) -lllama -lggml -lggml-base \
	    -Wl,-rpath,$(GGML_DIR) $(LDLIBS)

# Independent repack check: link against ggml's dequantizers, not our own code path.
GGML_DIR ?= $(HOME)/llama.cpp/build-v2/bin
tools/check_quant: tools/check_quant.c src/gguf.o src/qfmt.o
	$(CC) $(CFLAGS) -o $@ $^ -L$(GGML_DIR) -lggml-base -Wl,-rpath,$(GGML_DIR) $(LDLIBS)

tools/bench_bw: tools/bench_bw.c $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/bench: tools/bench.c $(OBJ_MODEL) $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/sweep_model: tools/sweep_model.c $(OBJ_MODEL) $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/tokenize: tools/tokenize.c $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/chat: tools/chat.c tools/chat_engine.c tools/chat_core.c tools/chat_session.c tools/chat_resume.c tools/chat_tui.c tools/chat_panel.c tools/chat_load.c tools/chat_async.c tools/chat_tabs.c tools/chat_turn.c tools/chat_prompt.c tools/chat_cmd.c tools/chat_update.c tools/chat_daemon.c tools/oneshot.c tools/oneshot.h tools/chat_voice.c tools/chat_voice_preview.c tools/chat_voice_loop.c tools/chat_speak.c $(OBJ_MODEL) $(OBJ_CORE) $(LINEEDIT_OBJ) $(AGENT_OBJ) $(TOOLPOLICY_OBJ) $(CHATCFG_OBJ) $(CHATUI_OBJ) $(MCP_OBJ) $(SESSIONLOG_OBJ) $(UPDATE_OBJ) $(VISIONFIND_OBJ) src/tool_guard.o $(REMOTE_OBJ) src/session_tabs.o src/audio_capture.o src/audio_output.o
	$(CC) $(CFLAGS) -DKEPLER_VERSION='"$(LIB_VERSION)"' -o $@ $^ $(LDLIBS)

tools/vision_probe: tools/vision_probe.c $(OBJ_MODEL) $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/audio_probe: tools/audio_probe.c src/audio_capture.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/audio_play: tools/audio_play.c src/audio_output.o src/audio_capture.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/onnx_probe: tools/onnx_probe.c src/onnx.o src/onnx_exec.o src/onnx_exec_cpu.o src/onnx_exec_cpu_shape.o src/onnx_exec_gpu.o src/onnx_gpu.o src/gpu.o src/gpu_tune.o src/kl_device.o src/qfmt.o src/qfmt_gemv.o src/cpu_isa.o src/gguf.o src/par.o src/gemm_f32.o src/backend_ops.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/onnx_run: tools/onnx_run.c src/onnx.o src/onnx_exec.o src/onnx_exec_cpu.o src/onnx_exec_cpu_shape.o src/onnx_exec_gpu.o src/onnx_gpu.o src/gpu.o src/gpu_tune.o src/kl_device.o src/qfmt.o src/qfmt_gemv.o src/cpu_isa.o src/gguf.o src/par.o src/gemm_f32.o src/backend_ops.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/asr_native: tools/asr_native.c $(OBJ_CORE) src/audio_capture.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/vad_probe: tools/vad_probe.c $(OBJ_CORE) src/audio_capture.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/engine_worker: tools/engine_worker.c src/engine_worker.o $(OBJ_MODEL) $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/model_info: tools/model_info.c src/manifest.o src/families.o src/model_dir.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/tts_native: tools/tts_native.c src/slots.o src/tts.o src/tts_text.o src/tts_silero.o src/tts_silero_text.o src/pipeline.o src/pipelines.o src/manifest.o src/families.o src/model_dir.o src/audio_capture.o src/audio_output.o src/onnx.o src/onnx_exec.o src/onnx_exec_cpu.o src/onnx_exec_cpu_shape.o src/onnx_exec_gpu.o src/onnx_gpu.o src/gpu.o src/gpu_tune.o src/kl_device.o src/qfmt.o src/qfmt_gemv.o src/cpu_isa.o src/gguf.o src/par.o src/gemm_f32.o src/backend_ops.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) -lm

tools/serve: tools/serve.c tools/serve_chat.c tools/serve_audio.c tools/serve_image.c tools/serve_queue.c tools/serve_http.c tools/serve_http.h tools/serve_internal.h tools/net_util.h $(OBJ_MODEL) $(OBJ_CORE) $(VISIONFIND_OBJ)
	$(CC) $(CFLAGS) -DKEPLER_VERSION='"$(LIB_VERSION)"' -o $@ tools/serve.c tools/serve_chat.c tools/serve_audio.c tools/serve_image.c tools/serve_queue.c tools/serve_http.c $(OBJ_MODEL) $(OBJ_CORE) $(VISIONFIND_OBJ) $(LDLIBS)

tools/sessions_cli.o: tools/sessions_cli.c tools/sessions_cli.h include/session_log.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/memory_cli.o: tools/memory_cli.c tools/memory_cli.h src/agent_tools_internal.h src/kl_json.h include/kl_util.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/schedule_cli.o: tools/schedule_cli.c tools/schedule_cli.h tools/schedule_speak.h tools/planner_serve.h src/agent_tools_internal.h include/kl_util.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/planner_serve.o: tools/planner_serve.c tools/planner_serve.h src/agent_tools_internal.h include/kl_util.h include/chat_config.h include/config.h include/model_dir.h tools/chat_engine.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/schedule_speak.o: tools/schedule_speak.c tools/schedule_speak.h include/audio_output.h include/gpu.h include/speech_text.h include/tts.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/queue_cli.o: tools/queue_cli.c tools/queue_cli.h src/agent_tools_internal.h include/kl_util.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/chatd_cli.o: tools/chatd_cli.c tools/chatd_cli.h tools/chatd_proto.h src/kl_json.h include/kl_util.h include/config.h tools/kepler_internal.h
	$(CC) $(CFLAGS) -c -o $@ $<

tools/kepler: tools/kepler.c tools/kepler_runs.c tools/kepler_internal.h tools/kepler_pull.c tools/kepler_pull.h tools/kepler_voice.c tools/kepler_voice.h tools/debug_cli.h tools/net_util.h tools/memory_cli.h tools/schedule_cli.h tools/queue_cli.h tools/chatd_cli.h tools/chatd_proto.h $(DEBUG_OBJ) $(SESSIONS_OBJ) $(MEMORY_CLI_OBJ) $(SCHEDULE_CLI_OBJ) $(PLANNER_SERVE_OBJ) $(QUEUE_CLI_OBJ) $(CHATD_CLI_OBJ) tools/schedule_speak.o src/agent_memory.o src/agent_schedule.o src/agent_queue.o src/agent_planner.o src/agent_web.o src/agent_interrupt.o $(CHATCFG_OBJ) $(TOOLPOLICY_OBJ) src/agent_desktop_dir.o tools/chat_engine.o $(OBJ_CORE) src/audio_output.o $(SESSIONLOG_OBJ) $(VISIONFIND_OBJ) src/vision.o src/vision_image.o src/vision_gpu.o src/vision_gemma4.o src/vision_gemma4_gpu.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/engine: tools/engine.c tools/net_util.h $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# C++17 header-only RAII wrapper. CPU-only: no model or GPU needed.

tools/budget: tools/budget.c $(OBJ_MODEL) $(OBJ_CORE)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

src/%.o: src/%.c $(wildcard include/*.h src/*.h)
	$(CC) $(CFLAGS) -c -o $@ $<

# PIC variants go only into libkepler; the tools keep the plain objects.
src/%.pic.o: src/%.c $(wildcard include/*.h src/*.h)
	$(CC) $(CFLAGS) -fPIC -c -o $@ $<

# kepler_version() must match the release, not the hard-coded fallback.
src/kepler.o src/kepler.pic.o: CFLAGS += -DKEPLER_VERSION='"$(LIB_VERSION)"'

$(LIB_SO): $(LIB_OBJ)
	@mkdir -p lib
	$(CC) -shared -Wl,-soname,libkepler.so -o $@ $^ $(LDLIBS)

$(LIB_A): $(LIB_OBJ)
	@mkdir -p lib
	ar rcs $@ $^

$(KEPLER_PC): kepler.pc.in Makefile
	@mkdir -p $(dir $@)
	sed -e 's|@VERSION@|$(LIB_VERSION)|g' $< > $@

# One shared and one static library around the current Runtime, plus the
# pkg-config file. Stage 0: one model and one session per process.
lib: $(LIB_SO) $(LIB_A) $(KEPLER_PC)

# ctypes smoke test: loads the .so, checks the version and that the Runtime
# symbols are exported. With KLLM_MODEL set it also loads a model.
smoke: lib kernels
	$(PY) tools/smoke_lib.py $(LIB_SO)

# ctypes binding (python/kepler). CPU-only unless KLLM_MODEL is set.
python-test: lib
	KEPLER_LIB=$(abspath $(LIB_SO)) $(PY) python/test_kepler.py

# Model downloader: local file:// copy, no re-download, bad-magic rejection.
pull-test: tools/kepler
	sh tests/test_pull.sh ./tools/kepler

# Prebuilt install.sh: replaces files atomically while a binary is executing.
install-test:
	sh tests/test_install.sh

# HTTP robustness of tools/serve. Needs KLLM_MODEL, so it is a local check;
# without the variable it prints a skip and exits 0 (safe for CI).
serve-test: all
	$(PY) tests/test_serve_http.py "$(MODEL)"
	$(PY) tests/test_serve_snapshot.py "$(MODEL)"
	$(PY) tests/test_serve_prefix_cache.py "$(MODEL)"

# One real agent turn through the file tools (model must edit a temp file
# within the time limit). Local only: needs a model.
agent-test: all
	$(PY) tests/test_agent_e2e.py "$(MODEL)"

# Tool calling on a real checkpoint (slow: a few generations on the GPU).
# Pass an already loaded server with SERVE_PORT to skip the second copy of
# the model in RAM (a 4B Q4 model with a large context is ~5 GB on the CPU).
serve-tools-test: all
	$(PY) tests/test_serve_tools.py "$(MODEL)" $(if $(SERVE_PORT),--port $(SERVE_PORT))

# Long-run chat soak: many turns with compaction, watching RSS and fd count.
# Local only (slow, needs a model): `make chat-soak TURNS=200`.
chat-soak: all
	$(PY) tests/test_chat_soak.py "$(MODEL)" $(TURNS)

# /resume from a journal plus the KV snapshot beside it. Local only.
chat-snapshot-test: all
	$(PY) tests/test_chat_snapshot.py "$(MODEL)"

# Long-run HTTP soak: many generations against one server process.
serve-soak: all
	$(PY) tests/test_serve_soak.py "$(MODEL)" $(REQS)

# Oldest CPU: SSE2 only. qfmt turns off its SSE4.1/SSSE3 helpers at runtime and
# uses the scalar dot path, so one binary still runs everywhere.
# Object files do not record their flags, so run it in a clean tree (or after
# `make clean`) when switching between this and the SSE4.1 default.
baseline:
	$(MAKE) ARCHFLAGS="-msse2" all

# Ivy Bridge-class build; no measurable gain over the default on the reference
# machine, kept for newer hosts that may benefit.
avx:
	$(MAKE) ARCHFLAGS="-msse4.1 -mavx" all

# Default code generation for AVX2 hosts. The dispatchable AVX2 dot kernel is
# part of every build; this only lets the rest of the code use AVX2/FMA too.
avx2:
	$(MAKE) ARCHFLAGS="-msse4.1 -mavx2" all

# Tune code generation to the machine that is building. Safe only when the
# binary will run on the same host (source install); never use it for a
# redistributable archive. Install.sh picks this automatically in that case.
# The runtime-dispatched AVX2/AVX-512 kernels are still part of the build, so
# a binary built here keeps working if moved only when the baseline matches.
native:
	$(MAKE) ARCHFLAGS="-march=native" all

lint: kernels tools/lint_ptx
	@./tools/lint_ptx kernels

# Parser fuzz: ASan/UBSan build of gguf.c and its only dependency. Kept out of
# `make test` so the normal suite stays fast; run `make fuzz` manually.
fuzz: tools/fuzz_gguf tools/fuzz_json tools/fuzz_jstr
	./tools/fuzz_gguf
	./tools/fuzz_json
	./tools/fuzz_jstr

tools/fuzz_gguf: tools/fuzz_gguf.c src/gguf.c src/qfmt.c src/cpu_isa.c
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ $^ $(LDLIBS)

tools/fuzz_json: tools/fuzz_json.c src/jsongram.c
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ $^ $(LDLIBS)

tools/fuzz_jstr: tools/fuzz_jstr.c tools/serve_http.c
	$(CC) $(CFLAGS) -Itools -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ $^ $(LDLIBS)

# Memory check for the CPU-only frontend tests. Kept out of `make test`: a
# model run under valgrind takes hours, while these seven finish in seconds.
# CI installs valgrind and runs this target; a local run without the tool
# stops with a clear message instead of silently doing nothing.
MEMCHECK_TESTS := tests/test_chat tests/test_chat_config tests/test_lineedit \
                  tests/test_agent_tools tests/test_mcp tests/test_think tests/test_jsongram \
                  tests/test_sampler tests/test_jstr tests/test_ngram tests/test_audio tests/test_front \
                  tests/test_memory_cli tests/test_schedule_cli tests/test_queue_cli \
                  tests/test_voice_cli
memcheck: $(MEMCHECK_TESTS)
	@command -v valgrind >/dev/null || { \
	    echo "memcheck: valgrind is not installed"; exit 1; }
	@for t in $(MEMCHECK_TESTS); do \
	    echo "== $$t"; \
	    valgrind --quiet --leak-check=full --show-leak-kinds=definite \
	             --errors-for-leak-kinds=definite --error-exitcode=1 \
	             ./$$t || exit 1; \
	done

# Model used by the correctness tests. Override for a different GGUF:
#   make test MODEL=/path/to/model.gguf
MODEL ?= $(HOME)/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf

# Size of the local soak runs (not part of `make test`).
TURNS ?= 200
REQS  ?= 120

# Reproducible prefill/decode table for README and new hardware. Heavier than
# `make test`: pass ARGS to trim it, e.g. make benchmark ARGS="--prompts 128 --gen 8".
# Speed contract: capture the numbers once on this machine, then re-run the
# same bench after any change to shared kernels and fail on a real regression.
# The baseline is local (build/ is gitignored): it describes this card.
PERF_BASE ?= build/perf_baseline.json
PERF_CTX  ?= 4608
perf-baseline: tools/bench
	@mkdir -p build
	./tools/bench $(MODEL) --ctx $(PERF_CTX) --json > $(PERF_BASE)
	@echo "perf: baseline -> $(PERF_BASE)"

perf-gate: tools/bench
	@mkdir -p build
	./tools/bench $(MODEL) --ctx $(PERF_CTX) --json > build/perf_current.json
	$(PY) tools/perf_gate.py --baseline $(PERF_BASE) \
		--current build/perf_current.json

# The audio side has its own contract: TTS RTF and ASR seconds. The gate
# synthesises a fixed phrase and transcribes it, so it needs the voice and the
# recogniser installed; PERF_TTS_GPU=1 measures the card path (default).
PERF_AUDIO_BASE ?= build/perf_audio_baseline.json
PERF_AUDIO_CUR  ?= build/perf_audio_current.json
PERF_TTS_GPU    ?= 1
PERF_ASR_GPU    ?= 1
perf-audio-baseline: tools/tts_native tools/asr_native
	@mkdir -p build
	KEPLER_TTS_GPU=$(PERF_TTS_GPU) KEPLER_ASR_GPU=$(PERF_ASR_GPU) $(PY) tools/perf_audio.py --out $(PERF_AUDIO_BASE)
	@echo "perf: audio baseline -> $(PERF_AUDIO_BASE)"

perf-audio-gate: tools/tts_native tools/asr_native
	@mkdir -p build
	KEPLER_TTS_GPU=$(PERF_TTS_GPU) KEPLER_ASR_GPU=$(PERF_ASR_GPU) $(PY) tools/perf_audio.py --out $(PERF_AUDIO_CUR)
	$(PY) tools/perf_audio.py --baseline $(PERF_AUDIO_BASE) --current $(PERF_AUDIO_CUR)

# Vision is optional: without an mmproj the baseline records that and the
# gate skips. KEPLER_VISION_MMPROJ selects the file (or model directory).
PERF_VISION_BASE ?= build/perf_vision_baseline.json
PERF_VISION_CUR  ?= build/perf_vision_current.json
perf-vision-baseline: tools/vision_probe
	@mkdir -p build
	$(PY) tools/perf_vision.py --out $(PERF_VISION_BASE)
	@echo "perf: vision baseline -> $(PERF_VISION_BASE)"

perf-vision-gate: tools/vision_probe
	@mkdir -p build
	$(PY) tools/perf_vision.py --out $(PERF_VISION_CUR)
	$(PY) tools/perf_vision.py --baseline $(PERF_VISION_BASE) \
		--current $(PERF_VISION_CUR)

# Whole-pipeline CPU/GPU conformance, not per-operator: the same voice is
# synthesised on both backends (the CPU run is slow) and the same wave is
# recognised by both. Opt-in because of the CPU synthesis time.
conform-audio: tools/tts_native tools/asr_native
	$(PY) tools/conform_audio.py

conform-vision: tools/vision_probe
	$(PY) tools/conform_vision.py

conform-onnx: tools/onnx_run
	$(PY) tools/conform_onnx.py

# Single-operator suite against ONNX Runtime: axes, broadcasting, negative
# indices/steps, asymmetric conv pads, quantisation boundaries.
conform-ops: tools/onnx_run
	$(PY) tools/conform_ops.py

# Everything that compares two backends or an external reference. Each part
# skips when its model or reference library is absent; audio needs both the
# TTS and the ASR model installed.
conform: conform-vision conform-onnx conform-ops conform-audio
	@echo "conform: cross-backend checks passed"

benchmark: tools/bench
	./tools/bench $(MODEL) $(ARGS)

# Test suites live in tests/suites.json so the build prerequisites and the
# runner cannot drift apart. `make` never builds the test binaries.
FAST_TESTS := $(shell $(PY) tests/run_tests.py --bins fast)
TEST_BINS  := $(shell $(PY) tests/run_tests.py --bins full)
# Only the frontends the suites actually execute; the old `all` prerequisite
# linked all 18 tools before running a single unit test.
FAST_TOOLS := tools/chat tools/kepler
FULL_TOOLS := tools/chat tools/kepler tools/engine_worker
TEST_JOBS  ?= $(shell nproc)
FULL_TEST_JOBS ?= 1

# All C test sources are linked into one testsuite executable: each source is
# compiled with its main renamed and the generated dispatcher forks one child
# per test. tests/test_* are lightweight symlinks to that binary, so invoking
# ./tests/test_foo directly still works. The C++ wrapper and bench_prefill
# stay standalone and link the shared non-PIC archive.
SUITE_TESTS := $(patsubst tests/%.c,%,$(wildcard tests/test_*.c))
SUITE_LINKS := $(addprefix tests/,$(SUITE_TESTS))
SUITE_OBJ   := $(patsubst tests/%.c,build/tests/%.o,$(wildcard tests/test_*.c))
TEST_LIB    := build/libkepler-tests.a
TEST_LIB_OBJ := $(OBJ_MODEL) $(OBJ_CORE) src/kepler.o \
                $(LINEEDIT_OBJ) $(AGENT_OBJ) $(TOOLPOLICY_OBJ) $(CHATCFG_OBJ) \
                $(CHATUI_OBJ) $(MCP_OBJ) $(SESSIONLOG_OBJ) $(UPDATE_OBJ) \
                $(VISIONFIND_OBJ) $(SESSIONS_OBJ) $(MEMORY_CLI_OBJ) $(SCHEDULE_CLI_OBJ) $(PLANNER_SERVE_OBJ) $(QUEUE_CLI_OBJ) src/tool_guard.o $(REMOTE_OBJ) src/session_tabs.o tools/schedule_speak.o tools/chat_engine.o \
                src/audio_capture.o src/audio_output.o src/audio_front.o \
                src/engine_worker.o tools/serve_http.o tools/chat_speak.o \
                tools/chat_voice.o

$(TEST_LIB): $(TEST_LIB_OBJ) Makefile
	@mkdir -p $(dir $@)
	rm -f $@
	$(AR) rcs $@ $(TEST_LIB_OBJ)

tests/test_debug_cli tests/test_voice_cli: tools/kepler
tests/test_engine_cli: tools/kepler tools/engine build/tests/fake_serve
tests/test_engine_proc tests/test_engine_server: tools/engine_worker

build/tests/fake_serve: tests/fake_serve.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $<

build/tests/%.o: tests/%.c $(wildcard include/*.h tools/*.h) Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Itools -Dmain=kl_test_$*_main -c -o $@ $<

# test_voice_loop includes the loop implementation directly.
build/tests/test_voice_loop.o: tools/chat_voice_loop.c

build/tests/dispatch.c: tests/gen_suite.py $(wildcard tests/test_*.c) Makefile
	@mkdir -p $(dir $@)
	$(PY) tests/gen_suite.py $@

build/tests/dispatch.o: build/tests/dispatch.c
	$(CC) $(CFLAGS) -c -o $@ $<

tests/testsuite: $(SUITE_OBJ) build/tests/dispatch.o $(TEST_LIB) Makefile
	$(CC) $(CFLAGS) -o $@ $(SUITE_OBJ) build/tests/dispatch.o $(TEST_LIB) $(LDLIBS)

$(SUITE_LINKS): tests/testsuite
	@ln -sf testsuite $@

tests/bench_prefill: tests/bench_prefill.c $(TEST_LIB) Makefile
	$(CC) $(CFLAGS) -Itools -o $@ $< $(TEST_LIB) $(LDLIBS)

tests/test_kepler_cpp: tests/test_kepler_cpp.cpp include/kepler.hpp $(TEST_LIB) Makefile
	$(CXX) $(CXXFLAGS) -Itools -o $@ $< $(TEST_LIB) $(LDLIBS)

tests: $(TEST_PROGS)

# Fast, model-free unit tests: no GGUF, no reference library. Checkpoint
# checks in test_vision/test_audio_gemma4 are skipped via KLLM_TEST_FAST here
# and still run in the full suite.
test-fast: kernels $(FAST_TOOLS) $(FAST_TESTS)
	$(PY) tests/run_tests.py fast --model "$(MODEL)" --jobs $(TEST_JOBS)

# Full suite including the real-model correctness checks. Sequential by
# default because each model test loads its own checkpoint.
test: kernels $(FULL_TOOLS) $(TEST_BINS)
	$(PY) tests/run_tests.py full --model "$(MODEL)" --jobs $(FULL_TEST_JOBS)

# 240-token comparison against llama.cpp itself. Needs a libllama build
# (GGML_DIR); kept out of `make test` so the normal build has no dependency on
# llama.cpp. The reference trace is generated once and reused.
REF_TRACE ?= /tmp/kllm_ref240.txt
REF_PROMPT ?= Расскажи коротко, как инженер проверяет старую видеокарту.

ref: tools/ref_dump
	REF_LCHK_EVERY=60 ./tools/ref_dump "$(MODEL)" "$(REF_PROMPT)" "$(REF_TRACE)" 0 240

drift: ref tests/test_llama_drift
	./tests/test_llama_drift "$(MODEL)" "$(REF_TRACE)"

PREFIX ?= $(HOME)/.local
LIBDIR ?= $(PREFIX)/lib/kepler-llm
# The .desktop entry needs an absolute path from a normal install; the
# release tarball uses a bare `kepler` and install.sh rewrites it after copy.
DESKTOP_EXEC ?= $(PREFIX)/bin/kepler

DIST ?= kepler-llm-$(shell date +%Y%m%d)

# Self-contained tarball: bin/ next to kernels/ (kllm_kernels_dir looks at
# ../kernels from the executable), so it runs after unpacking without a build.
dist: all
	rm -rf $(DIST) $(DIST).tar.gz
	mkdir -p $(DIST)/bin $(DIST)/kernels
	cp tools/kepler tools/chat tools/serve tools/engine tools/tokenize tools/bench $(DIST)/bin/
	cp kernels/*.ptx $(DIST)/kernels/
	@for d in kernels/sm_*; do \
	    test -d "$$d" || continue; \
	    mkdir -p "$(DIST)/$$d"; cp "$$d"/*.ptx "$(DIST)/$$d/"; \
	done
	cp README.md README.en.md README.ru.md CONTRIBUTORS.md $(DIST)/
	cp -r docs $(DIST)/docs
	cp -r data $(DIST)/data
	cp -r contrib $(DIST)/contrib
	cp -r python $(DIST)/python
	find $(DIST)/python -name __pycache__ -type d -exec rm -rf {} +
	tar czf $(DIST).tar.gz $(DIST)
	rm -rf $(DIST)
	@ls -lh $(DIST).tar.gz

install: all lib
	mkdir -p $(PREFIX)/bin $(LIBDIR)/bin $(LIBDIR)/kernels
	mkdir -p $(LIBDIR)/include $(LIBDIR)/lib/pkgconfig
	@for b in kepler chat serve engine tokenize bench; do \
	    cp "tools/$$b" "$(LIBDIR)/bin/.$$b.new" && \
	    mv -f "$(LIBDIR)/bin/.$$b.new" "$(LIBDIR)/bin/$$b" || exit 1; \
	done
	cp kernels/*.ptx $(LIBDIR)/kernels/
	@for d in kernels/sm_*; do \
	    test -d "$$d" || continue; \
	    mkdir -p "$(LIBDIR)/$$d"; cp "$$d"/*.ptx "$(LIBDIR)/$$d/"; \
	done
	cp include/kepler.h include/kepler.hpp include/runtime.h include/sampler.h include/vision.h include/audio.h $(LIBDIR)/include/
	@for f in $(notdir $(LIB_SO)) $(notdir $(LIB_A)); do \
	    cp "lib/$$f" "$(LIBDIR)/lib/.$$f.new" && \
	    mv -f "$(LIBDIR)/lib/.$$f.new" "$(LIBDIR)/lib/$$f" || exit 1; \
	done
	cp $(KEPLER_PC) $(LIBDIR)/lib/pkgconfig/
	cp README.md README.en.md README.ru.md INSTALL.md CONTRIBUTING.md CONTRIBUTORS.md LICENSE $(LIBDIR)/
	cp -r docs $(LIBDIR)/
	cp -r data $(LIBDIR)/
	cp -r contrib $(LIBDIR)/
	cp -r python $(LIBDIR)/python
	find $(LIBDIR)/python -name __pycache__ -type d -exec rm -rf {} +
	@mkdir -p $(PREFIX)/bin
	@for t in kepler chat serve engine tokenize; do \
	    ln -sfn "$$(realpath -m --relative-to=$(PREFIX)/bin $(LIBDIR)/bin/$$t)" "$(PREFIX)/bin/$$t"; \
	done
	@mkdir -p $(PREFIX)/share/applications $(PREFIX)/share/icons/hicolor/scalable/apps
	rm -f $(PREFIX)/share/applications/kepler-settings.desktop
	sed 's|^Exec=kepler |Exec=$(DESKTOP_EXEC) |' contrib/kepler-chat.desktop > $(PREFIX)/share/applications/kepler-chat.desktop
	cp contrib/kepler.svg $(PREFIX)/share/icons/hicolor/scalable/apps/kepler.svg
	@command -v update-desktop-database >/dev/null 2>&1 && \
	    update-desktop-database $(PREFIX)/share/applications >/dev/null 2>&1 || true
	@command -v gtk-update-icon-cache >/dev/null 2>&1 && \
	    gtk-update-icon-cache -q -t $(PREFIX)/share/icons/hicolor >/dev/null 2>&1 || true
	@echo "installed into $(LIBDIR); binaries linked from $(PREFIX)/bin"
	@echo "desktop entries in $(PREFIX)/share/applications"
	@echo "libkepler: pkg-config --define-prefix --cflags --libs $(LIBDIR)/lib/pkgconfig/kepler.pc"

# Relocatable prebuilt archive for the release workflow and install.sh.
# Same layout as `make install`, with relative symlinks, so unpacking under
# any prefix works without a compiler.
RELNAME ?= kepler-llm-linux-$(shell uname -m)
RELDIR  ?= build/$(RELNAME)

release-tarball: all lib
	rm -rf $(RELDIR) $(RELNAME).tar.gz
	mkdir -p $(RELDIR)
	$(MAKE) install PREFIX=$(CURDIR)/$(RELDIR) DESKTOP_EXEC=kepler
	printf '%s\n' '$(LIB_VERSION)' > $(RELDIR)/VERSION
	tar czf $(RELNAME).tar.gz -C build $(RELNAME)
	@ls -lh $(RELNAME).tar.gz

uninstall:
	rm -f $(PREFIX)/bin/kepler $(PREFIX)/bin/chat $(PREFIX)/bin/serve \
	      $(PREFIX)/bin/engine $(PREFIX)/bin/tokenize
	rm -f $(PREFIX)/share/applications/kepler-chat.desktop \
	      $(PREFIX)/share/applications/kepler-settings.desktop \
	      $(PREFIX)/share/icons/hicolor/scalable/apps/kepler.svg
	rm -rf $(LIBDIR)

.PHONY: dist release-tarball

clean:
	rm -f $(OBJ_CORE) $(OBJ_MODEL) $(LIB_OBJ) $(TOOLS) $(TEST_PROGS) tests/testsuite $(TEST_LIB) kernels/*.ptx
	rm -rf build/tests
	rm -f src/kepler.o src/tool_guard.o src/audio_capture.o src/audio_output.o src/audio_front.o tools/serve_http.o tools/chat_speak.o tools/schedule_speak.o
	rm -f $(REMOTE_OBJ) $(LINEEDIT_OBJ) $(AGENT_OBJ) $(TOOLPOLICY_OBJ) $(DEBUG_OBJ) $(CHATCFG_OBJ) $(CHATUI_OBJ) $(MCP_OBJ) $(SESSIONLOG_OBJ) $(SESSIONS_OBJ) $(MEMORY_CLI_OBJ) $(SCHEDULE_CLI_OBJ) $(PLANNER_SERVE_OBJ) $(QUEUE_CLI_OBJ) $(CHATD_CLI_OBJ) $(UPDATE_OBJ) $(VISIONFIND_OBJ)
	rm -rf kernels/sm_*
	rm -rf lib
