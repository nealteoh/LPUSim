# One command: `make` rebuilds the binaries, runs every test and every run, and regenerates
# results/ (CSVs, results/figures/roofline.png, results/REPORT.md). See scripts/reproduce.sh.
#   make B=/tmp/lpu-build            build dir (default ./build, or ~/.cache/lpusim-build if this
#                                    checkout's path has spaces: make cannot build targets there)
#   make PYTHON=/path/to/python3     interpreter with matplotlib (pip install -r requirements.txt)
ifneq ($(word 2,$(CURDIR)),)
B      ?= $(HOME)/.cache/lpusim-build
else
B      ?= $(CURDIR)/build
endif
PYTHON ?= python3
# expand a leading ~ (zsh leaves it in PYTHON=~/...)
PY     := $(strip $(patsubst ~/%,$(HOME)/%,$(PYTHON)))

reproduce:
	B="$(B)" PYTHON="$(PYTHON)" bash scripts/reproduce.sh

build:
	$(MAKE) -C src B="$(B)" all

test: build
	cd src && "$(B)/tests" && "$(B)/tests_layers" && "$(B)/llama"
	@cd src && out=$$("$(B)/smollm" --layers 2 --ctx 700 --no-reuse) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf 'smollm (2 layers, context 700, every intermediate checked): '; printf '%s\n' "$$out" | tail -1
	@cd src && out=$$("$(B)/smollm" --layers 2 --ctx 63 --tie 1) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf 'smollm argmax (tied largest logits, the first index must win): '; printf '%s\n' "$$out" | tail -1
	@cd src && out=$$("$(B)/smollm" --layers 1 --prefill 128 --no-reuse) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf 'smollm prefill (1 layer, 128 tokens in 2 passes, every intermediate checked): '; printf '%s\n' "$$out" | tail -1
	@cd src && out=$$("$(B)/smollm" --layers 1 --prefill 128 --no-reuse --attn-groups 3) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf 'smollm prefill, attention one KV group at a time (1 layer, 128 tokens, every intermediate checked): '; printf '%s\n' "$$out" | tail -1
	@cd src && out=$$("$(B)/smollm" --layers 2 --prefill 400) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf 'smollm prefill (2 layers, 400 tokens over 2 KV chunks): '; printf '%s\n' "$$out" | tail -1
	@cd src && out=$$("$(B)/smollm" --layers 2 --prefill 400 --periodic) || { printf '%s\n' "$$out" | tail -5; exit 1; }; \
	  printf '%s\n' "$$out" | grep -Eq 'share text by template; [1-9][0-9]* refills shared' || { echo 'periodic prefill: no instruction text shared'; exit 1; }; \
	  printf 'smollm prefill, periodic (2 layers, 400 tokens, pass bodies share instruction text): '; printf '%s\n' "$$out" | tail -1

# Just the three ResNets (about 15 s): results/resnet{50,101,152}_summary.json and CSVs, plus a
# one-line summary each. ResNet-101/152 do not fit on-chip, so they run with --alias-weights
# (timing-only projections). Extra flags go to every run, e.g. make resnet ARGS="--no-layer-overlap"
resnet: build
	@mkdir -p results
	@cd src && for d in 50 101 152; do \
	  a=""; [ $$d -ne 50 ] && a="--alias-weights"; \
	  out=$$("$(B)/resnet" --depth $$d $$a --latency ../planning/instruction-timing-table.csv --out ../results $(ARGS) 2>&1); \
	  rc=$$?; printf '%s\n' "$$out" > ../results/resnet$$d.log; \
	  if [ $$rc -ne 0 ]; then printf '%s\n' "$$out" | tail -5; exit 1; fi; \
	  printf 'ResNet-%-3s ' $$d; printf '%s\n' "$$out" | grep -E '^simulated' | cut -d: -f1; \
	  printf '           '; printf '%s\n' "$$out" | grep -E '^latency' | cut -d';' -f1; \
	  if printf '%s\n' "$$out" | grep -q PROJECTION; then \
	    printf '           timing-only projection: '; printf '%s\n' "$$out" | grep PROJECTION | cut -d' ' -f2-4 | sed 's/$$/ weight tiles aliased/'; \
	  else printf '           '; printf '%s\n' "$$out" | grep 'logits vs'; fi; \
	done
	@if "$(PY)" -c "import matplotlib" 2>/dev/null; then "$(PY)" -I scripts/plots.py --only resnet; \
	  else echo "(chart skipped: $(PY) has no matplotlib; use make resnet PYTHON=/path/to/python3)"; fi
	@echo "Full outputs: results/resnet{50,101,152}_summary.json, results/resnet*.log, results/figures/resnet_ips.png"

# Latency sensitivity (ResNet-50): halve and double each assumed [A] latency alone and draw the
# tornado chart. Writes results/latency_sensitivity.csv and results/figures/latency_sensitivity.png
sensitivity: build
	"$(PY)" -I scripts/sensitivity.py --bin "$(B)/resnet"
	@if "$(PY)" -c "import matplotlib" 2>/dev/null; then "$(PY)" -I scripts/plots.py --only sensitivity; \
	  else echo "(chart skipped: $(PY) has no matplotlib; use make sensitivity PYTHON=/path/to/python3)"; fi

# Toy Llama runs and figures: results/llama_*.csv and results/figures/llama_*.png
llama: build
	"$(PY)" -I scripts/llama_runs.py --bin "$(B)/llama"
	@if "$(PY)" -c "import matplotlib" 2>/dev/null; then "$(PY)" -I scripts/plots.py --only llama; \
	  else echo "(charts skipped: $(PY) has no matplotlib; use make llama PYTHON=/path/to/python3)"; fi

# PyTorch reference: results/llama_ref.npz
ref:
	"$(PY)" -I scripts/llama_dump.py $(ARGS)
# Simulator vs the PyTorch reference on the same weights and prompt: results/llama_ref_check.csv
ref-check: build
	"$(PY)" scripts/llama_ref_check.py --bin "$(B)/llama" $(ARGS)
# LLM plan (a)/(c): KV-cache decode and the weight-swap cost on the attention path (about 5 s).
# Writes results/llm_kv.md and results/llm_kv_runs.csv; see planning/llm-plan-kv-and-swap.md
llm: build
	"$(PY)" -I scripts/llm_kv.py --bin "$(B)/roofline"

# SmolLM-135M memory map and the largest context that fits (runs the toy Llama once with LPU_MEMMAP=1).
# Writes results/smollm_memmap.md and results/smollm_memmap.csv
memmap: build
	"$(PY)" -I scripts/smollm_memmap.py --bin "$(B)/llama"

# SmolLM-135M: one decode token as one program (30 layers, bit-exact), against the context, up to the
# largest that fits; and prefill (TTFT) of prompts up to the largest that fits, plus periodic prefill
# (pass bodies share instruction text). Writes results/smollm_decode.csv,
# results/smollm_ops_c{63,2047}.csv, results/smollm_prefill.csv, results/smollm_prefill_periodic.csv and
# results/smollm_ops_prefill960.csv (about 20 minutes: the 960-token prefill is the longest run).
smollm: build
	"$(PY)" -I scripts/smollm_runs.py --bin "$(B)/smollm"

clean:
	rm -rf "$(B)"

.PHONY: reproduce build test resnet sensitivity llm llama ref ref-check memmap smollm clean
