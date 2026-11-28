# hassmic plugin speaker-id: one static ARMv7 musl program in a package (.hmp).
#
#   make                 build/speaker-id-<version>.hmp, signed with KEY (default secrets/author.key)
#   make key             your author key: secrets/author.key (never in git, back it up) and keys/author.pub
#   make host            build/speaker-id-host: the same plugin for the PC (tests)
#   make test            the plugin against a stand-in hassmic (tools/broker_test.py, tests/data/), on the PC and as
#                        the ARM program under qemu-arm
#   make release-test    the release's packing (tools/release.sh, as release.yml runs it) with a throwaway key, and the
#                        workflows read as data (tools/workflow_test.py, tools/workflow_breaks.py)
#   make index-check     the plugin index's checks on the package and the entry a pull request there would add
#                        (INDEX: a checkout of hassmic-plugins; RELEASED=<the release's asset, downloaded>)
#   make sync | drift    take the SDK from HASSMIC | say where sdk/ differs from it (tools/sync.sh)
#   make model           models/ecapa512_fp16.spk from WeSpeaker's ONNX (tools/onnx2spk.py; ONNX=...)
#   make clean
HASSMIC ?= ../echo-dot-assist
INDEX ?= ../hassmic-plugins
manifest = $(shell python3 -c 'import json; print(json.load(open("manifest.json"))["$(1)"])')
ID := $(call manifest,id)
VERSION := $(call manifest,version)
ZIG := $(shell command -v zig 2>/dev/null)
PLUGIN_CC ?= $(if $(ZIG),$(ZIG) cc -target arm-linux-musleabihf -mcpu=cortex_a7,)
HOST_CC ?= gcc
KEY ?= secrets/author.key
PY ?= python3
QEMU ?= qemu-arm
ONNX ?= ../models/wespeaker-voxceleb-ecapa-tdnn512/voxceleb_ECAPA512.onnx

SRC := $(wildcard src/*.c) sdk/hmplugin.c
HDR := $(wildcard src/*.h) sdk/hassmic_plugin.h sdk/plugmsg.h
# -ffast-math: NEON for the float loops on ARMv7 (3.5x on an Echo Dot 5, the same voice prints)
CFLAGS := -O3 -ffast-math -Wall -Wextra -static -Wl,-z,noexecstack -Isdk -Isrc
PKG := build/$(ID)-$(VERSION).hmp

all: $(PKG)

build/$(ID): $(SRC) $(HDR)
	@mkdir -p build
	$(if $(PLUGIN_CC),,$(error no musl toolchain: install zig, or set PLUGIN_CC))
	$(PLUGIN_CC) $(CFLAGS) -s $(SRC) -lm -o $@
	python3 sdk/plugcheck.py elf $@

build/$(ID)-host: $(SRC) $(HDR)
	@mkdir -p build
	$(HOST_CC) $(CFLAGS) $(SRC) -lm -o $@
	python3 sdk/plugcheck.py elf $@ --arch x86_64

host: build/$(ID)-host

# What goes into the package as LICENSE: this plugin's, then the SDK's (hmplugin.c is compiled into the program, and
# its MIT licence asks for its notice to go with it)
build/LICENSE: LICENSE sdk/LICENSE
	@mkdir -p build
	{ cat LICENSE; printf '\n\n---- hassmic'"'"'s plugin SDK (sdk/hmplugin.c), compiled into this program:\n\n'; cat sdk/LICENSE; } > $@

$(PKG): build/$(ID) manifest.json build/LICENSE sdk/plugcheck.py
	$(if $(wildcard $(KEY)),,$(error $(KEY): no author key (make key, or KEY=<file>)))
	python3 sdk/plugcheck.py pack manifest.json build/$(ID) $(KEY) $@ --license build/LICENSE

key:
	$(if $(wildcard secrets/author.key),$(error secrets/author.key is there already: an Echo takes updates only from the key it was installed with))
	@mkdir -p secrets keys
	python3 sdk/plugcheck.py keygen secrets/author.key keys/author.pub

test: build/$(ID)-host build/$(ID) models/ecapa512_fp16.spk
	$(PY) tools/broker_test.py build/$(ID)-host models/ecapa512_fp16.spk
	$(PY) tools/broker_test.py build/$(ID) models/ecapa512_fp16.spk --qemu $(QEMU)

# tools/release.sh as the release workflow runs it, with a throwaway key, and its refusals (tools/release_test.py);
# the workflows read as data (tools/workflow_test.py) and that test against broken copies of them (tools/workflow_breaks.py)
release-test:
	python3 tools/workflow_test.py
	python3 tools/workflow_breaks.py
	python3 tools/release_test.py

# RELEASED: the release's own asset, downloaded (gh release download v<version> -p '<id>-<version>.hmp'): the entry
# names its bytes, and its attestation is checked where gh is there.  Without it: this tree's build, a preview
index-check: $(if $(RELEASED),,$(PKG))
	python3 tools/indexcheck.py $(INDEX) $(or $(RELEASED),$(PKG)) $(if $(RELEASED),--released)

sync:
	tools/sync.sh $(HASSMIC)
drift:
	tools/sync.sh --check $(HASSMIC)

model:
	@mkdir -p models
	cd tools && $(PY) onnx2spk.py $(abspath $(ONNX)) ../models/ecapa512_fp16.spk --mode fp16

clean:
	rm -rf build

.PHONY: all host key test release-test index-check sync drift model clean